#!/usr/bin/env bash
# Build and push release images. Runs on the BUILD machine: an Orin (same GPU as the
# devices, needed to build TensorRT engines) logged in to the registry.
#
#   build.sh base                          # base image, tagged by its Dockerfile's hash
#   build.sh app <version> [fault]         # app image on the current base; fault = crash|hang|slow (test builds)
#   build.sh model <onnx> <model-version>  # TensorRT engine + metadata as a data image
#   build.sh model-json <model-image>      # print a model image's metadata
#   build.sh channel <dir> <channel> <seq> # signed manifest dir -> release channel image
#
# Every command prints "REF <image>@sha256:..." for the pushed image. Nothing here
# signs anything: the signing key is on another machine (release.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
REGISTRY=${REGISTRY:-ghcr.io/ranjitsoma13}
mkdir -p release/out

push() {  # push a tag, print its digest reference
  local tag=$1 digest
  digest=$(docker push "$tag" | awk '/digest: sha256:/ {print $3}' | tail -1)
  [[ $digest == sha256:* ]] || { echo "push of $tag gave no digest" >&2; exit 1; }
  echo "REF ${tag%:*}@${digest}"
}

base_ref() {
  local hash
  hash=$(sha256sum docker/Dockerfile.base | cut -c1-12)
  echo "$REGISTRY/edgedet-base:$hash"
}

case ${1:-} in
  base)
    tag=$(base_ref)
    if docker manifest inspect "$tag" >/dev/null 2>&1; then
      echo "base $tag already in the registry" >&2
      echo "REF ${tag%:*}@$(docker buildx imagetools inspect "$tag" --format '{{.Manifest.Digest}}')"
    else
      docker build -f docker/Dockerfile.base -t "$tag" docker/ >&2
      push "$tag"
    fi
    ;;
  app)
    version=$2; fault=${3:-}
    base=$("$0" base | awk '/^REF/ {print $2}')
    tag="$REGISTRY/edgedet-app:$version"
    docker build -f docker/Dockerfile.app --build-arg BASE="$base" \
      --build-arg APP_VERSION="$version" --build-arg FAULT="$fault" -t "$tag" . >&2
    push "$tag"
    ;;
  model)
    onnx=$2; mver=$3; dir=release/out/model-$mver
    mkdir -p "$dir"
    /usr/bin/python3 build_engine.py "$onnx" "$dir/model.engine" --model-version "$mver" >&2
    cp docker/Dockerfile.data "$dir/Dockerfile"
    tag="$REGISTRY/edgedet-model:$mver"
    (cd "$dir" && printf 'Dockerfile\n' > .dockerignore && docker build -t "$tag" . >&2)
    push "$tag"
    ;;
  model-json)  # print model.json from a model image (the signer needs its checksum)
    cid=$(docker create "$2")
    docker cp "$cid:/model.json" - | tar -xO
    docker rm "$cid" >/dev/null
    ;;
  channel)
    dir=$2; channel=$3; seq=$4
    cp docker/Dockerfile.data "$dir/Dockerfile"
    printf 'Dockerfile\n.dockerignore\n' > "$dir/.dockerignore"
    # Only the unique seq-N tag is built and pushed from here; the channel tag is moved
    # on the registry. Never "docker push <channel>": on a machine that also runs the
    # agent, the agent's "docker pull <channel>" can reset the local tag to the OLD
    # release between build and push, and the push then republishes the old release.
    # (That happened: releases 3 and 5 never reached the channel.)
    docker build -t "$REGISTRY/edgedet-release:seq-$seq" "$dir" >&2
    ref=$(push "$REGISTRY/edgedet-release:seq-$seq")
    docker buildx imagetools create -t "$REGISTRY/edgedet-release:$channel" "${ref#REF }" >&2
    now=$(docker buildx imagetools inspect "$REGISTRY/edgedet-release:$channel" --format '{{.Manifest.Digest}}')
    [[ "${ref#*@}" == "$now" ]] || { echo "channel $channel is at $now, expected ${ref#*@}" >&2; exit 1; }
    echo "$ref"
    ;;
  *)
    sed -n '2,13p' "$0"; exit 2 ;;
esac
