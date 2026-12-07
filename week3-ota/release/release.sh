#!/usr/bin/env bash
# Cut a release. Runs on the SIGNING machine (here: the PC, which holds the private key);
# building happens on the build machine over SSH.
#
#   release.sh <sequence> <app-version> <model-version> [options]
#     --onnx <path on builder>   build a new model package from this ONNX (else reuse <model-version>)
#     --fault crash|hang|slow    test build that misbehaves on purpose
#     --channel <name>           default: stable
#     --notes "<text>"
#     --tamper                   test only: change the manifest AFTER signing
#
# Steps: build + push app (and model) on the builder -> write and sign the manifest here
# -> push it as the channel image. Devices on that channel pick it up on their next poll.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
BUILDER=${BUILDER:-jetson}
BUILDER_DIR=${BUILDER_DIR:-edge-ai-portfolio/week3-ota}
REGISTRY=${REGISTRY:-ghcr.io/ranjitsoma13}

seq=$1; app_version=$2; model_version=$3; shift 3
onnx=""; fault=""; channel=stable; notes=""; tamper=0
while (($#)); do
  case $1 in
    --onnx) onnx=$2; shift 2 ;;
    --fault) fault=$2; shift 2 ;;
    --channel) channel=$2; shift 2 ;;
    --notes) notes=$2; shift 2 ;;
    --tamper) tamper=1; shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done

on_builder() { ssh "$BUILDER" "cd $BUILDER_DIR && REGISTRY=$REGISTRY $*"; }
ref() { awk '/^REF/ {print $2}' | tail -1; }

echo "== app $app_version${fault:+ (fault: $fault)}"
app_ref=$(on_builder "release/build.sh app $app_version $fault" | ref)

if [[ -n $onnx ]]; then
  echo "== model $model_version from $onnx (engine build takes about 5 min)"
  model_ref=$(on_builder "release/build.sh model $onnx $model_version" | ref)
else
  model_ref=$(on_builder "docker buildx imagetools inspect $REGISTRY/edgedet-model:$model_version --format '{{.Manifest.Digest}}'")
  model_ref="$REGISTRY/edgedet-model@$model_ref"
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
on_builder "release/build.sh model-json $model_ref" > "$work/model.json"

echo "== signing manifest $seq"
python3 "$here/sign.py" make --sequence "$seq" --version "$app_version+$model_version" \
  --app-image "$app_ref" --app-version "$app_version" --model-image "$model_ref" \
  --model-json "$work/model.json" --notes "$notes" --out "$work/manifest"
if ((tamper)); then
  echo "== TAMPERING with the signed manifest (test)"
  sed -i 's/"notes": "/"notes": "tampered after signing. /' "$work/manifest/manifest.json"
fi

echo "== publishing to channel $channel"
dest="$BUILDER_DIR/release/out/manifest-$seq"
ssh "$BUILDER" "rm -rf $dest && mkdir -p $dest"
scp -q "$work/manifest/manifest.json" "$work/manifest/manifest.sig" "$BUILDER:$dest/"
on_builder "release/build.sh channel release/out/manifest-$seq $channel $seq" | ref
mkdir -p "$here/history"
cp "$work/manifest/manifest.json" "$here/history/manifest-$seq.json"
echo "done: release $seq ($app_version + $model_version) on $channel"
