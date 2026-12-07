#!/usr/bin/env python3
"""Create and sign release manifests (runs on the signing machine, never on a device).

    sign.py keygen                      # once: private key stays here, public key goes to devices
    sign.py make --sequence 3 --version 1.1.0 --app-image ...@sha256:... --app-version 1.1.0 \\
                 --model-image ...@sha256:... --model-json model.json --out dir/

The manifest pins every image by digest and the engine by SHA-256, so the signature
covers exactly the bytes a device will run. "sequence" only goes up: devices refuse
a manifest with a sequence at or below the one they run (no downgrade by replaying an
old, validly signed manifest). "expires" limits how long a stale manifest is trusted.
"""
import argparse
import base64
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

KEY_DIR = Path(os.environ.get("EDGE_OTA_KEY_DIR", Path.home() / ".config" / "edge-ota"))


def keygen(args):
    priv_path, pub_path = KEY_DIR / "release_key.pem", Path(args.pub_out)
    if priv_path.exists():
        raise SystemExit(f"{priv_path} exists; refusing to overwrite a release key")
    KEY_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    key = Ed25519PrivateKey.generate()
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption())
    fd = os.open(priv_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(pem)
    pub_path.write_bytes(key.public_key().public_bytes(serialization.Encoding.PEM,
                                                       serialization.PublicFormat.SubjectPublicKeyInfo))
    print(f"private key: {priv_path} (keep it off devices and out of git)\npublic key:  {pub_path}")


def make(args):
    key = serialization.load_pem_private_key((KEY_DIR / "release_key.pem").read_bytes(), password=None)
    model = json.loads(Path(args.model_json).read_text())
    for ref in (args.app_image, args.model_image):
        if "@sha256:" not in ref:
            raise SystemExit(f"{ref}: images must be pinned by digest")
    now = datetime.now(timezone.utc).replace(microsecond=0)
    manifest = {
        "schema": 1,
        "sequence": args.sequence,
        "version": args.version,
        "created": now.isoformat(),
        "expires": (now + timedelta(days=args.valid_days)).isoformat(),
        "device_types": args.device_type,
        "app": {"image": args.app_image, "version": args.app_version},
        "model": {"image": args.model_image, "version": model["model_version"],
                  "engine_sha256": model["engine_sha256"], "tensorrt": model["tensorrt_builder"]},
        "notes": args.notes,
    }
    raw = (json.dumps(manifest, indent=2) + "\n").encode()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_bytes(raw)
    (out / "manifest.sig").write_text(base64.b64encode(key.sign(raw)).decode() + "\n")
    print(raw.decode())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("keygen")
    k.add_argument("--pub-out", default="release_pub.pem")
    m = sub.add_parser("make")
    m.add_argument("--sequence", type=int, required=True)
    m.add_argument("--version", required=True)
    m.add_argument("--app-image", required=True)
    m.add_argument("--app-version", required=True)
    m.add_argument("--model-image", required=True)
    m.add_argument("--model-json", required=True, help="model.json from the model package")
    m.add_argument("--device-type", action="append", default=None)
    m.add_argument("--valid-days", type=int, default=30)
    m.add_argument("--notes", default="")
    m.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "make" and not args.device_type:
        args.device_type = ["jetson-orin-nano"]
    {"keygen": keygen, "make": make}[args.cmd](args)


if __name__ == "__main__":
    main()
