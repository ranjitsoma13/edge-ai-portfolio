#!/usr/bin/env python3
"""Voice-specific verifier for the stock "hey jarvis" model.

The stock openWakeWord model (trained on synthetic voices) scored clear "Hey Jarvis" from
the owner anywhere from 0.3 to 1.0, so it woke for about a third of them. openWakeWord's
answer is a custom verifier: a logistic regression on the same audio embeddings the wake
model sees, trained on a few clips of one speaker. When the stock score passes a low gate,
the verifier's probability replaces it, and the usual threshold + patience rule applies.

  train  positives: the 40 chime takes (datasets/wake-chime/*/*.wav)
         negatives: the first half of each talk-<tag>.wav (the owner talking normally)
                    plus over-the-air LibriSpeech (other voices through the same room)
  eval   held out: the continuous prompt streams (datasets/wake/*-stream.wav), the second
         half of each talk recording, and LibriSpeech (direct and over the air)

openWakeWord's own train_custom_verifier keeps positive frames only where the stock score
is already >= 0.5, i.e. exactly the takes that didn't need help; here the positive frames
are those above the gate instead.
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from openwakeword.custom_verifier_model import train_verifier_model
from openwakeword.model import Model

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from voice.audio import CHUNK, RATE  # noqa: E402
from voice.listen import MODELS  # noqa: E402
from wake_bench import DATA, THRESHOLDS, detection_times, detections  # noqa: E402

BASE = str(Path(MODELS) / "hey_jarvis_v0.1.onnx")
OUT = Path(__file__).resolve().parent.parent / "models/wake/hey_jarvis_verifier.pkl"


def load(path):
    a, sr = sf.read(str(path), dtype="int16")
    assert sr == RATE, path
    return a


def frame_features(model, key, audio, gate, offset=0):
    """Embedding windows (16 x 96) for every chunk whose stock score is >= gate."""
    model.reset()
    audio = audio[offset:]
    feats, s = [], []
    for i in range(len(audio) // CHUNK):
        p = model.predict(audio[i * CHUNK:(i + 1) * CHUNK])[key]
        s.append(p)
        if p >= gate:
            feats.append(model.preprocessor.get_features(model.model_inputs[key]))
    return feats, np.array(s)


def talk_halves():
    out = {}
    for f in sorted((DATA / "wake").glob("talk-*.wav")):
        a = load(f)
        h = len(a) // 2
        out[f.stem] = (a[:h], a[h:])
    return out


def train(args):
    m = Model(wakeword_model_paths=[BASE])
    key = list(m.models)[0]
    pad = np.zeros(RATE, np.int16)
    rng = np.random.default_rng(0)
    pos, neg = [], []
    takes = sorted((DATA / "wake-chime").glob("*/*.wav"))
    for f in takes:
        a = np.concatenate([pad, load(f), pad])
        for _ in range(args.augment):  # small start offsets give slightly different windows
            pos += frame_features(m, key, a, args.gate, int(rng.integers(0, CHUNK)))[0]
    for name, (first, _) in talk_halves().items():
        neg += frame_features(m, key, first, 0.0)[0]
    air = sorted((DATA / "librispeech-air").glob("*.wav"))[: args.air_neg]
    for f in air:
        neg += frame_features(m, key, load(f), 0.0)[0][::4]  # every 4th window is plenty
    print(f"positive windows {len(pos)} from {len(takes)} takes; negative windows {len(neg)} "
          f"(talk + {len(air)} over-the-air files)", flush=True)
    X = np.vstack(pos + neg)
    y = np.array([1] * len(pos) + [0] * len(neg))
    clf = train_verifier_model(X, y)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(clf, open(OUT, "wb"))
    print(f"saved {OUT}")


def evaluate(args):
    air_train = {f.name for f in sorted((DATA / "librispeech-air").glob("*.wav"))[: args.air_neg]}
    systems = {"stock": Model(wakeword_model_paths=[BASE]),
               "verifier": Model(wakeword_model_paths=[BASE], custom_verifier_models={"hey_jarvis_v0.1": str(OUT)},
                                 custom_verifier_threshold=args.gate)}
    res = {"gate": args.gate, "patience": args.patience, "systems": {}}
    for name, m in systems.items():
        key = list(m.models)[0]
        r = {"streams": {}, "negatives": {}}
        for meta_path in sorted((DATA / "wake").glob("*-stream.json")):
            meta = json.loads(meta_path.read_text())
            _, s = frame_features(m, key, load(meta_path.with_suffix(".wav")), 2.0)
            det = {}
            for t in THRESHOLDS:
                times = [i * CHUNK / RATE for i in detection_times(s, t, args.patience)]
                hit = sum(any(p <= x < p + meta["gap_s"] for x in times) for p in meta["prompts_s"])
                det[t] = round(100 * hit / len(meta["prompts_s"]), 1)
            r["streams"][meta["tag"]] = det
        negs = {"talk (held-out half)": [b for _, b in talk_halves().values()]}
        negs["over-the-air (not trained on)"] = [load(f) for f in sorted((DATA / "librispeech-air").glob("*.wav"))
                                                 if f.name not in air_train]
        negs["librispeech"] = [load(f) for f in sorted((DATA / "LibriSpeech/test-clean").glob("*/*/*.flac"))[: args.max_neg]]
        for nname, clips in negs.items():
            if not clips:
                continue
            hours = sum(len(c) for c in clips) / RATE / 3600
            fa = {t: 0 for t in THRESHOLDS}
            for c in clips:
                _, s = frame_features(m, key, c, 2.0)
                for t in THRESHOLDS:
                    fa[t] += detections(s, t, args.patience)
            r["negatives"][nname] = {"hours": round(hours, 3), "false_accepts": fa,
                                     "per_hour": {t: round(fa[t] / hours, 2) for t in THRESHOLDS}}
        res["systems"][name] = r
        print(name, json.dumps(r), flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"verifier-g{args.gate}-p{args.patience}.json").write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--gate", type=float, default=0.1, help="stock score that hands over to the verifier")
    ap.add_argument("--augment", type=int, default=5)
    ap.add_argument("--air-neg", type=int, default=150, help="over-the-air files used as negatives in training")
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--max-neg", type=int, default=600, help="LibriSpeech files in eval (~1.2 h)")
    ap.add_argument("--out", default="results/wake")
    args = ap.parse_args()
    t0 = time.time()
    train(args) if args.cmd == "train" else evaluate(args)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
