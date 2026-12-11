#!/usr/bin/env python3
"""Wake-word accuracy: false wake-ups per hour vs. missed wake-ups, per threshold.

  record  one continuous recording with a prompt every --gap-s seconds; say the wake word
          on each. Saved as datasets/wake/<tag>-stream.wav + .json (e.g. --tag 1m, --tag 3m).
  talk    record --seconds of your normal speech without the wake word (verifier negatives).
  eval    run openWakeWord over
            negatives: LibriSpeech test-clean (direct files, hours of speech that never
                       contain the wake word) and the over-the-air recordings;
            positives: your recordings;
          and report, for each threshold, false accepts per hour and the detection rate.

Scoring mirrors the assistant: 80 ms chunks, `patience` consecutive chunks above the
threshold, model reset after a detection, and a 2 s refractory period.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from voice.audio import CHUNK, RATE  # noqa: E402

DATA = Path.home() / "edge-ai-portfolio/datasets"
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def scores(model, key, audio):
    """Per-chunk wake-word scores for one recording (fresh model state)."""
    model.reset()
    n = len(audio) // CHUNK
    return np.array([model.predict(audio[i * CHUNK:(i + 1) * CHUNK])[key] for i in range(n)], np.float32)


def detections(s, threshold, patience, refractory_chunks=25):
    hits, run, i = 0, 0, 0
    while i < len(s):
        run = run + 1 if s[i] >= threshold else 0
        if run >= patience:
            hits += 1
            run = 0
            i += refractory_chunks
            continue
        i += 1
    return hits


def record(args):
    """One continuous recording, as the assistant listens: a prompt on screen every
    --gap-s seconds, no chime. (A first version recorded 2.5 s after a chime per take;
    people start talking during the chime, so the start of "Hey" was often cut off.)"""
    from voice.audio import Mic
    mic = Mic(args.mic)
    out = DATA / "wake"
    out.mkdir(parents=True, exist_ok=True)
    input(f"{args.tag}: say the wake word once each time you're prompted ({args.n} prompts, "
          f"every {args.gap_s:.1f} s). Press Enter to start. ")
    mic.start()
    chunks, prompts = [], []
    t_audio = 0.0
    lead = int(2 * RATE / CHUNK)  # 2 s of room noise first
    for _ in range(lead):
        chunks.append(mic.read())
    t_audio = len(chunks) * CHUNK / RATE
    for k in range(args.n):
        prompts.append(round(t_audio, 3))
        print(f"  ({k + 1}/{args.n})  say it now", flush=True)
        for _ in range(int(args.gap_s * RATE / CHUNK)):
            chunks.append(mic.read())
        t_audio = len(chunks) * CHUNK / RATE
    mic.close()
    sf.write(str(out / f"{args.tag}-stream.wav"), np.concatenate(chunks), RATE, subtype="PCM_16")
    (out / f"{args.tag}-stream.json").write_text(json.dumps(
        {"tag": args.tag, "gap_s": args.gap_s, "prompts_s": prompts, "overflows": mic.overflows}))
    print(f"saved {args.tag}-stream.wav; mic overflows {mic.overflows}")


def detection_times(s, threshold, patience, refractory_chunks=25):
    """Chunk indices where the assistant would wake (same rules as detections())."""
    out, run, i = [], 0, 0
    while i < len(s):
        run = run + 1 if s[i] >= threshold else 0
        if run >= patience:
            out.append(i)
            run = 0
            i += refractory_chunks
            continue
        i += 1
    return out


def evaluate(args):
    from voice.listen import WakeWord
    ww = WakeWord(args.wake_word, verifier=None)  # stock model; see wake_verifier.py
    model, key = ww.model, ww.key
    pad = np.zeros(RATE, np.int16)  # 1 s of silence before each positive, as in real use

    neg_sets = {"librispeech": sorted((DATA / "LibriSpeech/test-clean").glob("*/*/*.flac"))[: args.max_neg],
                "over-the-air": sorted((DATA / "librispeech-air").glob("*.wav"))}
    results = {"wake_word": args.wake_word, "patience": args.patience, "negatives": {}, "positives": {}}
    t0 = time.time()
    out_json = Path(args.out) / f"wake-{args.wake_word}-p{args.patience}.json"
    if args.positives_only and out_json.exists():  # keep the (slow) negatives from last time
        results["negatives"] = json.loads(out_json.read_text())["negatives"]
        neg_sets = {}
    for name, files in neg_sets.items():
        if not files:
            continue
        hours, fa, top = 0.0, {t: 0 for t in THRESHOLDS}, []
        for f in files:
            a, sr = sf.read(str(f), dtype="int16")
            hours += len(a) / sr / 3600
            s = scores(model, key, a)
            top.append((float(s.max()) if len(s) else 0.0, f.name))
            for t in THRESHOLDS:
                fa[t] += detections(s, t, args.patience)
        top.sort(reverse=True)
        results["negatives"][name] = {"hours": round(hours, 2), "files": len(files),
                                      "false_accepts": fa,
                                      "per_hour": {t: round(fa[t] / hours, 2) for t in THRESHOLDS},
                                      "highest_scores": top[:5]}
        print(f"{name}: {hours:.2f} h in {time.time() - t0:.0f} s; FA {fa}", flush=True)
    for meta_path in sorted((DATA / "wake").glob("*-stream.json")):
        meta = json.loads(meta_path.read_text())
        a, _ = sf.read(str(meta_path.with_suffix(".wav")), dtype="int16")
        s = scores(model, key, a)
        res = {"prompts": len(meta["prompts_s"]), "detected_pct": {}, "extra_wakes": {}}
        for t in THRESHOLDS:
            times = [i * CHUNK / RATE for i in detection_times(s, t, args.patience)]
            hit = sum(any(p <= x < p + meta["gap_s"] for x in times) for p in meta["prompts_s"])
            inside = sum(any(p <= x < p + meta["gap_s"] for p in meta["prompts_s"]) for x in times)
            res["detected_pct"][t] = round(100 * hit / len(meta["prompts_s"]), 1)
            res["extra_wakes"][t] = len(times) - inside
        # peak score in each prompt window, to see how close the misses were
        res["window_peaks"] = [round(float(s[int(p * RATE / CHUNK):int((p + meta["gap_s"]) * RATE / CHUNK)].max()), 3)
                               for p in meta["prompts_s"]]
        results["positives"][meta["tag"]] = res
        print(f"{meta['tag']}: detected % {res['detected_pct']}", flush=True)
    for tagdir in sorted(d for d in (DATA / "wake").glob("*") if d.is_dir()):
        files = sorted(tagdir.glob("*.wav"))
        if not files:
            continue
        found = {t: 0 for t in THRESHOLDS}
        peak = []
        for f in files:
            a, _ = sf.read(str(f), dtype="int16")
            s = scores(model, key, np.concatenate([pad, a]))
            peak.append(round(float(s.max()), 3))
            for t in THRESHOLDS:
                found[t] += detections(s, t, args.patience) > 0
        results["positives"][tagdir.name] = {"takes": len(files),
                                             "detected_pct": {t: round(100 * found[t] / len(files), 1)
                                                              for t in THRESHOLDS},
                                             "peak_scores": peak}
        print(f"{tagdir.name}: {found} of {len(files)}", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"wake-{args.wake_word}-p{args.patience}.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({k: v for k, v in results.items()}, indent=1)[:3000])


def talk(args):
    """Free speech from the same speaker, without the wake word: negatives for the
    voice-specific verifier (and a held-out check that it doesn't wake on you talking)."""
    from voice.audio import Mic
    mic = Mic(args.mic)
    out = DATA / "wake"
    out.mkdir(parents=True, exist_ok=True)
    input(f"{args.tag}: talk normally for {args.seconds} s (read something aloud, describe the room, "
          f"say other names) but never the wake word. Press Enter to start. ")
    mic.start()
    chunks, n = [], int(args.seconds * RATE / CHUNK)
    for i in range(n):
        chunks.append(mic.read())
        if i % int(10 * RATE / CHUNK) == 0:
            print(f"  {(n - i) * CHUNK // RATE} s left", flush=True)
    mic.close()
    sf.write(str(out / f"talk-{args.tag}.wav"), np.concatenate(chunks), RATE, subtype="PCM_16")
    print(f"saved talk-{args.tag}.wav; mic overflows {mic.overflows}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--tag", required=True, help="e.g. 1m or 3m")
    r.add_argument("--n", type=int, default=20)
    r.add_argument("--gap-s", type=float, default=3.5)
    r.add_argument("--mic", default="USB")
    t = sub.add_parser("talk")
    t.add_argument("--tag", required=True, help="e.g. 1m or 3m")
    t.add_argument("--seconds", type=int, default=120)
    t.add_argument("--mic", default="USB")
    e = sub.add_parser("eval")
    e.add_argument("--wake-word", default="hey_jarvis")
    e.add_argument("--patience", type=int, default=2)
    e.add_argument("--max-neg", type=int, default=100000, help="limit LibriSpeech files")
    e.add_argument("--out", default="results/wake")
    e.add_argument("--positives-only", action="store_true",
                   help="score only the recorded takes; reuse saved negatives")
    args = ap.parse_args()
    {"record": record, "talk": talk, "eval": evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
