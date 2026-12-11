#!/usr/bin/env python3
"""Speech-to-text accuracy and speed on LibriSpeech test-clean, two ways.

  record  play a fixed random sample of utterances through the monitor speaker and
          record them with the webcam mic (once; the recordings are reused);
  eval    transcribe either the original files (--set direct) or the recordings
          (--set air) with whichever model whisper-server is running, and report
          word error rate (WER) and latency.

WER uses Whisper's English text normaliser on both sides, so "Mr." vs "mister" and
"20" vs "twenty" are not counted as errors.
"""
import argparse
import json
import random
import statistics
import sys
import threading
import time
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from voice.engines import Whisper  # noqa: E402

LS = Path.home() / "edge-ai-portfolio/datasets/LibriSpeech/test-clean"
AIR = Path.home() / "edge-ai-portfolio/datasets/librispeech-air"


def sample(n, seed=0, max_s=None):
    refs = {}
    for t in sorted(LS.glob("*/*/*.trans.txt")):
        for line in t.read_text().splitlines():
            uid, text = line.split(" ", 1)
            refs[uid] = (t.parent / f"{uid}.flac", text)
    ids = sorted(refs)
    if max_s:
        cache = LS / "durations.json"  # reading 2,620 headers is slow on an SD card
        dur = json.loads(cache.read_text()) if cache.exists() else {}
        if len(dur) < len(ids):
            dur = {i: sf.info(str(refs[i][0])).duration for i in ids}
            cache.write_text(json.dumps(dur))
        ids = [i for i in ids if dur[i] <= max_s]
    random.Random(seed).shuffle(ids)
    return [(i, *refs[i]) for i in ids[:n]]


def record(args):
    """Mic and speaker streams stay open for the whole run, as in the assistant: a newly
    opened HDMI stream loses its first ~0.8 s, and the webcam mic gives a loud burst
    for ~0.4 s whenever its stream opens."""
    import sounddevice as sd
    from voice.audio import RATE, Speaker, find_device
    spk = Speaker(args.speaker, volume=args.volume)
    AIR.mkdir(parents=True, exist_ok=True)
    items = sample(args.n, max_s=args.max_s)
    chunks, lock = [], threading.Lock()

    def cb(d, f, t, s):
        with lock:
            chunks.append(d[:, 0].copy())

    t0 = time.time()
    with sd.InputStream(device=find_device(args.mic, "input"), samplerate=RATE, channels=1,
                        dtype="int16", callback=cb):
        time.sleep(1.0)  # let the mic's switch-on burst pass
        for k, (uid, path, _) in enumerate(items):
            out = AIR / f"{uid}.wav"
            if out.exists():
                continue
            a, sr = sf.read(str(path), dtype="float32")
            with lock:
                start = len(chunks)
            time.sleep(0.3)
            spk.play(a, sr)
            time.sleep(0.5)
            with lock:
                rec = np.concatenate(chunks[start:])
            sf.write(str(out), rec, RATE, subtype="PCM_16")
            if k % 20 == 0:
                print(f"{k}/{len(items)} recorded, {time.time() - t0:.0f} s", flush=True)
    spk.close()
    print("done", flush=True)


def evaluate(args):
    from whisper_normalizer.english import EnglishTextNormalizer
    norm = EnglishTextNormalizer()
    stt = Whisper(args.url)
    items = sample(args.n, max_s=args.max_s)
    stt.transcribe(np.zeros(16000, np.int16))  # warm-up
    rows, refs, hyps = [], [], []
    for uid, path, ref in items:
        p = AIR / f"{uid}.wav" if args.set == "air" else path
        if not p.exists():
            continue
        a, sr = sf.read(str(p), dtype="int16")
        assert sr == 16000
        hyp, ms = stt.transcribe(a)
        r, h = norm(ref), norm(hyp)
        refs.append(r)
        hyps.append(h)
        rows.append({"id": uid, "audio_s": round(len(a) / sr, 2), "ms": round(ms, 1),
                     "wer": round(jiwer.wer(r, h), 4) if r else None, "ref": r, "hyp": h})
    ms = [r["ms"] for r in rows]
    short = [r["ms"] for r in rows if r["audio_s"] <= 5]
    summary = {
        "model": args.name, "set": args.set, "utterances": len(rows),
        "audio_minutes": round(sum(r["audio_s"] for r in rows) / 60, 1),
        "wer_pct": round(100 * jiwer.wer(refs, hyps), 2),
        "latency_ms_median": round(statistics.median(ms)),
        "latency_ms_p90": round(sorted(ms)[int(0.9 * (len(ms) - 1))]),
        "latency_ms_median_clips_le_5s": round(statistics.median(short)) if short else None,
        "real_time_factor": round(sum(ms) / 1000 / sum(r["audio_s"] for r in rows), 3),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}-{args.set}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / f"{args.name}-{args.set}.summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def evaluate_parakeet(args):
    """Parakeet TDT 0.6B via whisper.cpp's parakeet-cli (no server mode yet), so all
    clips go through one process: accuracy plus batch throughput, not per-request
    latency."""
    import subprocess
    from whisper_normalizer.english import EnglishTextNormalizer
    norm = EnglishTextNormalizer()
    items = [(u, AIR / f"{u}.wav" if args.set == "air" else p, r) for u, p, r in sample(args.n, max_s=args.max_s)]
    items = [it for it in items if it[1].exists()]
    cmd = [str(Path.home() / "src/whisper.cpp/build/bin/parakeet-cli"), "-m", args.model, "-np"]
    t0 = time.perf_counter()
    subprocess.run(cmd + [str(items[0][1])], capture_output=True, check=True)
    load_s = time.perf_counter() - t0  # one file: mostly model load
    t0 = time.perf_counter()
    out = subprocess.run(cmd + [str(p) for _, p, _ in items], capture_output=True, text=True, check=True)
    wall = time.perf_counter() - t0 - load_s
    hyps = [h for h in out.stdout.splitlines() if h.strip()]
    if len(hyps) != len(items):
        raise SystemExit(f"parakeet-cli returned {len(hyps)} lines for {len(items)} files")
    audio_s = sum(sf.info(str(p)).duration for _, p, _ in items)
    refs = [norm(r) for _, _, r in items]
    hn = [norm(h) for h in hyps]
    rows = [{"id": u, "ref": r, "hyp": h} for (u, _, _), r, h in zip(items, refs, hn)]
    summary = {"model": "parakeet-tdt-0.6b-v3", "set": args.set, "utterances": len(rows),
               "wer_pct": round(100 * jiwer.wer(refs, hn), 2),
               "batch_real_time_factor": round(wall / audio_s, 3),
               "model_load_s": round(load_s, 1)}
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"parakeet-{args.set}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (outdir / f"parakeet-{args.set}.summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--speaker", default="VE247")
    r.add_argument("--mic", default="USB")
    r.add_argument("--volume", type=float, default=0.9)
    e = sub.add_parser("eval")
    e.add_argument("--url", default="http://127.0.0.1:8081")
    e.add_argument("--name", required=True)
    e.add_argument("--set", choices=["direct", "air"], default="direct")
    e.add_argument("--out", default="results/stt")
    k = sub.add_parser("parakeet")
    k.add_argument("--model", default=str(Path.home() / "models/whisper/ggml-parakeet-tdt-0.6b-v3-f16.bin"))
    k.add_argument("--set", choices=["direct", "air"], default="direct")
    k.add_argument("--out", default="results/stt")
    for p in (r, e, k):
        p.add_argument("--n", type=int, default=300)
        p.add_argument("--max-s", type=float, default=20.0,
                       help="skip utterances longer than this (whisper-server takes 30 s max)")
    args = ap.parse_args()
    {"record": record, "eval": evaluate, "parakeet": evaluate_parakeet}[args.cmd](args)


if __name__ == "__main__":
    main()
