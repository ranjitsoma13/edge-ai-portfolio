#!/usr/bin/env python3
"""GPU sharing: how much does the assistant slow the detector, and vice versa?

The detector (week 3 container) and the assistant's models share one GPU and one
8 GB memory. With the detector running and publishing over MQTT, this runs phases of
--phase-s seconds each and records the detector's FPS (from edge/<dev>/detector), power
and temperature (edge/<dev>/system), and the work the assistant got done:

  idle      assistant servers loaded but not working (baseline)
  llm       llama-server generating continuously
  stt       whisper-server transcribing back-to-back 5 s clips
  both      the two at once (worst case: a question being answered)
  idle2     baseline again, to catch drift (thermal, clocks)
"""
import argparse
import json
import statistics
import sys
import threading
import time
from pathlib import Path

import numpy as np
import paho.mqtt.client as mqtt
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from voice.engines import LLM, Whisper  # noqa: E402

PROMPT = [{"role": "user", "content": "Write a long, detailed story about a lighthouse keeper."}]


class Watch:
    def __init__(self, device, host):
        self.samples = []  # (t, kind, payload)
        self.c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self.c.on_connect = lambda c, u, f, rc, p: c.subscribe([(f"edge/{device}/detector", 0),
                                                              (f"edge/{device}/system", 0)])
        self.c.on_message = lambda c, u, m: self.samples.append(
            (time.time(), m.topic.rsplit("/", 1)[-1], json.loads(m.payload)))
        self.c.connect(host, 1883)
        self.c.loop_start()

    def window(self, t0, t1, kind, key):
        return [p[key] for t, k, p in self.samples if t0 <= t <= t1 and k == kind and p.get(key) is not None]


def worker(fn, stop, out):
    while not stop.is_set():
        out.append(fn())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase-s", type=float, default=60)
    ap.add_argument("--device-id", default="soma")
    ap.add_argument("--broker", default="127.0.0.1")
    ap.add_argument("--clip", default=str(Path.home() / "edge-ai-portfolio/datasets/LibriSpeech/test-clean/"
                                          "1089/134686/1089-134686-0002.flac"))
    ap.add_argument("--no-detector", action="store_true",
                    help="detector stopped: measure the assistant's speed alone")
    ap.add_argument("--name", default="contention")
    ap.add_argument("--out", default="results/contention")
    args = ap.parse_args()

    w = Watch(args.device_id, args.broker)
    llm, stt = LLM(max_tokens=400), Whisper()
    clip, _ = sf.read(args.clip, dtype="int16")
    clip = clip[:5 * 16000]

    def gen():
        info = {}
        for kind, v in llm.stream(PROMPT):
            if kind == "done":
                info = v
        return info.get("decode_tok_s") or 0

    def transcribe():
        _, ms = stt.transcribe(clip)
        return ms

    time.sleep(5)
    if not args.no_detector and not w.window(time.time() - 5, time.time(), "detector", "fps"):
        raise SystemExit("no detector messages: is the detector running?")
    phases = [("idle", []), ("llm", [gen]), ("stt", [transcribe]), ("both", [gen, transcribe]), ("idle2", [])]
    results = []
    for name, fns in phases:
        stop, outs, threads = threading.Event(), [[] for _ in fns], []
        for fn, out in zip(fns, outs):
            threads.append(threading.Thread(target=worker, args=(fn, stop, out), daemon=True))
            threads[-1].start()
        t0 = time.time()
        time.sleep(args.phase_s)
        stop.set()
        for t in threads:
            t.join(timeout=60)
        t1 = time.time()
        a = t0 + 5  # skip the ramp at the start of each phase
        fps = w.window(a, t1, "detector", "fps")
        r = {"phase": name, "detector_fps_median": round(statistics.median(fps), 1) if fps else None,
             "detector_fps_min": round(min(fps), 1) if fps else None,
             # The camera caps the detector at 15 FPS, so contention shows up in the time
             # per frame (GPU inference, whole loop) long before it shows in FPS.
             "inference_ms_median": round(statistics.median(w.window(a, t1, "detector", "inf_ms") or [0]), 2),
             "inference_p95_ms_median": round(statistics.median(w.window(a, t1, "detector", "inf_p95_ms") or [0]), 2),
             "loop_p95_ms_median": round(statistics.median(w.window(a, t1, "detector", "loop_p95_ms") or [0]), 2),
             "power_w_mean": round(float(np.mean(w.window(a, t1, "system", "power_w") or [0])), 2),
             "gpu_load_pct_mean": round(float(np.mean(w.window(a, t1, "system", "gpu_load_pct") or [0])), 1),
             "tj_temp_c_max": max(w.window(a, t1, "system", "tj_temp_c") or [0])}
        for fn, out in zip(fns, outs):
            if fn is gen and out:
                r["llm_decode_tok_s_median"] = round(statistics.median(out), 1)
            if fn is transcribe and out:
                r["stt_ms_median_5s_clip"] = round(statistics.median(out))
        results.append(r)
        print(json.dumps(r), flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"{args.name}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
