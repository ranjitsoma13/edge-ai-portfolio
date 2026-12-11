"""Live wake-word probe: once a second, print the mic peak level and the highest
wake-word score in that second. Also saves the audio, so a miss can be replayed."""
import argparse
import sys
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, __file__.rsplit("/bench/", 1)[0])
from voice.audio import RATE, Mic  # noqa: E402
from voice.listen import WakeWord  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seconds", type=float, default=30)
ap.add_argument("--mic", default="USB")
ap.add_argument("--out", default="runs/wake_probe.wav")
a = ap.parse_args()

wake = WakeWord("hey_jarvis", threshold=0.5)
input("Press Enter, then say 'Hey Jarvis' (and a question) several times... ")
mic = Mic(a.mic)
mic.start()
print(f"Say 'Hey Jarvis' a few times over the next {a.seconds:.0f} s", flush=True)
audio, peak, best, t0, t_sec = [], 0, 0.0, time.time(), time.time()
while time.time() - t0 < a.seconds:
    c = mic.read()
    audio.append(c)
    wake(c)
    peak = max(peak, int(np.abs(c.astype(np.int32)).max()))
    best = max(best, wake.last_score)
    if time.time() - t_sec >= 1:
        db = 20 * np.log10(max(peak, 1) / 32768)
        print(f"{time.time()-t0:5.1f}s  peak {db:6.1f} dBFS  wake {best:.3f}"
              + ("  <-- WAKE" if best >= 0.5 else ""), flush=True)
        peak, best, t_sec = 0, 0.0, time.time()
mic.close()
sf.write(a.out, np.concatenate(audio), RATE)
print(f"saved {a.out}; overflows {mic.overflows}")
