"""Microphone input and speaker output.

The C510 webcam microphone delivers 16 kHz mono, which is what the wake-word model,
the VAD and Whisper all want, so input needs no resampling. The monitor's HDMI audio
only takes 32/44.1/48 kHz, so speech from Piper (22.05 kHz) is resampled to 48 kHz.

The output stream is opened once and kept running, playing silence between sounds:
measured on the VE247, every newly opened HDMI audio stream loses its first 0.7-0.85 s
(the monitor's audio path re-locks), which would cut the first word of every reply.
"""
import queue
import threading
import time

import numpy as np
import sounddevice as sd
import soxr

RATE = 16000
CHUNK = 1280  # 80 ms: the frame size openWakeWord is built around


def find_device(name, kind):
    """Index of the first input/output device whose name contains `name`."""
    for i, d in enumerate(sd.query_devices()):
        if name.lower() in d["name"].lower() and d[f"max_{kind}_channels"] > 0:
            return i
    raise SystemExit(f"no {kind} audio device matching {name!r}; have: "
                     + ", ".join(d["name"] for d in sd.query_devices()))


class Mic:
    """Continuous 16 kHz capture into a queue of 80 ms int16 chunks."""

    def __init__(self, device="USB"):
        self.q = queue.Queue(maxsize=200)  # 16 s of audio; older chunks are dropped
        self.overflows = 0
        self.stream = sd.InputStream(
            device=find_device(device, "input"), samplerate=RATE, channels=1,
            dtype="int16", blocksize=CHUNK, callback=self._callback)

    def _callback(self, data, frames, t, status):
        if status.input_overflow:
            self.overflows += 1
        try:
            self.q.put_nowait(data[:, 0].copy())
        except queue.Full:
            self.overflows += 1

    def start(self):
        self.stream.start()

    def read(self, timeout=1.0):
        return self.q.get(timeout=timeout)

    def drain(self):
        """Throw away buffered audio (e.g. our own voice while we were speaking)."""
        n = 0
        while True:
            try:
                self.q.get_nowait()
                n += 1
            except queue.Empty:
                return n

    def close(self):
        self.stream.stop()
        self.stream.close()


class Speaker:
    """Plays mono float audio on the monitor through one always-open 48 kHz stereo
    stream (see the module docstring for why it never closes)."""

    OUT_RATE = 48000

    def __init__(self, device="VE247", volume=0.9):
        self.device = find_device(device, "output")
        self.volume = volume
        self.lock = threading.Lock()
        self.pending = []  # [array, position, started_event, done_event, start_time_holder]
        self.stream = sd.OutputStream(device=self.device, samplerate=self.OUT_RATE, channels=2,
                                      dtype="float32", blocksize=1024, callback=self._callback)
        self.stream.start()
        self.latency = self.stream.latency  # seconds from callback to the DAC

    def _callback(self, out, frames, t, status):
        out.fill(0)
        filled = 0
        with self.lock:
            while self.pending and filled < frames:
                item = self.pending[0]
                a, pos = item[0], item[1]
                if pos == 0:
                    item[4].append(time.perf_counter() + self.latency)
                    item[2].set()
                n = min(frames - filled, len(a) - pos)
                out[filled:filled + n, 0] = a[pos:pos + n]
                out[filled:filled + n, 1] = a[pos:pos + n]
                filled += n
                item[1] = pos + n
                if item[1] >= len(a):
                    self.pending.pop(0)
                    item[3].set()

    def play(self, audio, rate, wait=True):
        """Queue audio; by default block until it has been handed to the device.
        Returns the (estimated) time the first sample reaches the speaker."""
        a = np.asarray(audio, np.float32)
        if rate != self.OUT_RATE:
            a = soxr.resample(a, rate, self.OUT_RATE)
        a = np.clip(a * self.volume, -1, 1).astype(np.float32)
        item = [a, 0, threading.Event(), threading.Event(), []]
        with self.lock:
            self.pending.append(item)
        item[2].wait(timeout=5 + len(a) / self.OUT_RATE)
        if wait:
            item[3].wait(timeout=5 + len(a) / self.OUT_RATE)
            time.sleep(self.latency)  # let the last buffer drain to the speaker
        return item[4][0] if item[4] else time.perf_counter()

    def chime(self, rising=True):
        """A short two-tone beep: rising = "I'm listening", falling = "never mind"."""
        tones = (660, 990) if rising else (990, 660)
        t = np.arange(int(0.07 * self.OUT_RATE)) / self.OUT_RATE
        env = np.sin(np.pi * t / t[-1])
        a = np.concatenate([0.25 * env * np.sin(2 * np.pi * f * t) for f in tones])
        self.play(a, self.OUT_RATE)

    def close(self):
        self.stream.stop()
        self.stream.close()
