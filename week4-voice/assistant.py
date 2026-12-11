#!/usr/bin/env python3
"""Offline voice assistant for the Jetson: wake word -> speech to text -> LLM with tools
-> text to speech, with every stage timed.

  mic (C510, 16 kHz) -> openWakeWord "hey jarvis" (CPU) -> Silero VAD end of speech (CPU)
  -> whisper.cpp server (GPU) -> llama.cpp server with tool calls (GPU)
  -> Piper, sentence by sentence (CPU) -> monitor speaker over HDMI

Tools read the week 2/3 detector's MQTT data, so "what do you see?" and "how hot are
you?" are answered from live measurements. Each turn's timings go to runs/turns.jsonl
and to MQTT edge/<device>/voice.

Modes: default listens on the mic; --text reads questions from stdin (no audio in);
--wav FILE... answers recorded questions (for repeatable latency runs).
"""
import argparse
import json
import queue
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np

from voice.audio import RATE, Mic, Speaker
from voice.dialog import answer
from voice.engines import LLM, Voice, Whisper, speakable
from voice.tools import EdgeState

class Speech:
    """Speaks sentences in order on a worker thread, so the next sentence is
    synthesised while the LLM is still generating."""

    def __init__(self, voice, speaker):
        self.voice, self.speaker = voice, speaker
        self.q = queue.Queue()
        self.first_audio_at = None
        self.first_synth_ms = None
        self.idle = threading.Event()
        self.idle.set()
        threading.Thread(target=self._run, daemon=True).start()

    def begin_turn(self):
        self.first_audio_at, self.first_synth_ms = None, None

    def say(self, text):
        text = speakable(text)
        if text:
            self.idle.clear()
            self.q.put(text)

    def wait(self):
        self.q.join()
        self.idle.wait()

    def _run(self):
        while True:
            text = self.q.get()
            audio, ms = self.voice.synth(text)
            if self.first_synth_ms is None:
                self.first_synth_ms = ms
            started = self.speaker.play(audio, self.voice.rate) if self.speaker else time.perf_counter()
            if self.first_audio_at is None:
                self.first_audio_at = started
            self.q.task_done()
            if self.q.empty():
                self.idle.set()


class Assistant:
    def __init__(self, args):
        self.args = args
        self.stt = Whisper(args.whisper_url)
        self.llm = LLM(args.llm_url, max_tokens=args.max_tokens)
        self.edge = EdgeState(args.device_id, args.broker)
        self.speaker = None if args.mute else Speaker(args.speaker)
        voice = Voice(args.voice)
        voice.synth("Ready.")  # warm-up: the first synthesis was 0.5-0.7 s slower
        self.speech = Speech(voice, self.speaker)
        self.history = []  # past user/assistant turns (text only)
        self.last_turn_at = 0.0
        self.log = Path(args.log)
        self.log.parent.mkdir(parents=True, exist_ok=True)

    def respond(self, text, t_end, extra=None):
        """Answer one question. t_end = when the question ended (perf_counter)."""
        rec = {"ts": time.time(), "question": text, **(extra or {})}
        if time.time() - self.last_turn_at > self.args.forget_s:
            self.history = []
        history = self.history[-2 * self.args.keep_turns:]
        self.speech.begin_turn()
        reply, calls_made, rounds = answer(self.llm, self.edge, history, text, self.speech.say)
        if not reply.strip():
            reply = "Sorry, I don't have an answer for that."
            self.speech.say(reply)
        self.speech.wait()
        first = self.speech.first_audio_at
        rec.update({
            "reply": reply, "tool_calls": calls_made, "llm_rounds": rounds,
            "llm_ms": round(sum(r["total_ms"] or 0 for r in rounds), 1),
            "first_sentence_tts_ms": round(self.speech.first_synth_ms or 0, 1),
            "response_ms": round((first - t_end) * 1000, 1) if first else None,
        })
        self.history += [{"role": "user", "content": text}, {"role": "assistant", "content": reply}]
        self.last_turn_at = time.time()
        self.record(rec)
        return rec

    def hear_and_respond(self, audio, t_end, extra):
        utter_s = len(audio) / RATE
        text, stt_ms = self.stt.transcribe(audio)
        extra = dict(extra, utterance_s=round(utter_s, 2), stt_ms=round(stt_ms, 1))
        print(f"  heard ({stt_ms:.0f} ms): {text!r}", flush=True)
        if len(text) < 2:
            self.record(dict(extra, ts=time.time(), question="", reply="", empty=True))
            return None
        return self.respond(text, t_end, extra)

    def record(self, rec):
        with self.log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        slim = {k: v for k, v in rec.items() if k not in ("tool_calls", "llm_rounds")}
        slim["tools"] = ",".join(c["name"] for c in rec.get("tool_calls", []))
        self.edge.publish("voice", slim)
        if rec.get("reply"):
            print(f"  said: {rec['reply']!r}\n  "
                  f"stt {rec.get('stt_ms', '-')} ms | llm {rec.get('llm_ms')} ms "
                  f"(ttft {rec['llm_rounds'][0]['ttft_ms'] and round(rec['llm_rounds'][0]['ttft_ms'])} ms, "
                  f"{len(rec['llm_rounds'])} round(s)) | first TTS {rec['first_sentence_tts_ms']} ms | "
                  f"end of question -> first audio {rec['response_ms']} ms", flush=True)

    # ---- modes ---------------------------------------------------------------

    def run_text(self):
        for line in sys.stdin:
            if line.strip():
                self.respond(line.strip(), time.perf_counter())

    def run_wavs(self, paths):
        import soundfile as sf
        for p in paths:
            a, sr = sf.read(p, dtype="int16")
            assert sr == RATE and a.ndim == 1, f"{p}: need 16 kHz mono"
            print(p, flush=True)
            self.hear_and_respond(a, time.perf_counter(), {"source": str(p)})

    def run_mic(self):
        from voice.listen import Endpointer, WakeWord
        wake = WakeWord(self.args.wake_word, self.args.wake_threshold,
                        verifier=None if self.args.no_verifier else "auto")
        print(f"wake verifier: {wake.verifier or 'none (stock model only)'}", flush=True)
        follow = Endpointer(silence_ms=self.args.silence_ms, start_timeout_s=self.args.follow_up_s)
        first = Endpointer(silence_ms=self.args.silence_ms)
        mic = Mic(self.args.mic)
        running = True

        def stop(*_):
            nonlocal running
            running = False

        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)
        mic.start()
        print(f"Listening for '{self.args.wake_word}'...", flush=True)
        ep, t_wake, wake_score = None, None, None
        wakes = 0
        while running:
            try:
                chunk = mic.read()
            except queue.Empty:
                continue
            if ep is None:
                if wake(chunk):
                    wakes += 1
                    wake_score = wake.last_score
                    t_wake = time.perf_counter()
                    print(f"wake ({wake_score:.2f})", flush=True)
                    self.edge.publish("voice_wake", {"ts": time.time(), "score": round(wake_score, 3)})
                    if self.speaker:
                        self.speaker.chime()
                    mic.drain()  # the chime itself
                    ep = first
                    ep.reset()
                continue
            r = ep(chunk)
            if r is None:
                continue
            kind, audio = r
            t_end = time.perf_counter()
            if kind == "timeout":
                if ep is first and self.speaker:
                    self.speaker.chime(rising=False)
                ep = None
            else:
                self.hear_and_respond(audio, t_end, {
                    "wake_score": round(wake_score, 3) if ep is first else None,
                    "follow_up": ep is follow,
                    "wake_to_end_ms": round((t_end - t_wake) * 1000) if ep is first else None})
                if self.args.follow_up_s > 0:
                    if self.speaker:
                        self.speaker.chime()
                    ep = follow
                    ep.reset()
                else:
                    ep = None
            mic.drain()  # our own voice and the chime
            wake.reset()
        mic.close()
        print(f"stopped; {wakes} wake-ups, {mic.overflows} mic overflows", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--text", action="store_true", help="type questions instead of speaking")
    ap.add_argument("--wav", nargs="+", help="answer these 16 kHz mono recordings")
    ap.add_argument("--whisper-url", default="http://127.0.0.1:8081")
    ap.add_argument("--llm-url", default="http://127.0.0.1:8082")
    ap.add_argument("--voice", default="models/piper/en_US-lessac-medium.onnx")
    ap.add_argument("--mic", default="USB", help="input device name substring")
    ap.add_argument("--speaker", default="VE247", help="output device name substring")
    ap.add_argument("--mute", action="store_true", help="synthesise speech but don't play it")
    ap.add_argument("--wake-word", default="hey_jarvis")
    ap.add_argument("--wake-threshold", type=float, default=0.5)
    ap.add_argument("--no-verifier", action="store_true",
                    help="ignore models/wake/<wake word>_verifier.pkl and use the stock model alone")
    ap.add_argument("--silence-ms", type=int, default=1000,
                    help="silence that ends a question (700 cut people off when they paused to think)")
    ap.add_argument("--follow-up-s", type=float, default=4.0,
                    help="listen this long for a follow-up without the wake word (0 = off)")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--keep-turns", type=int, default=3, help="conversation turns remembered")
    ap.add_argument("--forget-s", type=float, default=120, help="forget the conversation after this idle time")
    ap.add_argument("--device-id", default="soma")
    ap.add_argument("--broker", default="127.0.0.1")
    ap.add_argument("--log", default="runs/turns.jsonl")
    args = ap.parse_args()
    a = Assistant(args)
    try:
        if args.text:
            a.run_text()
        elif args.wav:
            a.run_wavs(args.wav)
        else:
            a.run_mic()
    finally:
        a.edge.close()


if __name__ == "__main__":
    main()
