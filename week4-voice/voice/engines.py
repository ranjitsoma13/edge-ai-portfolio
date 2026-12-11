"""Clients for the three models.

Speech to text and the language model run as local servers (whisper.cpp's
whisper-server and llama.cpp's llama-server, both on the GPU), so the models stay
loaded between questions and can be restarted, swapped and benchmarked independently
of the assistant. Text to speech (Piper) runs in-process on the CPU.
"""
import io
import json
import re
import time
import wave

import numpy as np
import requests

from .audio import RATE


def wav_bytes(int16_audio, rate=RATE):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.asarray(int16_audio, np.int16).tobytes())
    return buf.getvalue()


class Whisper:
    def __init__(self, url="http://127.0.0.1:8081"):
        self.url = url.rstrip("/") + "/inference"
        self.session = requests.Session()

    def transcribe(self, int16_audio):
        """Returns (text, milliseconds)."""
        t = time.perf_counter()
        r = self.session.post(self.url, files={"file": ("a.wav", wav_bytes(int16_audio), "audio/wav")},
                              data={"response_format": "json", "temperature": "0.0"}, timeout=60)
        r.raise_for_status()
        text = r.json().get("text", "")
        return clean_transcript(text), (time.perf_counter() - t) * 1000


def clean_transcript(text):
    """Whisper marks non-speech as [BLANK_AUDIO], (music), * coughs * etc."""
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*", " ", text)
    return " ".join(text.split())


class LLM:
    """OpenAI-compatible streaming chat against llama-server, with tool calls."""

    def __init__(self, url="http://127.0.0.1:8082", max_tokens=200, temperature=0.3):
        self.url = url.rstrip("/") + "/v1/chat/completions"
        self.session = requests.Session()
        self.max_tokens = max_tokens
        self.temperature = temperature

    def stream(self, messages, tools=None):
        """Yields ("text", delta) as tokens arrive, then ("done", info) where info has
        tool_calls (list), ttft_ms, total_ms, tokens and timings from llama-server."""
        body = {"messages": messages, "stream": True, "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                # Qwen3.5 and Gemma 4 can "think" first; for a spoken reply that is
                # seconds of silence, so it is switched off.
                "chat_template_kwargs": {"enable_thinking": False},
                "stream_options": {"include_usage": True}}
        if tools:
            body["tools"] = tools
        t0 = time.perf_counter()
        ttft, calls, usage, timings, finish = None, {}, {}, {}, None
        with self.session.post(self.url, json=body, stream=True, timeout=120) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith(b"data: "):
                    continue
                data = line[6:]
                if data == b"[DONE]":
                    break
                ev = json.loads(data)
                usage = ev.get("usage") or usage
                timings = ev.get("timings") or timings
                for ch in ev.get("choices", []):
                    finish = ch.get("finish_reason") or finish
                    d = ch.get("delta", {})
                    if d.get("content"):
                        if ttft is None:
                            ttft = (time.perf_counter() - t0) * 1000
                        yield "text", d["content"]
                    for tc in d.get("tool_calls") or []:
                        if ttft is None:
                            ttft = (time.perf_counter() - t0) * 1000
                        c = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "arguments": ""})
                        c["id"] = tc.get("id") or c["id"]
                        f = tc.get("function", {})
                        c["name"] += f.get("name") or ""
                        c["arguments"] += f.get("arguments") or ""
        yield "done", {"tool_calls": [calls[k] for k in sorted(calls)], "ttft_ms": ttft,
                       "total_ms": (time.perf_counter() - t0) * 1000, "finish": finish,
                       "prompt_tokens": usage.get("prompt_tokens"),
                       "tokens": usage.get("completion_tokens"),
                       "decode_tok_s": timings.get("predicted_per_second"),
                       "prefill_tok_s": timings.get("prompt_per_second")}


class Voice:
    """Piper text to speech on the CPU (ONNX Runtime)."""

    def __init__(self, model="models/piper/en_US-lessac-medium.onnx"):
        from piper import PiperVoice  # imported here: slow import, not needed by benchmarks
        self.voice = PiperVoice.load(model)
        self.rate = self.voice.config.sample_rate

    def synth(self, text):
        """Returns (float32 audio, milliseconds)."""
        t = time.perf_counter()
        chunks = list(self.voice.synthesize(text))
        a = np.concatenate([c.audio_float_array for c in chunks]) if chunks else np.zeros(0, np.float32)
        return a, (time.perf_counter() - t) * 1000


SENTENCE_END = re.compile(r"(?<=[.!?;:])\s+")


def sentences(deltas):
    """Regroup a token stream into sentences, so speech can start after the first
    sentence instead of after the whole reply."""
    buf = ""
    for d in deltas:
        buf += d
        parts = SENTENCE_END.split(buf)
        for s in parts[:-1]:
            if s.strip():
                yield s.strip()
        buf = parts[-1]
    if buf.strip():
        yield buf.strip()


def speakable(text):
    """Strip what a TTS voice would read out literally (markdown, emoji, URLs)."""
    text = re.sub(r"[*_#`>|]", "", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[^\w\s.,!?;:'\"%°/-]", "", text)
    return " ".join(text.split())
