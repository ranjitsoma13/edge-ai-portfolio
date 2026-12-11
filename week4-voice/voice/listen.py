"""Wake word and end-of-utterance detection, both on the CPU.

openWakeWord scores every 80 ms chunk; Silero VAD (bundled with openWakeWord) decides
when the user has started and stopped talking after the wake word.
"""
import os

import numpy as np
import openwakeword
from openwakeword.model import Model
from openwakeword.vad import VAD

MODELS = os.path.join(os.path.dirname(openwakeword.__file__), "resources", "models")
# Optional voice-specific verifier (bench/wake_verifier.py); used when present.
VERIFIERS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "wake")


class WakeWord:
    def __init__(self, name="hey_jarvis", threshold=0.5, patience=2, verifier="auto", verifier_gate=0.1):
        path = os.path.join(MODELS, f"{name}_v0.1.onnx")
        if verifier == "auto":
            verifier = os.path.join(VERIFIERS, f"{name}_verifier.pkl")
            verifier = verifier if os.path.exists(verifier) else None
        # With a verifier, any chunk whose stock score passes `verifier_gate` is re-scored by a
        # small classifier trained on the owner's voice; threshold and patience then apply as usual.
        self.verifier = verifier
        self.model = Model(wakeword_model_paths=[path],
                           custom_verifier_models={f"{name}_v0.1": verifier} if verifier else {},
                           custom_verifier_threshold=verifier_gate)
        self.key = list(self.model.models)[0]
        self.threshold = threshold
        # Require `patience` consecutive 80 ms chunks above threshold: cuts one-chunk
        # false triggers at the cost of ~80 ms extra latency.
        self.patience = patience
        self.hits = 0
        self.last_score = 0.0

    def __call__(self, chunk):
        self.last_score = float(self.model.predict(chunk)[self.key])
        self.hits = self.hits + 1 if self.last_score >= self.threshold else 0
        return self.hits >= self.patience

    def reset(self):
        """Clear the model's audio buffer, so audio from before (or our own voice)
        can't complete a detection."""
        self.model.reset()
        self.hits = 0


class Endpointer:
    """Collects one utterance after the wake word.

    States: waiting for speech -> in speech -> done after `silence_ms` of non-speech.
    Gives up if no speech starts within `start_timeout_s`; cuts off at `max_s`.
    """

    def __init__(self, threshold=0.5, silence_ms=700, start_timeout_s=5.0, max_s=12.0,
                 preroll_chunks=3):
        self.vad = VAD()
        self.threshold = threshold
        self.silence_chunks = max(1, silence_ms // 80)
        self.start_chunks = int(start_timeout_s * 1000 / 80)
        self.max_chunks = int(max_s * 1000 / 80)
        self.preroll_chunks = preroll_chunks
        self.reset()

    def reset(self):
        self.vad.reset_states()
        self.chunks, self.speech_started, self.quiet, self.n = [], False, 0, 0

    def __call__(self, chunk):
        """Feed one 80 ms chunk. Returns None while listening, otherwise
        ("speech", int16 audio) or ("timeout", None)."""
        self.n += 1
        p = self.vad.predict(chunk, frame_size=640)
        self.chunks.append(chunk)
        if not self.speech_started:
            if p >= self.threshold:
                self.speech_started = True
                # keep a little audio from just before speech was detected
                self.chunks = self.chunks[-(self.preroll_chunks + 1):]
            elif self.n >= self.start_chunks:
                return "timeout", None
            else:
                self.chunks = self.chunks[-self.preroll_chunks:]
            return None
        self.quiet = self.quiet + 1 if p < self.threshold else 0
        if self.quiet >= self.silence_chunks or self.n >= self.max_chunks:
            return "speech", np.concatenate(self.chunks)
        return None
