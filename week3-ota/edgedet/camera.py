"""Frame sources: a V4L2 camera that reopens itself, or a video file looped from memory
(so the detector's own speed is measured, not the decoder's). From week 2."""
import time

import cv2


class Camera:
    """A V4L2 camera that reopens itself after repeated read failures (e.g. unplugged)."""

    def __init__(self, index, width, height, fourcc="MJPG", reopen_after=20):
        self.index, self.width, self.height, self.reopen_after = index, width, height, reopen_after
        self.fourcc = fourcc
        self.cap, self.fails, self.last_open = None, 0, 0.0
        self._open()

    def _open(self):
        if self.cap is not None:
            self.cap.release()
        self.last_open = time.monotonic()
        self.cap = cv2.VideoCapture(self.index, cv2.CAP_V4L2)
        if self.fourcc:
            # Uncompressed YUYV at 1280x720 saturates USB 2.0: the C510 then gives 10 FPS.
            # MJPEG gives 15 here (the rest is the camera's exposure in indoor light).
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if not self.cap.isOpened():
            print(f"Camera {self.index} not available; retrying", flush=True)

    def __call__(self):
        ok, frame = self.cap.read() if self.cap.isOpened() else (False, None)
        if ok:
            self.fails = 0
            return frame
        self.fails += 1
        # Reopen after a run of failures, at most every 2 s.
        if self.fails >= self.reopen_after and time.monotonic() - self.last_open > 2:
            print(f"Camera {self.index}: {self.fails} failed reads, reopening", flush=True)
            self._open()
        return None


def open_source(src, width, height, max_frames, fourcc):
    """Returns a function that yields the next frame (or None)."""
    if src.isdigit():
        return Camera(int(src), width, height, fourcc)
    cap = cv2.VideoCapture(src)
    frames = []
    while len(frames) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    if not frames:
        raise SystemExit(f"Could not read any frames from {src}")
    print(f"Loaded {len(frames)} frames from {src}", flush=True)
    state = {"i": 0}

    def nxt():
        f = frames[state["i"] % len(frames)]
        state["i"] += 1
        return f

    return nxt
