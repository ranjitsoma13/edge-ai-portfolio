"""YOLO11 pre- and post-processing in NumPy and OpenCV (replaces Ultralytics on the device).

Matches what Ultralytics does for a fixed 640x640 engine: letterbox with grey (114)
padding centred, RGB, 0-1 scaling; output (84, 8400) = box centre/size + 80 class
scores; per-class NMS at IoU 0.7, at most 300 boxes.
"""
import cv2
import numpy as np

from .trt_engine import Engine

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]


class Detector:
    def __init__(self, engine_path, conf=0.35, iou=0.7, max_det=300, multi_label=False):
        self.engine = Engine(engine_path)
        (self.in_name, self.inp), = self.engine.inputs.items()
        (self.out_name, self.out), = self.engine.outputs.items()
        _, _, self.h, self.w = self.inp.shape
        self.conf, self.iou, self.max_det, self.multi_label = conf, iou, max_det, multi_label
        self.names = COCO_NAMES
        self.lut = (np.arange(256, dtype=np.float32) / 255).astype(self.inp.dtype)

    def preprocess(self, frame):
        """Letterbox a BGR frame into the engine's input buffer; return scale and padding."""
        h0, w0 = frame.shape[:2]
        r = min(self.h / h0, self.w / w0)
        nh, nw = round(h0 * r), round(w0 * r)
        top, left = round((self.h - nh) / 2 - 0.1), round((self.w - nw) / 2 - 0.1)
        canvas = np.full((self.h, self.w, 3), 114, np.uint8)
        # Shrink with INTER_AREA, as Ultralytics' validator does (camera frames are 1280x720).
        interp = cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR
        resized = frame if (nh, nw) == (h0, w0) else cv2.resize(frame, (nw, nh), interpolation=interp)
        canvas[top:top + nh, left:left + nw] = resized
        # uint8 0..255 -> 0..1 in the engine's dtype through a 256-entry lookup table
        # (OpenCV's LUT, multithreaded): about 1 ms, against 7.5 ms for a float32 blob
        # converted to FP16 by NumPy. Then BGR HWC -> RGB CHW into the input buffer.
        scaled = cv2.LUT(canvas, self.lut)
        self.inp[0] = scaled[:, :, ::-1].transpose(2, 0, 1)
        return r, left, top

    def postprocess(self, r, left, top, shape):
        """Return (N, 6) float32 array: x1, y1, x2, y2, confidence, class, in frame pixels."""
        out = self.out[0].astype(np.float32).T          # (8400, 84)
        scores = out[:, 4:]
        if self.multi_label:                            # as Ultralytics' validator does
            i, j = np.nonzero(scores > self.conf)
            boxes, conf, cls = out[i, :4], scores[i, j], j
        else:
            cls = scores.argmax(1)
            conf = scores[np.arange(len(cls)), cls]
            keep = conf > self.conf
            boxes, conf, cls = out[keep, :4], conf[keep], cls[keep]
        if len(conf) == 0:
            return np.zeros((0, 6), np.float32)
        xywh = boxes.copy()
        xywh[:, :2] -= xywh[:, 2:] / 2                  # top-left x, y, width, height
        # No top_k here: OpenCV applies it BEFORE suppression (keeps the 300 best-scoring
        # candidates), which cost 0.3 points of mAP50-95. Limit to max_det afterwards;
        # the result is sorted by confidence. Candidates are capped like Ultralytics does.
        if len(conf) > 30000:
            top = np.argpartition(-conf, 30000)[:30000]
            xywh, conf, cls = xywh[top], conf[top], cls[top]
        idx = cv2.dnn.NMSBoxesBatched(xywh.tolist(), conf.tolist(), cls.tolist(), 0.0, self.iou)
        idx = np.asarray(idx, dtype=np.int64).reshape(-1)
        idx = idx[np.argsort(-conf[idx], kind="stable")][: self.max_det]
        det = np.empty((len(idx), 6), np.float32)
        det[:, 0:2] = xywh[idx, 0:2]
        det[:, 2:4] = xywh[idx, 0:2] + xywh[idx, 2:4]
        det[:, [0, 2]] = ((det[:, [0, 2]] - left) / r).clip(0, shape[1])
        det[:, [1, 3]] = ((det[:, [1, 3]] - top) / r).clip(0, shape[0])
        det[:, 4] = conf[idx]
        det[:, 5] = cls[idx]
        return det

    def __call__(self, frame):
        r, left, top = self.preprocess(frame)
        self.engine.infer()
        return self.postprocess(r, left, top, frame.shape)

    def close(self):
        self.engine.close()
