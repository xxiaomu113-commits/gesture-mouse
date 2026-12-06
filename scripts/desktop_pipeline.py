"""Latest-frame capture, inference and display packets for the desktop preview."""

from dataclasses import dataclass
from threading import Condition, Thread
from time import perf_counter

from PIL import Image, ImageDraw, ImageOps

from stage02_data import overlay


@dataclass(frozen=True)
class PreviewFrame:
    id: int
    captured: float
    image: Image.Image


@dataclass(frozen=True)
class AnalysisFrame(PreviewFrame):
    ready: float
    drawing_ms: float
    label: str
    state: str
    tip: tuple
    detail: dict
    confidence: float


class DesktopPipeline:
    def __init__(self, runtime, cv2, *, trace_three=False):
        self.runtime, self.cv2 = runtime, cv2
        self.inference_options = {"trace_three": True} if trace_three else {}
        self.mirror = runtime.c["mirror"]
        self.condition = Condition()
        self.preview = self.result = self.pending = None
        self.failure = None
        self.closed = False
        self.worker = Thread(target=self.analyze, name="desktop-inference", daemon=True)
        self.worker.start()

    def push(self, packet):
        _, captured, bgr = packet
        if bgr is None:
            self.fail("camera disconnected")
            return
        native = Image.fromarray(self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB))
        preview = ImageOps.contain(native, (480, 360))
        if self.mirror:
            preview = ImageOps.mirror(preview)
        with self.condition:
            if self.closed or self.failure:
                return
            frame_id = self.preview.id + 1 if self.preview else 1
            self.preview = PreviewFrame(frame_id, captured, preview)
            self.pending = (self.preview, native)
            self.condition.notify()

    def analyze(self):
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.closed or self.failure or self.pending is not None)
                    if self.closed or self.failure:
                        return
                    preview, native = self.pending
                    self.pending = None
                if perf_counter() - preview.captured > self.runtime.c["max_gap_seconds"]:
                    continue
                masks, slots, label, tip, state = self.runtime.infer(native, **self.inference_options)
                detail = dict(self.runtime.raw_evidence)
                started = perf_counter()
                shown = preview.image.copy()
                for _, _, mask in masks:
                    if self.mirror:
                        mask = ImageOps.mirror(mask)
                    shown = overlay(shown, mask.resize(shown.size, Image.Resampling.NEAREST))
                if tip is not None:
                    tip = (1 - tip[0], tip[1]) if self.mirror else tip
                    x, y = tip[0] * (shown.width - 1), tip[1] * (shown.height - 1)
                    ImageDraw.Draw(shown).ellipse((x-4, y-4, x+4, y+4), outline="yellow", width=2)
                ready = perf_counter()
                confidence = max((m[1] for m in masks), default=max((s["confidence"] for s in slots), default=0))
                result = AnalysisFrame(preview.id, preview.captured, shown, ready, (ready-started)*1000,
                                       label, state, tip, detail, confidence)
                with self.condition:
                    if not self.closed and not self.failure:
                        self.result = result
        except Exception as error:
            self.fail(f"inference: {error!r}")

    def fail(self, message):
        with self.condition:
            self.failure = message
            self.condition.notify_all()

    def snapshot(self):
        with self.condition:
            return self.preview, self.result, self.failure

    def close(self):
        with self.condition:
            self.closed = True
            self.pending = None
            self.condition.notify_all()
