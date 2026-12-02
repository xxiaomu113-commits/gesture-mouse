"""Lossless synchronized evidence for the bounded, read-only click check."""
import io
import json
from zipfile import ZipFile


CLICK_PLAN = [
    ("click_first", "one_to_fist", "click", 3),
    ("click_hold", "one_to_fist", "click", 5),
    ("click_exit", "none", None, 3),
]
SEGMENT_LIMIT = 15


class ClickDiagnostics:
    def __init__(self, path, source, *, allow_sent=False):
        self.archive = ZipFile(path, "x")
        self.frames = []
        self.source = source
        self.allow_sent = allow_sent

    def frame(self, *, frame_id, time, segment, rgb, masks, state, controller, actions, diagnostic):
        if not self.allow_sent and any(a["sent"] for a in actions):
            raise ValueError("Click diagnostics accept read-only events")
        names = []
        base = f"frames/{frame_id:07}"
        for name, image in [("rgb", rgb), *((f"mask_{i}", mask) for i,mask in enumerate(masks))]:
            if image.size != rgb.size:
                raise ValueError("Capture and mask dimensions differ")
            buffer = io.BytesIO()
            image.save(buffer, format="PNG", compress_level=1)
            member = f"{base}_{name}.png"
            self.archive.writestr(member, buffer.getvalue())
            names.append(member)
        self.frames.append({"id":frame_id,"t":time,"segment":segment,"rgb":names[0],"masks":names[1:],
                            "size":rgb.size,"state":state,"controller":controller,"actions":actions,
                            "diagnostic":diagnostic})

    def close(self, reason):
        if self.archive.fp is None:
            return
        try:
            self.archive.writestr("index.json",json.dumps({"source":self.source,"reason":reason,
                                  "coordinates":"native RGB and native mask pixels","frames":self.frames}))
        finally:
            self.archive.close()
