"""Common-distance demonstration criteria and composed video writer."""
from collections import Counter
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageOps

NEAR_PLAN = [
    ("one_near","one","move",3), ("click_near","one_to_fist","click",4),
    ("peace_near","peace","scroll_up",3), ("palm_near","palm","scroll_down",3),
    ("joined_two","none",None,4), ("empty","none",None,4),
]


def judge(plan, frames, elapsed, real=False):
    name, _, wanted, seconds = plan
    actions = [a for f in frames for a in f["actions"] if a["sent"]==real]
    tally = Counter(a["kind"] for a in actions)
    allow = {"move","click"} if wanted=="click" else {wanted} if wanted else set()
    passed = bool(frames) and elapsed>=seconds and not (set(tally)-allow)
    states = Counter(f["state"] for f in frames)
    if wanted=="move":
        points=[a["value"][0] for a in actions if a["kind"]=="move"]
        passed &= len(points)>1 and max(points)-min(points)>=.08
    elif wanted=="click":
        passed &= tally["click"]==1
    elif wanted in ("scroll_up","scroll_down"):
        passed &= tally[wanted]>=2
    elif name=="empty":
        passed &= states["guard_no_hand"]>=max(3,.8*len(frames))
    elif name=="joined_two":
        passed &= sum(f["hand_count"]==1 for f in frames)>=max(3,.6*len(frames))
    return {"segment":name,"expected":wanted,"elapsed":elapsed,"frames":len(frames),
            "actions":dict(tally),"states":dict(states),"passed":bool(passed)}


class DemoVideo:
    fps=12
    size=(1200,600)

    def __init__(self, cv2, path):
        self.writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),self.fps,self.size)
        if not self.writer.isOpened():
            raise OSError("Cannot open MP4 encoder")
        self.started=perf_counter()
        self.frames=0
        self.previous=None

    def add(self, camera, sandbox, title):
        target=1+int((perf_counter()-self.started)*self.fps)
        if target<=self.frames:
            return
        canvas=Image.new("RGB",self.size,"#182128")
        draw=ImageDraw.Draw(canvas)
        draw.text((16,10),"Camera / pixel contour     |     Windows mouse sandbox",fill="white")
        draw.text((16,32),title,fill="white")
        canvas.paste(ImageOps.contain(camera,(680,535)),(12,60))
        canvas.paste(ImageOps.contain(sandbox,(480,535)),(707,60))
        data=np.ascontiguousarray(np.asarray(canvas)[:,:,::-1])
        while self.frames+1<target:
            self.writer.write(self.previous if self.previous is not None else data)
            self.frames+=1
        self.writer.write(data)
        self.previous=data
        self.frames+=1

    def close(self):
        self.writer.release()
