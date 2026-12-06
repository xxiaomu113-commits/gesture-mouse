"""Windows hand contour preview, guided checks and opt-in desktop input."""
import argparse
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import tkinter as tk
from tkinter import ttk, simpledialog
from datetime import datetime
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import perf_counter
from uuid import uuid4
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps, ImageTk
import torch

from gesture_actions import Controller, index_tip, screen_point
from click_diagnostics import CLICK_PLAN, SEGMENT_LIMIT, ClickDiagnostics
from desktop_gestures import DesktopController, index_geometry, infer_click, one_foreground, one_mask_spills
from desktop_mouse import DesktopStopKeys, WindowsDesktop
from desktop_pipeline import DesktopPipeline
from near_demo import NEAR_PLAN, DemoVideo, judge
from gesture_model import GestureInstances, LABELS, letterbox
from predict_gesture import predict
from stage02_data import ROOT, digest, load, overlay, save

STAGE = ROOT / "artifacts" / "stage05"
CONFIG = STAGE / "config.json"
DESKTOP_CONFIG = ROOT / "artifacts" / "model_final" / "recommended_config.json"
PRIVATE = STAGE / "private"
DESKTOP_ENABLE_WAIT = 3.0
PLAN = [
    ("one_near", "one", "move", 2), ("click_near", "one_to_fist", "click", 3),
    ("peace_near", "peace", "scroll_up", 2), ("palm_near", "palm", "scroll_down", 2),
    ("stop", "none", None, 3), ("empty", "none", None, 5),
    ("half_open", "none", None, 5), ("joined_two", "none", None, 5),
    ("one_far", "one", "move", 2), ("click_far", "one_to_fist", "click", 3),
    ("peace_far", "peace", "scroll_up", 2), ("palm_far", "palm", "scroll_down", 2),
    ("release", "none", None, 3),
]
SHORT_PLAN = [
    ("one_near","one","move",3), ("click_near","one_to_fist","click",4),
    ("peace_near","peace","scroll_up",3), ("palm_near","palm","scroll_down",3),
    ("empty","none",None,3), ("joined_two","none",None,3),
    ("half_open","none",None,3), ("release","none",None,3),
]
GUIDE = {"one": "Hold ONE and move left/right and toward the edges",
         "one_to_fist": "Hold ONE, then switch directly to FIST once and hold",
         "peace": "Hold PEACE (spread two fingers)",
         "palm": "Hold PALM (five fingers open)",
         "none": "No valid gesture"}
NEGATIVE_GUIDE = {"stop": "Release the previous gesture immediately",
                  "empty": "Move both hands out of view",
                  "half_open": "Show one half-open hand",
                  "joined_two": "Show index and middle fingers held together",
                  "release": "Release the previous gesture immediately"}


def source_hashes():
    return {name: digest(Path(__file__).with_name(name)) for name in
            ("live_gesture.py", "gesture_actions.py", "predict_gesture.py", "gesture_model.py",
             "camera_hand_guard.py", "camera_domain.py", "adapt_camera_masks.py", "click_diagnostics.py",
             "near_demo.py", "final_pose.py")}


def for_display(frame, candidates, tip, mirror):
    if not mirror:
        return frame, candidates, tip
    shown = [(kind, score, ImageOps.mirror(mask)) for kind, score, mask in candidates]
    return ImageOps.mirror(frame), shown, (1-tip[0], tip[1]) if tip else None


class Runtime:
    def __init__(self, config, *, desktop=False):
        final = load(ROOT / "artifacts/stage04/final_candidate.json")
        path = ROOT / config["weight"]
        assert digest(path) == config["weight_sha256"] == final["sha256"]
        assert config["confidence"] == final["thresholds"]["score"] and config["mask_threshold"] == final["thresholds"]["mask"]
        torch.set_num_threads(2)
        self.device = torch.device("cuda")
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        assert checkpoint["epoch"] == final["thresholds"]["epoch"] and checkpoint["labels"] == LABELS
        self.model = GestureInstances(checkpoint["num_classes"]).to(self.device)
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()
        self.size, self.c = checkpoint["size"], config
        self.guard = None
        if config.get("hand_guard"):
            from camera_hand_guard import HandGuard
            asset = ROOT / config["hand_guard"]["asset"]
            if digest(asset) != config["hand_guard"]["sha256"]:
                raise ValueError("Hand guard model hash mismatch")
            self.guard = HandGuard(asset)
        self.raw_evidence = {}
        self.domain = None
        self.desktop = desktop
        if config.get("camera_domain"):
            from camera_domain import CameraDomain
            if not self.guard:
                raise ValueError("Camera-domain segmentation requires the hand guard.")
            self.domain = CameraDomain(config["camera_domain"],self.guard)
        if desktop and not self.domain:
            raise ValueError("Desktop gestures require the camera-domain segmentation model.")

    @torch.inference_mode()
    def network(self, frame, raw_masks=False):
        raw = []
        def forward(tensor):
            masks, logits = self.model(tensor)
            raw.extend((logits,masks))
            return masks, logits
        candidates = predict(forward, frame, self.size, self.device, self.c["confidence"], self.c["mask_threshold"])
        probabilities = raw[0].softmax(-1)[0].tolist()
        names = [LABELS[k] for k in range(5)] + ["hand_reject"]
        slots = []
        for values in probabilities:
            kind = int(np.argmax(values))
            slots.append({"class": names[kind], "confidence": values[kind],
                          "scores": dict(zip(names,values))})
        masks = []
        if raw_masks:
            _, box = letterbox(frame, self.size)
            for probability in raw[1][0].sigmoid().cpu().numpy():
                scaled = Image.fromarray(np.rint(probability*255).astype(np.uint8))
                masks.append(scaled.crop(box).resize(frame.size, Image.Resampling.BILINEAR))
        return candidates, slots, masks

    def infer(self, frame, *, trace_three=False):
        if self.domain:
            hands = self.guard.tracked_hands(frame) if self.desktop else None
            three = {} if self.desktop and trace_three else None
            self.three_raw_masks = [] if three is not None else None
            click = infer_click(frame, self.domain, hands, three, self.three_raw_masks) if self.desktop else None
            if click is not None:
                candidates, label, tip, state, self.raw_evidence = click
                if three is not None:
                    self.raw_evidence["spread_three"] = three
                return candidates, [], label, tip, state
            raw = None
            if hands and len(hands) == 1:
                points = hands[0][0]
                if self.guard.gesture(points, self.domain.settings["fist_ratio"]) == "one":
                    raw = self.domain.segment(frame, points)
            candidates, label, tip, state, self.raw_evidence = self.domain.infer(
                frame, self.c, hands=hands, raw=raw, desktop=self.desktop)
            if three is not None:
                self.raw_evidence["spread_three"] = three
            if hands and len(hands) == 1:
                self.raw_evidence["index_geometry"] = index_geometry(points)
            if raw is not None and self.raw_evidence["pose"] == "one" and (
                    state in ("tip_disagreement", "unstable_tip", "guard_no_agreeing_mask")
                    or (state == "gesture" and one_mask_spills(candidates[0][2], points))):
                recovered = one_foreground(frame, self.domain, points, raw)
                if recovered is None:
                    alternate = self.domain.segment_upright_index(frame, points)
                    if alternate is not None:
                        recovered = one_foreground(frame, self.domain, points, alternate)
                        self.raw_evidence["upright_index_retry"] = "accepted" if recovered else "mask_rejected"
                        if recovered:
                            raw = alternate
                if recovered is not None:
                    mask, tip = recovered
                    label, state = "one", "gesture"
                    score = np.count_nonzero(mask) / max(1, np.count_nonzero(raw))
                    self.raw_evidence.update(foreground_recovery=True, score_kind="mask_component_fraction")
                    return [(None, score, mask)], [], label, tip, state
                if state == "gesture":
                    return [], [], None, None, "guard_no_agreeing_mask"
            classifier=self.c["camera_domain"].get("classifier")
            self.raw_evidence["score_kind"] = ("class_softmax" if classifier.get("use_for_decision",True)
                else "auxiliary_softmax_for_rule_class") if classifier else "mask_component_fraction"
            return candidates, [], label, tip, state
        candidates, slots, _ = self.network(frame)
        self.raw_evidence = {"full_slots": slots, "landmark_hands": None, "pose": None}
        label, tip, state = None, None, "no_target"
        if self.guard:
            hands = self.guard.hands(frame)
            self.raw_evidence["landmark_hands"] = len(hands)
            if not hands:
                return [], slots, None, None, "guard_no_hand"
            if len(hands) != 1 or len(candidates) > 1:
                return [], slots, None, None, "conflict"
            points = hands[0]
            pose = self.guard.gesture(points)
            self.raw_evidence["pose"] = pose
            if pose is None:
                return [], slots, None, None, "guard_ambiguous_pose"
            checked = self.checked_mask(candidates, points, pose)
            if not checked:
                box = self.guard.region(points,frame.size,self.c["hand_guard"]["roi_scale"])
                x0,y0,x1,y1 = box
                if x1 <= x0 or y1 <= y0:
                    return [], slots, None, None, "guard_invalid_roi"
                crops, crop_slots, _ = self.network(frame.crop(box))
                self.raw_evidence["roi_slots"] = crop_slots
                self.raw_evidence["roi_box"] = box
                if len(crops)>1:
                    return [], slots, None, None, "conflict"
                restored = []
                for kind, score, mask in crops:
                    full = Image.new("L",frame.size)
                    full.paste(mask,(x0,y0))
                    restored.append((kind,score,full))
                checked = self.checked_mask(restored, points, pose)
            candidates = checked
            if not candidates:
                return [], slots, None, None, "guard_no_agreeing_mask"
        if len(candidates) > 1:
            state = "conflict"
        elif len(candidates) == 1:
            kind, _, mask = candidates[0]
            label = LABELS[kind]
            state = "gesture"
            if label == "one":
                tip = index_tip(mask, self.c["tip_min_aspect"], self.c["tip_axis_min_up"])
                if tip is None:
                    state = "unstable_tip"
        elif any(s["class"] == "hand_reject" for s in slots):
            state = "model_reject"
        elif any(s["class"] in ("one", "fist", "peace", "palm") for s in slots):
            state = "low_confidence_or_empty_mask"
        return candidates, slots, label, tip, state

    def checked_mask(self,candidates,points,pose):
        checked = []
        for kind,score,mask in candidates:
            if LABELS[kind] == pose:
                refined = self.guard.refine(mask,points,pose)
                if refined is not None:
                    checked.append((kind,score,refined))
        return checked


class MouseSandbox:
    def __init__(self, parent):
        self.user32 = ctypes.windll.user32
        self.user32.GetAncestor.restype = wintypes.HWND
        self.user32.GetAncestor.argtypes = (wintypes.HWND, wintypes.UINT)
        self.user32.GetForegroundWindow.restype = wintypes.HWND
        self.window = tk.Toplevel(parent)
        self.window.title("Gesture mouse sandbox")
        self.window.geometry("450x420+820+80")
        self.clicks = 0
        self.counter = ttk.Label(self.window, text="Clicks in this window: 0")
        self.counter.pack()
        text = tk.Text(self.window)
        text.pack(expand=True, fill="both")
        text.insert("1.0", "\n".join(f"{n:03}  Gesture scroll test line" for n in range(1,101)))
        text.config(state="disabled")
        text.bind("<Button-1>", self.clicked)
        text.yview_moveto(.5)
        self.window.update_idletasks()

    def clicked(self, event):
        self.clicks += 1
        self.counter.configure(text=f"Clicks in this window: {self.clicks}")

    def send(self, action, margin):
        u = self.user32
        if not self.focused():
            return False
        x, y = self.window.winfo_rootx(), self.window.winfo_rooty()
        w, h = self.window.winfo_width(), self.window.winfo_height()
        if action.kind == "move":
            return bool(u.SetCursorPos(*screen_point(action.value, (x,y,w,h), margin)))
        point = wintypes.POINT()
        if not u.GetCursorPos(ctypes.byref(point)) or not (x <= point.x < x+w and y <= point.y < y+h):
            return False
        if action.kind == "click":
            u.mouse_event(0x0002, 0, 0, 0, 0)
            u.mouse_event(0x0004, 0, 0, 0, 0)
        else:
            u.mouse_event(0x0800, 0, 0, 120 if action.kind == "scroll_up" else -120, 0)
        return True

    def focused(self):
        if not self.window.winfo_exists():
            return False
        handle = self.user32.GetAncestor(self.window.winfo_id(), 2)
        return bool(handle and self.user32.GetForegroundWindow() == handle)


class CameraReader:
    """Acquire frames off the UI thread and keep only the newest frame."""
    def __init__(self, factory, on_frame=None):
        self.factory = factory
        self.on_frame = on_frame
        self.queue = Queue(maxsize=1)
        self.stopped = Event()
        self.worker = Thread(target=self.read, daemon=True)
        self.worker.start()

    def read(self):
        capture = None
        try:
            capture = self.factory()
            if not capture.isOpened():
                self.publish((perf_counter(), perf_counter(), None))
                return
            while not self.stopped.is_set():
                started = perf_counter()
                ok, frame = capture.read()
                self.publish((started, perf_counter(), frame if ok else None))
                if not ok or frame is None:
                    break
        except Exception:
            self.publish((perf_counter(), perf_counter(), None))
        finally:
            if capture is not None:
                capture.release()

    def publish(self, item):
        if self.on_frame is not None:
            self.on_frame(item)
            return
        try:
            self.queue.put_nowait(item)
        except Full:
            try:
                self.queue.get_nowait()
            except Empty:
                pass
            self.queue.put_nowait(item)

    def next(self):
        try:
            return self.queue.get_nowait()
        except Empty:
            return None

    def close(self):
        self.stopped.set()


class CameraWindow:
    def __init__(self, window, args, cv2, runtime, approval, desktop=None):
        self.window, self.args, self.cv2 = window, args, cv2
        self.runtime, self.approval = runtime, approval
        self.desktop = desktop
        if desktop:
            desktop.configure_pointer(runtime.c)
        self.controller = DesktopController(runtime.c) if desktop else Controller(runtime.c)
        self.camera = self.session = self.sandbox = None
        self.pipeline = None
        self.analysis_id = 0
        self.armed_since = float("inf")
        self.desktop_enable_until = None
        self.armed = False
        self.index = -1
        self.paused = False
        self.plan = [] if desktop else NEAR_PLAN if args.near_demo else CLICK_PLAN if args.click_check else SHORT_PLAN if args.short else PLAN
        self.click_archive = None
        self.demo_phase = "preview"
        self.demo_results = {"preview":[],"real":[]}
        self.demo_frames = []
        self.video = None
        self.tick_timer = None
        self.key_timer = None
        self.key_state = {}
        inactive = "Mouse disabled" if desktop else "Preview and action logs only"
        self.status = tk.StringVar(value=f"Camera unopened | {inactive}")
        self.instructions = tk.StringVar(value="Click Start camera to consent and begin.")
        window.title("Hand gestures — Windows desktop" if desktop else "Hand contour and gesture preview")
        window.geometry("+50+50")
        ttk.Label(window, textvariable=self.status).pack()
        ttk.Label(window, textvariable=self.instructions).pack()
        buttons = ttk.Frame(window)
        if desktop:
            buttons.pack()
        if desktop:
            panels = ttk.Frame(window)
            panels.pack()
            ttk.Label(panels, text="Live camera").grid(row=0, column=0)
            ttk.Label(panels, text="Analyzed frame and hand outline").grid(row=0, column=1)
            self.canvas = ttk.Label(panels)
            self.canvas.grid(row=1, column=0)
            self.outline = ttk.Label(panels)
            self.outline.grid(row=1, column=1)
        else:
            self.canvas = ttk.Label(window)
            self.canvas.pack()
        if not desktop:
            buttons.pack()
        choices = [("Start camera", self.start)]
        if desktop:
            choices.extend([("Enable desktop mouse", self.enable), ("Disable mouse (F8)", self.pause)])
        else:
            choices.extend([("Next segment (F9)", self.advance), ("Pause / resume (F8)", self.pause),
                            ("Enable real mouse", self.enable)])
        choices.append(("Exit (F12)", self.close))
        for caption, fn in choices:
            button = ttk.Button(buttons, text=caption, command=fn)
            if args.click_check and fn == self.enable:
                button.state(["disabled"])
            button.pack(side="left")
        window.protocol("WM_DELETE_WINDOW", self.close)
        self.desktop_keys = DesktopStopKeys(desktop.stop_keys) if desktop else None
        if self.desktop_keys:
            self.key_timer = window.after(10, self.check_desktop_keys)

    def log(self, kind, **kwargs):
        if self.session:
            self.session.write(json.dumps({"type": kind, **kwargs}, ensure_ascii=False) + "\n")
            self.session.flush()

    def start(self):
        if self.camera is not None or self.session is not None:
            return
        if self.desktop:
            self.pipeline = DesktopPipeline(self.runtime, self.cv2,
                                            trace_three=getattr(self.args, "pointer_trace", False))
        self.camera = CameraReader(lambda: self.cv2.VideoCapture(self.runtime.c["camera"], self.cv2.CAP_DSHOW),
                                   on_frame=self.pipeline.push if self.pipeline else None)
        self.directory = PRIVATE / "sessions" / (datetime.now().strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:8])
        self.directory.mkdir(parents=True)
        self.session = (self.directory / "events.jsonl").open("x", encoding="utf-8")
        if self.args.click_check or self.args.near_demo:
            name = "demo_frames.zip" if self.args.near_demo else "click_frames.zip"
            self.click_archive = ClickDiagnostics(self.directory/name,"camera",allow_sent=self.args.near_demo)
        self.t0 = perf_counter()
        self.last_frame = self.t0
        self.frame_id = 0
        self.snapshots = {}
        hashes = source_hashes()
        if self.desktop:
            for name in ("desktop_mouse.py", "desktop_gestures.py", "desktop_pipeline.py"):
                hashes[name] = digest(Path(__file__).with_name(name))
        self.log("session", mode="desktop" if self.desktop else self.args.mode,
                 source="camera", config_hash=digest(self.args.config),
                 plan=self.plan, click_check=self.args.click_check, near_demo=self.args.near_demo,
                 weight_sha256=self.runtime.c["weight_sha256"], camera_domain=self.runtime.c.get("camera_domain"),
                 consent="Start camera button",
                 code_hashes=hashes,
                 begun_at=datetime.now().astimezone().isoformat())
        if self.desktop:
            self.instructions.set("Preview only. Click Enable desktop mouse to control Windows. F8 disables; F12 exits.")
        elif self.args.resume_near:
            rows=resume_near(self.args.resume_near)
            self.demo_results["preview"].extend(rows)
            self.log("near_resume",source_session=self.args.resume_near,passed_segments=rows)
            self.instructions.set("Earlier check saved. Press F9 to resume at " + self.plan[len(rows)][0] + ".")
        else:
            self.instructions.set("Click Next segment when ready. F8 pauses actions; F12 exits.")
        self.tick()

    def advance(self):
        if self.desktop or self.camera is None:
            return
        if self.args.near_demo and self.demo_phase=="ready":
            return
        if self.args.near_demo and self.demo_phase=="preview" and self.index<0:
            self.index=len(self.demo_results["preview"])-1
            first=True
        else:
            first=False
        if self.index >= 0 and not first:
            if self.args.near_demo:
                elapsed=perf_counter()-self.segment_started
                plan=self.plan[self.index]
                if elapsed<plan[3]:
                    self.instructions.set(f"Keep this gesture: wait at least {plan[3]} seconds before F9.")
                    return
                result=judge(plan,self.demo_frames,elapsed,self.demo_phase=="real")
                self.demo_results[self.demo_phase].append(result)
                self.log("demo_segment_result",phase=self.demo_phase,**result)
                self.demo_frames=[]
            self.log("segment_end", segment=self.plan[self.index][0], t=perf_counter()-self.t0)
        self.controller.reset()
        if self.index + 1 == len(self.plan):
            if self.args.near_demo and self.demo_phase=="preview":
                passed=all(r["passed"] for r in self.demo_results["preview"])
                if passed:
                    self.index=-1
                    self.demo_phase="ready"
                    self.instructions.set("Preview passed. Click Enable real mouse to name the recording and start sandbox mode.")
                else:
                    self.close(end_segment=False,reason="near_preview_failed")
                return
            self.close(end_segment=False, reason="completed_plan")
            return
        self.index += 1
        name, label, expected, duration = self.plan[self.index]
        self.segment_started = perf_counter()
        self.log("segment_start", segment=name, label=label, expected_action=expected, t=self.segment_started-self.t0)
        detail = NEGATIVE_GUIDE.get(name, GUIDE[label])
        if self.args.click_check:
            detail = {"click_first":"Hold ONE for 1s, then make FIST and hold 1s",
                      "click_hold":"Open to ONE for 1s, then make FIST and keep holding 3s",
                      "click_exit":"Move both hands out of the frame and keep them out"}[name]
        if name.endswith("_far"):
            detail = "At a different distance/light: " + detail
        self.instructions.set(f"{name} | {detail} | wait at least {duration}s, then Next segment")

    def enable(self):
        if self.desktop:
            if self.armed:
                return
            if self.camera is None:
                self.instructions.set("Click Start camera, then Enable desktop mouse.")
                return
            now = perf_counter()
            if self.desktop.left_held or self.desktop_keys.blocked():
                reason = "release_pending" if self.desktop.left_held else "stop_key_active"
                self.log("enable_blocked", t=now-self.t0, reason=reason)
                self.instructions.set("Mouse input is stopped. Release the stop key or wait for left-button release, then enable again.")
                return
            if self.frame_id and now - self.last_frame <= self.runtime.c["max_gap_seconds"]:
                self.arm_desktop(now)
            else:
                self.desktop_enable_until = now + DESKTOP_ENABLE_WAIT
                self.log("enable_waiting_for_camera", t=now-self.t0)
                self.instructions.set("Enable requested. Waiting for a fresh camera frame. F8 cancels.")
            return
        if self.args.near_demo:
            if self.demo_phase!="ready" or len(self.demo_results["preview"])!=len(self.plan) or not all(
                    row["passed"] for row in self.demo_results["preview"]):
                self.instructions.set("Complete and pass all read-only segments first.")
                return
            name=simpledialog.askstring("Demo filename","Enter 学号+姓名+选题题目 (without .mp4)",parent=self.window)
            if not name:
                return
            if any(ch in name for ch in '<>:"/\\|?*') or name.endswith((".", " ")) or len(name)>100 or len(name.split("+"))!=3:
                self.instructions.set("Use three nonempty fields with the + symbol and a Windows-safe filename.")
                return
            if not all(part.strip() for part in name.split("+")):
                self.instructions.set("Student ID, name and title are all required.")
                return
            folder=PRIVATE/"demo"/self.directory.name
            folder.mkdir(parents=True,exist_ok=True)
            self.video_path=folder/f"{name}.mp4"
            # OpenCV on Windows may not accept a non-ASCII path. Use an ASCII staging
            # filename in its working directory and move it after releasing the encoder.
            from os.path import relpath
            self.video_staging=PRIVATE/"demo"/f"gesture_{self.directory.name}.mp4"
            self.video=DemoVideo(self.cv2,relpath(self.video_staging))
            self.sandbox=MouseSandbox(self.window)
            self.sandbox.window.lift()
            self.sandbox.window.focus_force()
            self.controller.reset()
            self.demo_phase="real"
            self.armed,self.paused=True,False
            self.log("armed",t=perf_counter()-self.t0,scope="near_demo_sandbox")
            self.instructions.set("Recording. Keep sandbox in front. Press F9 to start the first real segment.")
            return
        if not self.approval or self.camera is None or self.args.mode != "real":
            self.instructions.set("Real input gated: independent camera verification required.")
            return
        if not self.sandbox or not self.sandbox.window.winfo_exists():
            self.sandbox = MouseSandbox(self.window)
        self.sandbox.window.lift()
        self.sandbox.window.focus_force()
        self.controller.reset()
        self.armed, self.paused = True, False
        self.log("armed", t=perf_counter()-self.t0)

    def arm_desktop(self, now):
        self.desktop_enable_until = None
        self.controller.reset()
        self.desktop.pointer.pause(clear_edges=True)
        self.armed_since = now
        self.armed, self.paused = True, False
        self.log("armed", t=now-self.t0, scope="windows_desktop")
        self.instructions.set("Desktop mouse enabled. Move with one index finger. F8 disables; F12 exits.")

    def pause(self):
        self.desktop_enable_until = None
        self.paused = True if self.desktop else not self.paused
        self.armed = False
        self.controller.reset()
        if self.desktop:
            self.release_desktop_left("pause")
            self.desktop.pointer.pause(clear_edges=True)
            self.instructions.set("Desktop mouse disabled. Click Enable desktop mouse to resume; F12 exits.")
        if self.session:
            self.log("pause", paused=self.paused, t=perf_counter()-self.t0)

    def release_desktop_left(self, reason):
        if not self.desktop.left_held:
            return True
        sent = self.desktop.release_left()
        self.log("left_release", reason=reason, sent=sent, t=perf_counter()-self.t0)
        return sent

    def apply_desktop_keys(self):
        if self.desktop_keys.exit_requested.is_set():
            self.close(reason="f12")
            return False
        if self.desktop_keys.pause_requested.is_set():
            self.pause()
            self.desktop_keys.pause_requested.clear()
        return True

    def check_desktop_keys(self):
        self.key_timer = None
        if self.apply_desktop_keys():
            self.key_timer = self.window.after(10, self.check_desktop_keys)

    def tick(self):
        if self.desktop:
            try:
                return self.desktop_tick()
            except Exception:
                self.close(reason="desktop_error")
                raise
        self.tick_timer = None
        if self.camera is None:
            return
        u = ctypes.windll.user32
        for key, fn in ((0x77, self.pause), (0x78, self.advance), (0x7B, self.close)):
            pressed = bool(u.GetAsyncKeyState(key) & 0x8000)
            if pressed and not self.key_state.get(key):
                fn()
                if self.camera is None:
                    return
            self.key_state[key] = pressed
        try:
            if self.click_archive and self.index >= 0 and not self.args.near_demo and perf_counter()-self.segment_started >= SEGMENT_LIMIT:
                self.close(reason="segment_timeout")
                return
            packet = self.camera.next()
            if packet is None:
                if perf_counter()-self.last_frame > self.runtime.c["max_gap_seconds"]:
                    self.controller.reset()
                    self.armed = False
                    self.status.set("Waiting for a fresh camera frame | Disarmed")
                self.tick_timer = self.window.after(5, self.tick)
                return
            begin, captured, bgr = packet
            if bgr is None:
                self.log("camera_disconnect", t=perf_counter()-self.t0)
                self.close()
                return
            self.last_frame = captured
            native = Image.fromarray(self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB))
            native_candidates, slots, label, tip, state = self.runtime.infer(native)
            image, candidates, tip = for_display(native, native_candidates, tip, self.runtime.c["mirror"])
            now = perf_counter()
            fresh = now - begin <= self.runtime.c["max_gap_seconds"]
            urgent = bool(u.GetAsyncKeyState(0x77) & 0x8000 or u.GetAsyncKeyState(0x7B) & 0x8000)
            target = self.sandbox
            safe_input = self.armed and target and target.focused() and not urgent
            if self.armed and not safe_input:
                self.armed = False
                self.controller.reset()
            if not fresh or urgent or self.paused or self.index < 0:
                self.controller.reset()
                actions = []
            else:
                actions = self.controller.step(captured-self.t0, label, tip,
                    track=self.runtime.raw_evidence.get("track"), state=state)
            emitted = []
            for action in actions:
                sent = bool(safe_input and target.send(action, self.runtime.c["edge_margin"]))
                emitted.append({"kind": action.kind, "value": action.value, "sent": sent})
                if self.armed and not sent:
                    self.armed = False
                    safe_input = False
                    self.controller.reset()
            visual = image
            for _, _, mask in candidates:
                visual = overlay(visual, mask)
            if tip:
                from PIL import ImageDraw
                x, y = tip[0]*(image.width-1), tip[1]*(image.height-1)
                ImageDraw.Draw(visual).ellipse((x-4,y-4,x+4,y+4), outline="yellow", width=2)
            if self.args.snapshots and self.index >= 0:
                required = self.plan[self.index][1]
                relevant = required in ("one", "peace") or (required == "none" and actions)
                k = (self.plan[self.index][0], label or state, "action" if actions else "no_action")
                dwell = captured-self.segment_started
                if 0.65 <= dwell < 1.3 or 1.65 <= dwell < 2.35 or (required=="one_to_fist" and 2.4 <= dwell < 3.5):
                    marker = "early" if dwell < 1.3 else "mid" if dwell < 2.4 else "late"
                    key = (self.plan[self.index][0],marker)
                    if key not in self.snapshots:
                        name = "_".join(key)
                        native.save(self.directory / f"{name}_native.png")
                        visual.save(self.directory / f"{name}_overlay.png")
                        _, values, masks = self.runtime.network(native, raw_masks=True)
                        for slot, probability in enumerate(masks):
                            probability.save(self.directory / f"{name}_slot_{slot}_prob.png")
                        for slot, (_, _, mask) in enumerate(candidates):
                            mask.save(self.directory / f"{name}_accepted_{slot}.png")
                        save(self.directory / f"{name}_diagnostic.json", {"t":captured-self.t0,"slots":values,
                             "guard":self.runtime.raw_evidence,"state":state,"label":label,"tip":tip})
                        self.snapshots[key] = True
            else:
                relevant = False
            if relevant:
                if k not in self.snapshots:
                    name = "_".join(k)
                    image.save(self.directory / f"{name}_rgb.png")
                    visual.save(self.directory / f"{name}_overlay.png")
                    for slot, (_, _, mask) in enumerate(candidates):
                        mask.save(self.directory / f"{name}_mask_{slot}.png")
                    self.snapshots[k] = True
            display = ImageOps.contain(visual, (740, 520))
            self.photo = ImageTk.PhotoImage(display)
            self.canvas.config(image=self.photo)
            latency = (perf_counter()-begin)*1000
            self.frame_id += 1
            segment = self.plan[self.index][0] if self.index >= 0 else None
            if self.click_archive and segment:
                self.click_archive.frame(frame_id=self.frame_id,time=captured-self.t0,segment=segment,
                    rgb=native,masks=[mask for _,_,mask in native_candidates],
                    state=state if fresh else "stale_frame",controller=self.controller.evidence(),
                    actions=emitted,diagnostic={"label":label,"tip":tip,"demo_phase":self.demo_phase,**self.runtime.raw_evidence})
            action_text = ",".join(a["kind"] for a in emitted) or "none"
            confidence = max((c[1] for c in candidates), default=max((s["confidence"] for s in slots),default=0))
            mode = "PAUSED" if self.paused else "REAL INPUT" if self.armed else "PREVIEW/LOG"
            score_name = self.runtime.raw_evidence.get("score_kind","confidence")
            self.status.set(f"{mode} | {label or state} | {score_name} {confidence:.2f} | {action_text} | {latency:.1f} ms")
            if self.args.near_demo and segment:
                self.demo_frames.append({"state":state if fresh else "stale_frame","actions":emitted,
                     "hand_count":self.runtime.raw_evidence.get("landmark_hands",0)})
            if self.video and self.sandbox.focused():
                from PIL import ImageGrab, ImageDraw
                target=self.sandbox.window
                x,y=target.winfo_rootx(),target.winfo_rooty()
                shot=ImageGrab.grab(bbox=(x,y,x+target.winfo_width(),y+target.winfo_height()),all_screens=True)
                p=wintypes.POINT()
                if u.GetCursorPos(ctypes.byref(p)):
                    a,b=p.x-x,p.y-y
                    if 0<=a<shot.width and 0<=b<shot.height:
                        ImageDraw.Draw(shot).polygon([(a,b),(a+4,b+15),(a+7,b+9),(a+14,b+8)],fill="white",outline="black")
                self.video.add(visual,shot,f"{segment or 'ready'} | {label or state} | {action_text}")
            self.log("frame", id=self.frame_id, t=captured-self.t0, segment=segment, shape=image.size,
                     label=label, state=state if fresh else "stale_frame", slots=slots, tip=tip, actions=emitted,
                     diagnostic=self.runtime.raw_evidence, demo_phase=self.demo_phase if self.args.near_demo else None,
                     capture_ms=(captured-begin)*1000, latency_ms=latency)
        except Exception as error:
            self.log("error", error=repr(error), t=perf_counter()-self.t0)
            self.close()
            raise
        self.tick_timer = self.window.after(1, self.tick)

    def desktop_tick(self):
        self.tick_timer = None
        if self.pipeline is None or not self.apply_desktop_keys():
            return
        preview, result, failure = self.pipeline.snapshot()
        if failure:
            self.log("camera_or_inference_failure", error=failure)
            self.close(reason=failure)
            return
        gap = self.runtime.c["max_gap_seconds"]
        if preview is not None:
            self.last_frame = preview.captured
        now = perf_counter()
        if self.desktop_enable_until is not None:
            if now > self.desktop_enable_until:
                self.desktop_enable_until = None
                self.log("enable_expired", t=now-self.t0)
                self.instructions.set("Mouse still disabled. Click Enable desktop mouse when the preview is live.")
            elif (preview is not None and now - preview.captured <= gap
                  and not self.desktop.left_held and not self.desktop_keys.blocked()):
                self.arm_desktop(now)
        if now - self.last_frame > gap:
            if self.armed:
                self.log("desktop_disarmed", t=now-self.t0, reason="camera_timeout")
                self.instructions.set("Camera paused. Mouse disabled. Enable again once the preview is live.")
            self.armed = False
            self.controller.reset()
            self.release_desktop_left("camera_timeout")
            self.desktop.pointer.pause(clear_edges=True)
            self.status.set("Waiting for a fresh camera frame | Disarmed")
        elif self.desktop.left_held and (not self.armed or result is None or now - result.captured > gap):
            self.controller.reset()
            if not self.release_desktop_left("disabled" if not self.armed else "analysis_timeout"):
                self.armed = False
        if result is not None and result.id > self.analysis_id:
            self.analysis_id = result.id
            self.process_desktop_result(result, gap)
        if preview is not None and preview.id > self.frame_id:
            self.frame_id = preview.id
            self.photo = ImageTk.PhotoImage(preview.image)
            self.canvas.configure(image=self.photo)
        self.tick_timer = self.window.after(5, self.tick)

    def process_desktop_result(self, result, gap):
        now = perf_counter()
        fresh = now - result.captured <= gap
        actions = []
        reason = "disabled" if not self.armed else "waiting_for_new_frame"
        if not fresh or self.desktop_keys.blocked() or self.paused:
            self.controller.reset()
            reason = "stale_analysis" if not fresh else "paused"
            if not self.release_desktop_left(reason):
                self.armed = False
        elif not self.armed or result.captured >= self.armed_since:
            label = result.label if result.state == "gesture" else None
            actions = self.controller.step(result.captured - self.t0, label, result.tip,
                state=result.state, track=result.detail.get("track"), armed=self.armed,
                geometry=result.detail.get("index_geometry"))
            reason = self.controller.pointer_reason if self.armed else "disabled"
        emitted = []
        pointer_trace = {}
        if not any(action.kind in ("move", "drag_move") for action in actions):
            self.desktop.pointer.pause()
        for action in actions:
            # Releases bypass the arming, stop-key, and frame-age checks.
            if action.kind != "left_up" and (not self.armed or self.desktop_keys.blocked()):
                reason = "paused" if self.armed else "disabled"
                self.controller.reset()
                self.release_desktop_left(reason)
                break
            if action.kind != "left_up" and perf_counter() - result.captured > gap:
                reason = "stale_analysis"
                self.controller.reset()
                self.release_desktop_left(reason)
                break
            sent = self.desktop.send(action, self.runtime.c["edge_margin"], captured=result.captured)
            if action.kind in ("move", "drag_move"):
                pointer_trace = self.desktop.pointer.trace
                reason = pointer_trace["reason"]
                position = pointer_trace["actual"]
                if sent and action.kind == "move":
                    self.controller.delivered_move(action.value, position)
                # A held, already confirmed cursor needs no additional system call or action log.
                if reason == "steady":
                    continue
            else:
                position = self.desktop.cursor() if sent else None
                if not sent:
                    reason = f"windows_{action.kind}_failed"
            emitted.append({"kind": action.kind, "value": action.value, "sent": sent, "screen": position})
            if not sent:
                self.armed = False
                self.log("desktop_disarmed", t=perf_counter()-self.t0, reason=reason, action=action.kind)
                self.instructions.set("Windows did not accept the mouse action. Desktop mouse disabled. Click Enable to retry.")
                self.controller.reset()
                if action.kind == "drag_move":
                    self.release_desktop_left(reason)
                self.desktop.pointer.pause(clear_edges=True)
                break
        if emitted:
            self.log("actions", id=result.id, t=result.captured-self.t0, label=result.label,
                     track=result.detail.get("track"), geometry=result.detail.get("index_geometry"), actions=emitted)
        if getattr(self.args, "pointer_trace", False):
            captured_tip = ((1-result.tip[0], result.tip[1]) if result.tip is not None and self.runtime.c["mirror"]
                            else result.tip)
            self.log("pointer", id=result.id, t=result.captured-self.t0, label=result.label, state=result.state,
                     raw_tip=captured_tip, palm=result.detail.get("track"), screen=self.desktop.cursor(),
                     index_geometry=result.detail.get("index_geometry"), grip_confirmed=self.controller.grip_confirmed,
                     aim_locked=self.controller.frozen,
                     locked_screen=self.controller.screen if self.controller.frozen else None,
                     recognition={key: result.detail[key] for key in
                                  ("landmark_hands", "pose", "roi", "landmarks_outside_frame", "mask_check",
                                   "folded_index_fist", "wider_fist_mask", "foreground_recovery",
                                   "upright_index_retry", "spread_three") if key in result.detail},
                     pointer={**pointer_trace, "reason": reason}, actions=emitted)
        self.outline_photo = ImageTk.PhotoImage(result.image)
        self.outline.configure(image=self.outline_photo)
        mode = ("DESKTOP MOUSE ON" if self.armed else
                "ENABLE PENDING" if self.desktop_enable_until is not None else
                "PAUSED" if self.paused else "PREVIEW ONLY")
        message = reason.replace("_", " ")
        action_text = ",".join(a["kind"] for a in emitted) or (message if self.armed or self.paused else "disabled")
        if pointer_trace and reason not in ("tracking", "steady"):
            action_text += f" ({message})"
        if self.desktop.left_held:
            if not self.armed:
                action_text = "Left button release pending"
            elif any(a["kind"] == "drag_move" for a in emitted):
                action_text = "Dragging | Left button held"
            else:
                action_text = "Left button held | Move your hand to drag"
        state = (result.label or result.state) if fresh else "stale analysis"
        self.status.set(f"{mode} | frame {result.id} | {state} | {action_text} | {(now-result.captured)*1000:.1f} ms")

    def close(self, end_segment=True, reason="stopped_early"):
        self.armed = False
        self.desktop_enable_until = None
        if self.desktop:
            for _ in range(3):
                if self.release_desktop_left(reason):
                    break
        self.controller.reset()
        if self.key_timer is not None:
            self.window.after_cancel(self.key_timer)
            self.key_timer = None
        if self.desktop_keys:
            self.desktop_keys.close()
        if self.tick_timer is not None:
            self.window.after_cancel(self.tick_timer)
            self.tick_timer = None
        if self.camera is not None:
            self.camera.close()
            self.camera = None
        if self.pipeline is not None:
            self.pipeline.close()
            self.pipeline = None
        if self.session is not None:
            if self.video is not None:
                import shutil
                self.video.close()
                shutil.move(str(self.video_staging),self.video_path)
                self.video=None
            if self.args.near_demo:
                save(self.directory/"near_demo_report.json",{"reason":reason,"scope":"common distance only",
                    "phases":self.demo_results,"video":str(self.video_path) if hasattr(self,"video_path") else None,
                    "real_complete":reason=="completed_plan" and len(self.demo_results["real"])==len(self.plan)
                        and all(r["passed"] for r in self.demo_results["real"])})
            if self.click_archive is not None:
                self.click_archive.close(reason)
            now = perf_counter()-self.t0
            if end_segment and self.index >= 0:
                self.log("segment_end", segment=self.plan[self.index][0], t=now)
            self.log("close", t=now, reason=reason)
            self.session.close()
            self.session = None
        self.window.destroy()


def approved():
    path = PRIVATE / "camera_approval.json"
    if not path.is_file():
        return False
    review = load(path)
    return (review["passed"] and review["config_hash"] == digest(CONFIG) and review["code_hashes"] == source_hashes()
            and len(review["log_sha256"]) == 2 and
            all(digest(PRIVATE / "sessions" / name / "events.jsonl") == value
                for name, value in review["log_sha256"].items()))


def resume_near(session):
    import re
    if not re.fullmatch(r"\d{8}T\d{6}_[0-9a-f]{8}",session):
        raise ValueError("Invalid session ID")
    source=PRIVATE/"sessions"/session
    rows=[json.loads(line) for line in (source/"events.jsonl").read_text(encoding="utf-8").splitlines()]
    meta=rows[0]
    if not (meta.get("near_demo") and meta["config_hash"]==digest(CONFIG)
            and rows[-1].get("reason")=="segment_timeout"):
        raise ValueError("Only a timed-out read-only session using the same config can resume")
    for name in ("gesture_actions.py","gesture_model.py","camera_hand_guard.py","camera_domain.py"):
        if meta["code_hashes"][name]!=source_hashes()[name]:
            raise ValueError("Pose or action code changed since the previous session")
    if any(r["type"]=="armed" or (r["type"]=="frame" and any(a["sent"] for a in r["actions"])) for r in rows):
        raise ValueError("A real-input session cannot be carried forward")
    with ZipFile(source/"demo_frames.zip") as archive:
        records=json.loads(archive.read("index.json"))["frames"]
    original={r["id"]:r for r in rows if r["type"]=="frame" and r.get("segment")}
    if not records or len(records)!=len(original) or any(
            original[r["id"]]["t"]!=r["t"] or original[r["id"]]["actions"]!=r["actions"] for r in records):
        raise ValueError("Previous session evidence does not align")
    starts={r["segment"]:r["t"] for r in rows if r["type"]=="segment_start"}
    ends={r["segment"]:r["t"] for r in rows if r["type"]=="segment_end"}
    passed=[]
    for plan in NEAR_PLAN:
        name=plan[0]
        if name not in starts or name not in ends:
            break
        frames=[{"actions":r["actions"],"state":r["state"],"hand_count":r["diagnostic"]["landmark_hands"]}
                for r in records if r["segment"]==name]
        result=judge(plan,frames,ends[name]-starts[name])
        if not result["passed"]:
            break
        passed.append({**result,"source_session":session})
    if not 0<len(passed)<len(NEAR_PLAN):
        raise ValueError("No valid partial sequence to resume")
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("debug", "verify", "real"), default="debug")
    parser.add_argument("--desktop", action="store_true", help="Continuous Windows desktop mouse with explicit enable.")
    parser.add_argument("--pointer-trace", action="store_true", help="Write desktop per-frame pointer diagnostics locally.")
    parser.add_argument("--three-diagnostic", action="store_true", help="Record a short read-only three/V/palm check after clicking Start.")
    parser.add_argument("--snapshots", action="store_true")
    parser.add_argument("--short", action="store_true", help="Short debug-only diagnostic sequence.")
    parser.add_argument("--click-check", action="store_true", help="Read-only close-range click verification and lossless diagnostic recording.")
    parser.add_argument("--near-demo", action="store_true", help="Common-distance checks and gated sandbox recording.")
    parser.add_argument("--resume-near", help="Carry forward passing read-only segments from a sealed timed-out session.")
    parser.add_argument("--ui-check", action="store_true", help="Build UI and exit without opening the camera.")
    parser.add_argument("--config", type=Path, help="Deployment config. Desktop defaults to the final recommendation.")
    args = parser.parse_args()
    if args.pointer_trace and not args.desktop:
        parser.error("--pointer-trace requires --desktop")
    if args.desktop and (args.mode != "debug" or args.short or args.snapshots or args.click_check or args.near_demo or args.resume_near):
        parser.error("--desktop is a continuous mode and cannot be combined with guided checks or sandbox mode")
    args.config = args.config or (DESKTOP_CONFIG if args.desktop else CONFIG)
    if args.three_diagnostic:
        if not args.desktop or args.pointer_trace or args.ui_check:
            parser.error("--three-diagnostic requires --desktop and its own read-only window")
        from three_pose_diagnostic import capture
        capture(load(args.config), args.config)
        return
    if args.short and args.mode != "debug":
        parser.error("--short is for debug only")
    if args.click_check and (args.mode != "debug" or args.short or args.snapshots):
        parser.error("--click-check uses its own read-only recording plan")
    if args.near_demo and (args.mode!="debug" or args.short or args.snapshots or args.click_check):
        parser.error("--near-demo uses its own verification and recording plan")
    if args.resume_near:
        if not args.near_demo:
            parser.error("--resume-near requires --near-demo")
        resume_near(args.resume_near)
    if args.config.resolve()!=CONFIG.resolve() and (args.mode!="debug" or args.near_demo or args.resume_near):
        parser.error("Alternate configs are available for debug preview and desktop mode")
    desktop = WindowsDesktop() if args.desktop else None
    if desktop:
        desktop.configure_dpi()
    import cv2

    config = load(args.config)
    window = tk.Tk()
    app = CameraWindow(window, args, cv2, Runtime(config, desktop=args.desktop),
                       args.mode == "real" and approved(), desktop)
    if args.ui_check:
        window.after(250, app.close)
    try:
        window.mainloop()
    finally:
        if desktop:
            desktop.release_left()
    if args.ui_check:
        print("CUDA model and preview UI initialized; Camera unopened.")


if __name__ == "__main__":
    main()
