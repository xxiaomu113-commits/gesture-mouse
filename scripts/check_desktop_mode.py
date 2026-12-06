"""Exercise desktop mode with mocked Win32 input and saved recognition events."""

from collections import Counter
import ctypes
from ctypes import wintypes
import json
from threading import Event
from time import perf_counter, sleep
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

from camera_hand_guard import HandGuard
from desktop_gestures import LEFT_HOLD_POSE, DesktopController, click_pose, infer_click
from desktop_mouse import Input, LEFT_DOWN, LEFT_UP, RIGHT_DOWN, RIGHT_UP, WHEEL, WindowsDesktop, desktop_point
from desktop_pipeline import AnalysisFrame, DesktopPipeline, PreviewFrame
from gesture_actions import Action, Controller
from live_gesture import CameraWindow, DESKTOP_CONFIG, PRIVATE
from stage02_data import load, save


RECTS = ((-1280, 120, 0, 1144), (0, 0, 1920, 1080))
TRACK = (200, 180, 66, "Right")
PREVIOUS = PRIVATE / "sessions" / "20261201T121331_cf3134e0" / "events.jsonl"
CLICK = PRIVATE / "sessions" / "20261201T123523_70095e24" / "events.jsonl"
HOLD_EVIDENCE = PRIVATE / "desktop_left_hold"
DRAG_EVIDENCE = PRIVATE / "desktop_drag"


def landmarks(pose):
    points = np.zeros((21, 2))
    points[0] = (156, 220)
    points[1:5] = [(107, 170), (106, 135), (105, 109), (104, 83)] if pose == "thumbs_up" else [
        (107, 170), (105, 145), (113, 141), (122, 135)]
    for index, start in enumerate((5, 9, 13, 17)):
        x = 120 + index * 24
        if (pose == LEFT_HOLD_POSE and index < 3) or pose == "palm":
            spread = (index-1)*20
            points[start:start+4] = [(x,140), (x+spread/3,112), (x+spread*2/3,94), (x+spread,78)]
        elif pose in ("joined_two", "peace", "uncertain_gap") and index < 2:
            spread = {"joined_two": 0, "peace": 19, "uncertain_gap": 6}[pose] * (-1 if index == 0 else 1)
            points[start:start + 4] = [(x, 140), (x + spread / 3, 112),
                                       (x + spread * 2 / 3, 94), (x + spread, 78)]
        else:
            points[start:start + 4] = [(x, 140), (x, 116), (x, 127), (x, 148)]
    return points


class MockUser32:
    def __init__(self):
        self.inputs = []
        self.keys = set()
        self.cursor = (640, 480)
        self.EnumDisplayMonitors = Mock(side_effect=self.enumerate_monitors)
        self.SetCursorPos = Mock(side_effect=self.move)
        self.GetCursorPos = Mock(side_effect=self.position)
        self.SendInput = Mock(side_effect=self.send)
        self.GetAsyncKeyState = Mock(side_effect=lambda key: -32768 if key in self.keys else 0)

    def enumerate_monitors(self, dc, clip, callback, data):
        for i, bounds in enumerate(RECTS, start=1):
            rect = wintypes.RECT(*bounds)
            callback(i, None, ctypes.pointer(rect), data)
        return True

    def move(self, x, y):
        self.cursor = (x, y)
        self.inputs.append(("move", self.cursor))
        return True

    def position(self, pointer):
        point = ctypes.cast(pointer, ctypes.POINTER(wintypes.POINT)).contents
        point.x, point.y = self.cursor
        return True

    def send(self, count, array, size):
        assert size == (40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28)
        for entry in array:
            assert entry.type == 0 and entry.mouse.dx == entry.mouse.dy == 0
            self.inputs.append((entry.mouse.flags, ctypes.c_int32(entry.mouse.data).value, self.cursor))
        return count


def recorded_actions(path, config):
    controller, counts = Controller(config), {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["type"] in ("segment_start", "segment_end", "pause", "camera_disconnect", "close", "error"):
            controller.reset()
        if row["type"] != "frame" or not row["segment"]:
            continue
        if row["state"] == "stale_frame":
            controller.reset()
            continue
        result = controller.step(row["t"], row["label"] if row["state"] == "gesture" else None,
                                 row["tip"], track=row["diagnostic"].get("track"), state=row["state"])
        bucket = counts.setdefault(row["segment"], [])
        bucket.extend(result)
    return counts


class DesktopModeTests(TestCase):
    def setUp(self):
        self.config = load(DESKTOP_CONFIG)
        self.native = MockUser32()
        self.desktop = WindowsDesktop(self.native)

    def test_virtual_desktop_direction_and_edges(self):
        single = ((0, 0, 1920, 1080),)
        margin = self.config["edge_margin"]
        self.assertEqual(desktop_point((margin, margin), single, margin), (0, 0))
        self.assertEqual(desktop_point((1 - margin, 1 - margin), single, margin), (1919, 1079))
        self.assertEqual(desktop_point((0, 0), RECTS, margin), (-1280, 120))
        self.assertEqual(desktop_point((1, 1), RECTS, margin), (1919, 1079))
        self.assertLess(desktop_point((.4, .5), RECTS, margin)[0], desktop_point((.6, .5), RECTS, margin)[0])
        self.assertLess(desktop_point((.7, .3), RECTS, margin)[1], desktop_point((.7, .7), RECTS, margin)[1])

    def test_pointer_physical_edges_and_adjacent_caption_targets(self):
        self.desktop.configure_pointer(self.config)
        rects = ((0, 0, 2560, 1600),)
        self.desktop.monitors = lambda: rects
        now = 0

        def send(tip):
            nonlocal now
            now += 1/30
            self.assertTrue(self.desktop.send(Action("move", tip), .08, captured=now))
            return self.native.cursor

        for tip, expected in (((.18,.21),(0,0)), ((.82,.21),(2559,0)),
                              ((.82,.66),(2559,1599)), ((.18,.66),(0,1599))):
            for _ in range(60):
                result = send(tip)
            self.assertEqual(result, expected)
        for _ in range(60):
            result = send((.82,.21))
        self.assertEqual(result, (2559,0))
        for pixel_x in (2438, 2484, 2532):
            center = .20 + pixel_x/2559*.60
            positions = [send((center + .0018*(-1)**index, .23 + .0018*(-1)**index)) for index in range(50)]
            xs, ys = zip(*positions[-12:])
            self.assertEqual(set(ys), {0})
            self.assertLessEqual(max(xs)-min(xs), 3)
            self.assertLessEqual(abs(xs[-1]-pixel_x), 3)
        self.assertGreater(send((center, .25))[1], 0)

    def test_pointer_resumes_with_limited_first_step_and_cursor_readback(self):
        self.desktop.configure_pointer(self.config)
        self.desktop.monitors = lambda: ((0,0,2560,1600),)
        self.native.cursor = (1400,700)
        self.assertTrue(self.desktop.send(Action("move",(.80,.60)), .08, captured=1))
        self.assertLessEqual(np.linalg.norm(np.array(self.native.cursor)-(1400,700)), 34)
        self.desktop.pointer.pause()
        self.native.cursor = (900,500)  # A pointer moved outside the gesture application.
        self.assertTrue(self.desktop.send(Action("move",(.80,.60)), .08, captured=1.2))
        self.assertLessEqual(np.linalg.norm(np.array(self.native.cursor)-(900,500)), 34)
        self.assertEqual(self.native.cursor,self.desktop.pointer.trace["requested"])
        self.native.SetCursorPos.side_effect = lambda x,y: False
        self.assertFalse(self.desktop.send(Action("move",(.80,.60)), .08, captured=1.24))
        self.assertEqual(self.desktop.pointer.trace["reason"],"windows_move_failed")

    def test_saved_frames_through_mock_input(self):
        if not CLICK.is_file() or not PREVIOUS.is_file():
            self.skipTest("Historical private sessions are available only in the original workspace.")
        body = recorded_actions(PREVIOUS, self.config)
        short = recorded_actions(CLICK, self.config)
        stages = ((body, "one_near", "move", 240), (short, "click_first", "click", 1),
                  (short, "click_hold", "click", 1), (body, "peace_near", "scroll_up", 22),
                  (body, "palm_near", "scroll_down", 21))
        for source, label, kind, expected in stages:
            self.assertEqual(Counter(a.kind for a in source[label])[kind], expected, label)
            for action in source[label]:
                self.assertTrue(self.desktop.send(action, self.config["edge_margin"]))
        self.assertEqual(body["joined_two"], [])
        self.assertEqual(short["click_exit"], [])
        wheel = [item[1] for item in self.native.inputs if item[0] == WHEEL]
        self.assertEqual(Counter(wheel), {120: 22, -120: 21})
        buttons = [entry for entry in self.native.inputs if entry[0] in (LEFT_DOWN, LEFT_UP)]
        self.assertEqual([event[0] for event in buttons], [LEFT_DOWN, LEFT_UP] * 2)
        self.assertEqual(buttons[0][2], buttons[1][2])
        save(PRIVATE / "desktop_replay_check.json", {
            "scope": "saved predictions with mock Win32 output",
            "action_counts": {segment: dict(Counter(a.kind for a in source[segment]))
                              for source, segment, _, _ in stages},
            "joined_two_actions": 0, "click_exit_actions": 0, "actual_system_sends": 0,
        })

    def test_partial_click_releases_button(self):
        for action, inserted, release in (("click", 1, LEFT_UP), ("double_click", 3, LEFT_UP),
                                          ("right_click", 1, RIGHT_UP)):
            with self.subTest(action=action):
                self.native.SendInput.side_effect = [inserted, 1]
                self.assertFalse(self.desktop.send(Action(action), .08))
                recovery = self.native.SendInput.call_args.args[1][0].mouse
                self.assertEqual(recovery.flags, release)

    def test_double_click_requires_confirmed_locked_position(self):
        aim = (2510, 26)
        for result in (False, True):
            with self.subTest(set_cursor_result=result):
                self.native.SetCursorPos.side_effect = lambda x, y: result
                self.assertFalse(self.desktop.send(Action("double_click", aim), .08))
                self.native.SendInput.assert_not_called()
        self.native.SetCursorPos.side_effect = self.native.move
        self.native.SetCursorPos.reset_mock()
        self.assertTrue(self.desktop.send(Action("double_click", aim), .08))
        self.native.SetCursorPos.assert_called_once_with(*aim)
        self.native.SendInput.assert_called_once()
        self.assertEqual(self.native.inputs, [("move", aim),
            *((flag, 0, aim) for flag in (LEFT_DOWN, LEFT_UP, LEFT_DOWN, LEFT_UP))])

    def test_thumb_aim_clears_on_hand_loss_switch_gap_or_pause(self):
        for stop in ("hand_loss", "hand_switch", "frame_gap", "pause"):
            with self.subTest(stop=stop):
                control = DesktopController(self.config)
                now = 0.0
                for _ in range(8):
                    now += .04
                    actions = control.step(now, "one", (.55, .44), track=TRACK,
                                           state="gesture", geometry=(1.45, .99))
                    if actions:
                        control.delivered_move(actions[0].value, (1280, 800))
                now += .04
                self.assertFalse(control.step(now, "one", (.55, .50), track=TRACK,
                                              state="gesture", geometry=(1.24, .78)))
                self.assertTrue(control.frozen)
                next_track = TRACK
                if stop == "hand_loss":
                    now += .04
                    control.step(now, None, state="guard_no_hand")
                elif stop == "hand_switch":
                    next_track = (*TRACK[:3], "Left")
                elif stop == "frame_gap":
                    now += .4
                else:
                    control.reset()
                issued = []
                for _ in range(12):
                    now += .04
                    issued.extend(control.step(now, "thumbs_up", state="gesture", track=next_track))
                self.assertEqual(issued, [Action("double_click")])

    def test_folded_index_fist_requires_closed_digits_and_tucked_thumb(self):
        points = landmarks("fist")
        points[7:9] = [(119, 107), (120, 127)]
        self.assertIsNone(HandGuard.gesture(points, .82))
        self.assertTrue(HandGuard.folded_index_fist(points, .82))

        partial = points.copy()
        partial[19:21] = [(198, 103), (200, 95)]
        self.assertFalse(HandGuard.folded_index_fist(partial, .82))

        thumbs_up = points.copy()
        thumbs_up[1:5] = landmarks("thumbs_up")[1:5]
        self.assertEqual(click_pose(thumbs_up), "thumbs_up")
        self.assertFalse(HandGuard.folded_index_fist(thumbs_up, .82))

    def test_click_pose_geometry_and_mask_gate(self):
        for pose, output in (("thumbs_up", "thumbs_up"), ("fist", None),
                             ("joined_two", "joined_two"), ("peace", None), ("uncertain_gap", None)):
            with self.subTest(pose=pose):
                points = landmarks(pose)
                self.assertEqual(click_pose(points), output)
                points[:, 0] = 300 - points[:, 0]
                self.assertEqual(click_pose(points), output)
        for pose, tip in (("thumbs_up", 4), ("joined_two", 8)):
            with self.subTest(pose=pose):
                points = landmarks(pose)
                mask = Image.new("L", (300, 250))
                mask.putpixel(tuple(points[tip].astype(int)), 255)
                domain = Mock()
                domain.segment.return_value = mask
                domain.guard.refine.return_value = mask
                if pose == "joined_two":
                    mask.putpixel(tuple(points[12].astype(int)), 255)
                detected, label, _, state, _ = infer_click(None, domain, [(points, "Right")])
                self.assertEqual((label, state), (pose, "gesture"))
                self.assertIs(detected[0][2], mask)
                ImageDraw.Draw(mask).point(tuple(points[tip].astype(int)), fill=0)
                self.assertEqual(infer_click(None, domain, [(points, "Right")])[3], "desktop_click_mask_rejected")

    def test_three_finger_geometry_and_real_mask_checks(self):
        import cv2

        points = landmarks(LEFT_HOLD_POSE)
        self.assertEqual(click_pose(points), LEFT_HOLD_POSE)
        reflected = points.copy()
        reflected[:, 0] = 300-reflected[:, 0]
        self.assertEqual(click_pose(reflected), LEFT_HOLD_POSE)
        for pose in ("peace", "joined_two", "palm", "thumbs_up", "fist"):
            self.assertNotEqual(click_pose(landmarks(pose)), LEFT_HOLD_POSE, pose)
        splayed_thumb = points.copy()
        splayed_thumb[4] = (62, 131)
        three = {}
        self.assertIsNone(click_pose(splayed_thumb, three))
        self.assertIn("thumb_not_tucked", three["reasons"])
        joined_ring = points.copy()
        joined_ring[16, 0] = points[12, 0]+6
        self.assertIsNone(click_pose(joined_ring))

        domain = Mock()
        domain.guard = HandGuard.__new__(HandGuard)
        domain.guard.cv2 = cv2
        raw = Image.new("L", (320, 250))
        draw = ImageDraw.Draw(raw)
        draw.rectangle((108, 138, 200, 224), fill=255)
        for start in (5, 9, 13):
            draw.line([tuple(point) for point in points[start:start+4]], fill=255, width=15)
        domain.segment.return_value = raw
        self.assertEqual(infer_click(None, domain, [(points, "Right")])[1], LEFT_HOLD_POSE)
        for gap, a, b in (("index_middle", 8, 12), ("middle_ring", 12, 16)):
            merged = raw.copy()
            ImageDraw.Draw(merged).line((tuple(points[a]), tuple(points[b])), fill=255, width=7)
            domain.segment.return_value = merged
            detected, label, _, state, evidence = infer_click(None, domain, [(points, "Right")])
            self.assertEqual((detected, label, state), ([], None, "desktop_hold_mask_rejected"))
            self.assertEqual(evidence["mask_check"]["rejection"], "spread_three_gap_filled")
            self.assertEqual(evidence["mask_check"]["filled_gaps"], [gap])
        erased = raw.copy()
        x, y = points[16]
        ImageDraw.Draw(erased).rectangle((x-6, y-6, x+6, y+6), fill=0)
        domain.segment.return_value = erased
        self.assertEqual(infer_click(None, domain, [(points, "Right")])[3], "desktop_hold_mask_rejected")
        self.assertIsNone(infer_click(None, domain, [(points, "Right"), (reflected, "Left")], three))
        self.assertEqual(three["rejection"], "multiple_hands")

    def make_window(self):
        self.clock = 1.0
        self.runtime = SimpleNamespace(c=self.config, raw_evidence={"track": TRACK}, infer=Mock())
        cv2 = SimpleNamespace(cvtColor=lambda frame, _: frame, COLOR_BGR2RGB=0, VideoCapture=Mock())
        args = SimpleNamespace(near_demo=False, click_check=False, short=False, snapshots=False)
        for mock_target in ("live_gesture.tk.StringVar", "live_gesture.ttk", "live_gesture.ImageTk.PhotoImage"):
            mock = patch(mock_target)
            mock.start()
            self.addCleanup(mock.stop)
        mock = patch("live_gesture.perf_counter", side_effect=lambda: self.clock)
        mock.start()
        self.addCleanup(mock.stop)
        app = CameraWindow(Mock(), args, cv2, self.runtime, False, self.desktop)
        self.addCleanup(app.desktop_keys.close)
        self.assertIsNone(app.camera)
        app.enable()
        self.assertFalse(app.armed)
        cv2.VideoCapture.assert_not_called()
        app.camera, app.t0, app.frame_id, app.last_frame = Mock(), self.clock, 0, self.clock
        app.pipeline = Mock()
        self.next_id = 0
        self.trajectory = []
        return app

    def frame(self, app, label, tip=None, state="gesture", lag=0.0, geometry=None, track=TRACK):
        self.clock += .04
        self.next_id += 1
        self.runtime.infer.return_value = ([], [], label, tip, state)
        _, _, label, tip, state = self.runtime.infer(None)
        if tip is not None and self.config["mirror"]:
            tip = (1-tip[0], tip[1])
        image = Image.new("RGB", (16, 16))
        captured = self.clock-lag
        result = AnalysisFrame(self.next_id, captured, image, self.clock, 0, label, state, tip,
                               {"track": track, "index_geometry": geometry}, 1)
        app.pipeline.snapshot.return_value = (PreviewFrame(self.next_id, self.clock, image), result, None)
        before = len(self.native.inputs)
        app.tick()
        self.trajectory.append({"id": result.id, "captured": captured, "label": label, "state": state,
                                "tip": tip, "palm_track": track, "index_geometry": geometry,
                                "screen": self.native.cursor, "native_events": self.native.inputs[before:]})

    def arm_three_finger_hold(self, app):
        self.frame(app, None, state="guard_no_hand", track=None)
        app.enable()
        for _ in range(9):
            self.frame(app, LEFT_HOLD_POSE)
        self.assertTrue(self.desktop.left_held)
        self.assertEqual(self.native.inputs, [(LEFT_DOWN, 0, (640, 480))])

    def test_left_hold_dwell_release_rearm_and_dispatch(self):
        app = self.make_window()
        self.frame(app, None, state="guard_no_hand", track=None)
        app.enable()
        for _ in range(3):
            self.frame(app, LEFT_HOLD_POSE)
        self.frame(app, None, state="guard_ambiguous_pose")
        self.assertEqual(self.native.inputs, [])
        for _ in range(100):
            self.frame(app, LEFT_HOLD_POSE)
        self.assertEqual(self.native.inputs, [(LEFT_DOWN, 0, (640, 480))])
        self.assertIn("Left button held", app.status.set.call_args.args[0])
        app.enable()
        self.frame(app, LEFT_HOLD_POSE)
        self.assertTrue(self.desktop.left_held)
        self.frame(app, "fist")
        for _ in range(8):
            self.frame(app, "fist")
        self.assertEqual(self.native.inputs, [(LEFT_DOWN, 0, (640, 480)), (LEFT_UP, 0, (640, 480))])
        for _ in range(9):
            self.frame(app, LEFT_HOLD_POSE)
        self.assertTrue(self.desktop.left_held)
        self.frame(app, "peace")
        self.assertEqual([event[0] for event in self.native.inputs], [LEFT_DOWN, LEFT_UP]*2)
        for _ in range(7):
            self.frame(app, "peace")
        self.assertEqual([event[0] for event in self.native.inputs], [LEFT_DOWN, LEFT_UP]*2 + [WHEEL])
        for pose, expected in (("palm", [(WHEEL, -120)]),
                               ("thumbs_up", [(LEFT_DOWN, 0), (LEFT_UP, 0)]*2),
                               ("joined_two", [(RIGHT_DOWN, 0), (RIGHT_UP, 0)])):
            with self.subTest(pose=pose):
                start = len(self.native.inputs)
                for _ in range(9):
                    self.frame(app, LEFT_HOLD_POSE)
                self.frame(app, pose)
                self.assertEqual([e[:2] for e in self.native.inputs[start:]], [(LEFT_DOWN, 0), (LEFT_UP, 0)])
                for _ in range(7):
                    self.frame(app, pose)
                self.assertEqual([e[:2] for e in self.native.inputs[start+2:]], expected)
        save(HOLD_EVIDENCE / "hold_sequence.json", {"input": "simulated", "fps": 25,
             "flags": {"LEFT_DOWN": LEFT_DOWN, "LEFT_UP": LEFT_UP, "WHEEL": WHEEL},
             "events": self.native.inputs, "frames": self.trajectory})

    def test_left_hold_releases_on_loss_stale_keys_and_close(self):
        outcomes = {}
        for cause in ("hand_loss", "track_loss", "track_swap", "mask_loss", "stale_analysis",
                      "analysis_timeout", "disconnect", "camera_timeout", "f8", "f12", "window_close"):
            with self.subTest(cause=cause):
                self.native.inputs.clear()
                app = self.make_window()
                self.arm_three_finger_hold(app)
                if cause == "hand_loss":
                    self.frame(app, None, state="guard_no_hand", track=None)
                elif cause == "track_loss":
                    self.frame(app, LEFT_HOLD_POSE, track=None)
                elif cause == "track_swap":
                    self.frame(app, LEFT_HOLD_POSE, track=(200, 180, 66, "Left"))
                elif cause == "mask_loss":
                    self.frame(app, None, state="desktop_hold_mask_rejected")
                elif cause == "stale_analysis":
                    self.frame(app, LEFT_HOLD_POSE, lag=.5)
                elif cause == "analysis_timeout":
                    self.clock += .5
                    _, result, _ = app.pipeline.snapshot.return_value
                    preview = PreviewFrame(self.next_id+1, self.clock, result.image)
                    app.pipeline.snapshot.return_value = (preview, result, None)
                    app.tick()
                elif cause == "disconnect":
                    app.pipeline.snapshot.return_value = (None, None, "camera disconnected")
                    app.tick()
                elif cause == "camera_timeout":
                    self.clock += .5
                    app.pipeline.snapshot.return_value = (None, None, None)
                    app.tick()
                elif cause in ("f8", "f12"):
                    key, signal = ((0x77, app.desktop_keys.pause_requested) if cause == "f8"
                                   else (0x7B, app.desktop_keys.exit_requested))
                    self.native.keys.add(key)
                    try:
                        self.assertTrue(signal.wait(1))
                        app.check_desktop_keys()
                    finally:
                        self.native.keys.remove(key)
                else:
                    delete_window = app.window.protocol.call_args.args[1]
                    delete_window()
                self.assertFalse(self.desktop.left_held)
                self.assertFalse(app.controller.holding_left)
                if cause not in ("f12", "window_close", "disconnect"):
                    app.close()
                self.assertEqual(self.native.inputs, [(LEFT_DOWN, 0, (640, 480)), (LEFT_UP, 0, (640, 480))])
                app.window.destroy.assert_called_once()
                outcomes[cause] = self.native.inputs.copy()
        save(HOLD_EVIDENCE / "release_paths.json", {"input": "simulated", "paths": outcomes})

    def test_left_release_retries_while_disarmed(self):
        app = self.make_window()
        self.arm_three_finger_hold(app)
        self.native.SendInput.side_effect = [0]
        app.pause()
        self.assertTrue(self.desktop.left_held)
        self.native.SendInput.side_effect = self.native.send
        app.enable()
        self.assertFalse(app.armed)
        app.tick()
        self.assertFalse(self.desktop.left_held)
        self.assertEqual(self.native.inputs, [(LEFT_DOWN, 0, (640, 480)), (LEFT_UP, 0, (640, 480))])

    def test_continuous_dispatch_and_stop_without_focus(self):
        app = self.make_window()
        for _ in range(8):
            self.frame(app, "peace")
        self.assertEqual(self.native.inputs, [])
        app.enable()
        self.assertTrue(app.armed)
        self.assertIsNone(app.sandbox)
        self.assertEqual(app.index, -1)
        self.assertEqual(app.plan, [])
        self.native.cursor = self.desktop.pointer.pixel_target((.38,.41), RECTS)
        for n in range(14):
            self.frame(app, "one", (.62 - n * .013, .41))
        positions = [value for event, value in self.native.inputs if event == "move"]
        self.assertGreater(len(positions), 2)
        self.assertLess(positions[0][0], positions[-1][0])  # Mirror once before display mapping.
        for _ in range(14):
            self.frame(app, "fist")
        buttons = [entry[0] for entry in self.native.inputs if entry[0] in (LEFT_DOWN, LEFT_UP)]
        self.assertEqual(buttons, [LEFT_DOWN, LEFT_UP])
        self.assertEqual(self.native.inputs[-1][2], positions[-1])
        for label, sign in (("peace", 120), ("palm", -120)):
            before = len(self.native.inputs)
            for _ in range(10):
                self.frame(app, label)
            self.assertIn((WHEEL, sign, positions[-1]), self.native.inputs[before:])
            stopped = len(self.native.inputs)
            self.frame(app, label, state="guard_no_agreeing_mask")
            self.frame(app, None, state="guard_no_hand")
            self.frame(app, label, lag=.5)
            self.assertEqual(len(self.native.inputs), stopped)
        camera = app.camera
        app.pipeline.snapshot.return_value = (None, None, "camera disconnected")
        app.tick()
        self.assertEqual(len(self.native.inputs), stopped)
        self.assertFalse(app.armed)
        camera.close.assert_called_once()
        app.window.destroy.assert_called_once()

    def test_enable_clicked_during_camera_warmup_arms_on_first_frame(self):
        app = self.make_window()
        app.enable()
        self.assertFalse(app.armed)
        self.assertEqual(self.native.inputs, [])
        self.frame(app, "one", (.60, .41))
        self.assertTrue(app.armed)
        self.assertEqual(self.native.inputs, [])
        for n in range(12):
            self.frame(app, "one", (.60 - n * .01, .41))
        self.assertTrue(any(entry[0] == "move" for entry in self.native.inputs))

    def test_pausing_while_waiting_for_first_frame_cancels_enable(self):
        app = self.make_window()
        app.enable()
        app.desktop_keys.pause_requested.set()
        for n in range(12):
            self.frame(app, "one", (.60 - n * .01, .41))
        self.assertFalse(app.armed)
        self.assertEqual(self.native.inputs, [])

    def test_enable_expires_when_camera_cannot_deliver_a_frame(self):
        app = self.make_window()
        app.enable()
        self.clock += 3.1
        self.frame(app, "one", (.60, .41))
        self.assertFalse(app.armed)
        self.assertIsNone(app.desktop_enable_until)
        self.assertEqual(self.native.inputs, [])
        app.enable()
        self.assertTrue(app.armed)

    def test_cursor_resumes_after_releasing_three_finger_hold(self):
        app = self.make_window()
        self.frame(app, None, state="guard_no_hand", track=None)
        app.enable()
        target = self.desktop.pointer.pixel_target((.44, .41), RECTS)
        self.native.cursor = target
        for _ in range(9):
            self.frame(app, LEFT_HOLD_POSE)
        self.frame(app, "one", (.56, .41))
        self.assertEqual(self.native.inputs, [(LEFT_DOWN, 0, target), (LEFT_UP, 0, target)])
        self.assertFalse(self.desktop.left_held)
        for n in range(12):
            self.frame(app, "one", (.56 - n * .01, .41))
        positions = [event[1] for event in self.native.inputs if event[0] == "move"]
        self.assertGreater(len(positions), 2)
        self.assertLess(positions[0][0], positions[-1][0])
        self.assertTrue(app.armed)

    def test_three_fingers_drag_from_current_cursor_until_released(self):
        app = self.make_window()
        self.frame(app, None, state="guard_no_hand", track=None)
        app.enable()
        start = self.native.cursor
        for _ in range(10):
            self.frame(app, LEFT_HOLD_POSE, (.60, .41))
        self.assertEqual(self.native.inputs, [(LEFT_DOWN, 0, start)])
        self.frame(app, LEFT_HOLD_POSE, (.598, .412))
        self.assertEqual(self.native.inputs, [(LEFT_DOWN, 0, start)])
        for i in range(1, 15):
            self.frame(app, LEFT_HOLD_POSE, (.60 - i * .008, .41 + i * .004))
        positions = [event[1] for event in self.native.inputs if event[0] == "move"]
        self.assertGreater(len(positions), 3)
        self.assertGreater(positions[-1][0], start[0] + 30)
        self.assertGreater(positions[-1][1], start[1] + 15)
        self.frame(app, None, state="guard_no_hand", track=None)
        self.assertEqual(self.native.inputs[0], (LEFT_DOWN, 0, start))
        self.assertEqual(self.native.inputs[-1], (LEFT_UP, 0, positions[-1]))
        self.assertTrue(all(event[0] == "move" for event in self.native.inputs[1:-1]))
        self.assertFalse(self.desktop.left_held)
        save(DRAG_EVIDENCE / "drag_sequence.json", {"input": "constructed motion, simulated Win32",
             "events": self.native.inputs, "frames": self.trajectory, "real_mouse_events": 0})

    def test_f8_releases_moving_drag_before_next_result(self):
        app = self.make_window()
        self.frame(app, None, state="guard_no_hand", track=None)
        app.enable()
        for _ in range(10):
            self.frame(app, LEFT_HOLD_POSE, (.60, .41))
        self.frame(app, LEFT_HOLD_POSE, (.56, .43))
        self.assertEqual(self.native.inputs[-1][0], "move")
        cursor = self.native.cursor
        app.desktop_keys.pause_requested.set()
        self.frame(app, LEFT_HOLD_POSE, (.52, .45))
        self.assertEqual(self.native.inputs[-1], (LEFT_UP, 0, cursor))
        self.assertFalse(app.armed)
        self.assertIsNone(self.desktop.drag_origin)
        event_count = len(self.native.inputs)
        self.frame(app, LEFT_HOLD_POSE, (.48, .47))
        self.assertEqual(len(self.native.inputs), event_count)

    def test_stop_keys_latched_during_inference(self):
        app = self.make_window()
        self.frame(app, "palm")
        app.enable()
        for _ in range(3):
            self.frame(app, "palm")

        def interrupt(key, signal):
            self.native.keys.add(key)
            try:
                self.assertTrue(signal.wait(1))
            finally:
                self.native.keys.remove(key)
            return [], [], "palm", None, "gesture"

        self.runtime.infer.side_effect = lambda _: interrupt(0x77, app.desktop_keys.pause_requested)
        self.frame(app, "palm")
        self.assertEqual(self.native.inputs, [])
        self.assertFalse(app.armed)
        self.assertTrue(app.paused)
        self.runtime.infer.side_effect = None
        for _ in range(9):
            self.frame(app, "palm")
        self.assertEqual(self.native.inputs, [])
        app.enable()
        self.assertTrue(app.armed)
        for _ in range(3):
            self.frame(app, "palm")
        self.runtime.infer.side_effect = lambda _: interrupt(0x7B, app.desktop_keys.exit_requested)
        self.frame(app, "palm")
        self.assertEqual(self.native.inputs, [])
        self.assertFalse(app.armed)
        app.window.destroy.assert_called_once()

    def test_camera_timeout_requires_reenable(self):
        app = self.make_window()
        self.frame(app, "palm")
        app.enable()
        for _ in range(8):
            self.frame(app, "palm")
        before = len(self.native.inputs)
        self.assertGreater(before, 0)
        self.clock += .5
        app.pipeline.snapshot.return_value = (None, None, None)
        app.tick()
        self.assertFalse(app.armed)
        for _ in range(8):
            self.frame(app, "palm")
        self.assertEqual(len(self.native.inputs), before)

    def test_new_clicks_without_cursor_motion_or_retrigger(self):
        app = self.make_window()

        def hold(pose, frames=16, state="gesture"):
            for _ in range(frames):
                self.frame(app, pose, state=state)

        hold("thumbs_up")
        self.assertEqual(self.native.inputs, [])
        app.enable()
        self.assertTrue(app.armed)
        for pose, flags in (("thumbs_up", (LEFT_DOWN, LEFT_UP, LEFT_DOWN, LEFT_UP)),
                            ("joined_two", (RIGHT_DOWN, RIGHT_UP))):
            with self.subTest(pose=pose):
                self.native.inputs.clear()
                self.native.SendInput.reset_mock()
                hold(pose)
                hold(None, frames=2, state="guard_ambiguous_pose")
                hold(None, frames=1, state="guard_no_hand")
                hold("fist", frames=3)
                hold(pose, frames=25)
                app.pause()
                app.enable()
                hold(pose)
                self.native.SendInput.assert_called_once()
                self.assertEqual(self.native.SendInput.call_args.args[0], len(flags))
                expected = [(flag, 0, (640, 480)) for flag in flags]
                self.assertEqual(self.native.inputs, expected)
                hold(None, frames=10, state="guard_no_hand")
                hold(pose)
                self.assertEqual(self.native.inputs, expected * 2)
                self.assertEqual(self.native.SendInput.call_count, 2)
                self.native.SetCursorPos.assert_not_called()

    def test_latest_frame_and_overlay_remain_aligned(self):
        gate, entered = Event(), Event()
        processed = []

        def infer(image):
            value = image.getpixel((0, 0))[0]
            processed.append(value)
            entered.set()
            if value == 1:
                gate.wait(2)
            return [], [], str(value), None, "gesture"

        runtime = SimpleNamespace(c=self.config, infer=infer, raw_evidence={})
        cv = SimpleNamespace(cvtColor=lambda frame, _: frame, COLOR_BGR2RGB=0)
        pipeline = DesktopPipeline(runtime, cv)
        self.addCleanup(pipeline.close)
        try:
            clock = perf_counter()
            pipeline.push((clock, clock, np.full((8, 8, 3), 1, np.uint8)))
            self.assertTrue(entered.wait(1))
            for value in (2, 3, 4):
                clock = perf_counter()
                pipeline.push((clock, clock, np.full((8, 8, 3), value, np.uint8)))
            self.assertEqual(pipeline.snapshot()[0].id, 4)
            self.assertIsNone(pipeline.snapshot()[1])
        finally:
            gate.set()
        deadline = perf_counter() + .5
        while perf_counter() < deadline:
            _, result, failure = pipeline.snapshot()
            self.assertIsNone(failure)
            if result is not None and result.id == 4:
                break
            sleep(.003)
        self.assertEqual(processed, [1, 4])
        self.assertEqual((result.id, result.label, result.image.getpixel((0, 0))[0]), (4, "4", 4))

    def test_pending_results_are_not_recounted_or_reused_after_rearm(self):
        app = self.make_window()
        self.frame(app, "palm")
        app.enable()
        self.frame(app, "palm")
        for _ in range(20):
            self.clock += .005
            app.tick()
        self.assertEqual(app.controller.legacy.frames, 1)
        self.assertFalse(self.native.inputs)
        app.pause()
        app.enable()
        for _ in range(8):
            self.frame(app, "palm", lag=.32)
        self.assertFalse(self.native.inputs)

    def test_grip_locks_last_screen_point_and_cancels_cleanly(self):
        app = self.make_window()
        self.frame(app, "one", (.6, .30), geometry=(1.4, .99))
        app.enable()
        for index in range(14):
            self.frame(app, "one", (.6, .30+index*.010), geometry=(1.4, .99))
        translations = [row[1] for row in self.native.inputs if row[0] == "move"]
        self.assertGreater(translations[-1][1], translations[0][1])
        aim = translations[-1]
        count = len(self.native.inputs)
        for index in range(3):
            self.frame(app, "one", (.6, .46+index*.035), geometry=(1.28-index*.05, .88))
        self.frame(app, None, state="unstable_tip", geometry=(1.05, .56))
        for _ in range(18):
            self.frame(app, "fist", geometry=(.74, .02))
        self.assertEqual(self.native.inputs[count:], [(LEFT_DOWN, 0, aim), (LEFT_UP, 0, aim)])
        for index in range(14):
            self.frame(app, "one", (.6, .30+index*.012), geometry=(1.4, .99))
        count = len(self.native.inputs)
        self.frame(app, "one", (.6, .57), geometry=(1.16, .70))
        self.assertEqual(len(self.native.inputs), count)
        for _ in range(14):
            self.frame(app, "one", (.6, .44), geometry=(1.4, .99))
        self.assertTrue(all(row[0] == "move" for row in self.native.inputs[count:]))
        self.assertGreater(len(self.native.inputs), count)
        self.frame(app, "one", (.6, .57), geometry=(1.16, .70))
        self.frame(app, None, state="guard_no_hand", track=None)
        for _ in range(12):
            self.frame(app, "fist", geometry=(.74, .02))
        self.assertEqual(sum(row[0] == LEFT_DOWN for row in self.native.inputs), 1)
        save(PRIVATE / "desktop_repair" / "click_synthetic_coordinates.json", {
            "scope": "synthetic landmarks and simulated Win32 cursor", "actual_system_clicks": 0,
            "locked_position": aim, "frames": self.trajectory,
        })

    def test_slow_index_retraction_locks_both_left_click_gestures(self):
        for pose, kind, presses in (("fist", "click", 1), ("thumbs_up", "double_click", 2)):
            with self.subTest(pose=pose):
                controller = DesktopController(self.config)
                aim = (1280, 800)
                self.native.cursor = aim
                self.native.inputs.clear()
                for i in range(1, 40):
                    now = i/30
                    if i < 10:
                        label, state, geometry = "one", "gesture", (1.5, .997, (200, 81))
                    elif i < 18:
                        drop = (i-9)*1.8
                        label, state = "one", "gesture"
                        geometry = ((99-drop)/66, .997, (200, 81+drop))
                    elif i == 18:
                        label, state, geometry = None, "guard_ambiguous_pose", None
                    else:
                        label, state, geometry = pose, "gesture", None
                    aim_tip = (.5, geometry[2][1]/479) if label == "one" else None
                    actions = controller.step(now,label,aim_tip,track=TRACK,state=state,geometry=geometry)
                    for action in actions:
                        if i < 10:
                            self.assertEqual(action.kind, "move")
                            controller.delivered_move(action.value, aim)
                        else:
                            self.assertEqual(action, Action(kind, aim))
                            self.assertTrue(self.desktop.send(action, .08))
                    if i == 10:
                        self.assertTrue(controller.frozen)
                self.assertEqual(self.native.inputs, [(flag, 0, aim) for flag in (LEFT_DOWN, LEFT_UP)*presses])

    def test_straight_finger_recovers_at_a_different_projected_height(self):
        app = self.make_window()
        def send(palm_x, height, bend):
            track = (palm_x, *TRACK[1:])
            finger = (palm_x, TRACK[1]-height)
            self.frame(app, "one", (finger[0]/320, finger[1]/240), track=track,
                       geometry=(height/TRACK[2], bend, finger, bend))

        send(200, 99, .995)
        app.enable()
        for _ in range(12):
            send(200, 99, .995)
        aim = self.native.cursor
        before = len(self.native.inputs)
        send(200, 94, .915)
        self.assertTrue(app.controller.frozen)
        self.assertFalse(app.controller.grip_confirmed)
        self.assertEqual(self.native.cursor, aim)
        for i in range(1, 17):
            send(200+i*.65, 94-(i%2)*.2, .915)
        self.assertFalse(app.controller.frozen)
        self.assertGreater(len(self.native.inputs), before)
        first = self.native.inputs[before]
        self.assertEqual(first[0], "move")
        self.assertLessEqual(np.linalg.norm(np.array(first[1])-aim), 42)
        self.assertTrue(all(event[0] == "move" for event in self.native.inputs[before:]))


if __name__ == "__main__":
    main(verbosity=2)
