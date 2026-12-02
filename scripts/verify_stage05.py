"""Exercise decisions, model replay and summarize user-started camera sessions."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from gesture_actions import Controller, index_tip, screen_point
from live_gesture import CONFIG, PLAN, PRIVATE, STAGE, CameraReader, Runtime, for_display, source_hashes
from stage02_data import DATA, digest, load, overlay, save


def feed(controller, label, start, n=8, step=.05, tip=None):
    return [(start+i*step, action.kind) for i in range(n)
            for action in controller.step(start+i*step, label, tip)]


def tests(config):
    config = {k: v for k, v in config.items()
              if k not in ("tracked_click", "move_onset_distance", "peace_stable_seconds")}
    cases = {}
    def record(name, statement):
        assert statement, name
        cases[name] = "PASS"
    f = (.4, .3)
    c = Controller(config)
    record("startup fist cannot click", not feed(c, "fist", 0))
    move = feed(c, "one", .40, n=8, tip=f)
    record("move only after frame and time debounce", move and move[0][0] >= .55)
    clicks = feed(c, "fist", .80, n=16)
    record("one click across sustained fist", [kind for _,kind in clicks] == ["click"])
    feed(c, "one", 1.61, n=8, tip=f)
    record("time gap cancels one-to-fist click", not feed(c, "fist", 2.40))
    c = Controller(config)
    record("short false gesture does not arm", not feed(c, "one", 0, n=3, tip=f)
           and not feed(c, "fist", .15))
    for interrupt in (None, "hand_reject", "conflict", "low_confidence"):
        c = Controller(config)
        feed(c, "one", 0, tip=f)
        record(f"{interrupt} cancels click chain",
               not c.step(.4, interrupt) and not feed(c, "fist", .45))
    c = Controller(config)
    up = feed(c, "peace", 0, n=20)
    down = feed(c, "palm", 1, n=20)
    for kind, events in (("scroll_up", up), ("scroll_down", down)):
        record(f"{kind} sign and rate", len(events) >= 2 and all(k == kind for _, k in events)
               and all(b[0]-a[0] >= config["scroll_interval_seconds"]-1e-7 for a,b in zip(events, events[1:])))
    record("release and startup palm debounce", not c.step(2,None) and not feed(c,"palm",2.05,n=3))
    c.reset()
    record("pause/disconnect reset removes click history", not feed(c, "fist", 2.3))
    c = Controller(config)
    feed(c,"one",0,tip=f)
    record("jump or absent tip yields no move", not c.step(.4,"one",(.9,.3)) and not c.step(.45,"one"))
    c = Controller(config)
    feed(c,"one",0,tip=f)
    moved = c.step(.4, "one", (.5,.3))[0].value
    record("position smoothing", abs(moved[0]-(.4+config["smooth_alpha"]*.1)) < 1e-7)
    mask = Image.new("L",(160,160))
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle((37,66,83,119),8,fill=255)
    draw.rounded_rectangle((53,17,64,87),5,fill=255)
    left = index_tip(mask,config["tip_min_aspect"],config["tip_axis_min_up"])
    right = index_tip(ImageOps.mirror(mask),config["tip_min_aspect"],config["tip_axis_min_up"])
    rect = (-640,100,1920,1080)
    record("mirrored mask reverses horizontal position", left and right and abs(left[0]+right[0]-1)<.02
           and screen_point(left,rect,.08)[0] < screen_point(right,rect,.08)[0])
    record("screen bounds and reversed direction", screen_point((0,0),rect,.08)==(-640,100)
           and screen_point((1,1),rect,.08)==(1279,1179)
           and screen_point((.8,.25),rect,.08)[1] < screen_point((.8,.75),rect,.08)[1])
    view, candidates, pointer = for_display(mask.convert("RGB"), [(1,.9,mask)],left,True)
    record("display mirror keeps mask, image and pointer aligned", candidates[0][2].tobytes()==ImageOps.mirror(mask).tobytes()
           and view.getchannel("R").tobytes()==candidates[0][2].tobytes() and abs(pointer[0]-right[0])<.02)
    draw.rectangle((0,0,15,15),fill=255)
    record("cropped or edge-touching tip rejected", index_tip(mask,1.45,.35) is None)
    class FakeCapture:
        def __init__(self):
            self.reads, self.released = 0, False
        def isOpened(self):
            return True
        def read(self):
            self.reads += 1
            return (True,np.zeros((20,20,3),dtype=np.uint8)) if self.reads==1 else (False,None)
        def release(self):
            self.released = True
    backend = FakeCapture()
    reader = CameraReader(lambda: backend)
    reader.worker.join(timeout=2)
    record("capture failure published and handle released", backend.released and reader.next()[2] is None)
    save(STAGE/"state_machine_checks.json", cases)
    return cases


def replay(config):
    """Use locked val images plus previously documented failures as offline camera-input stand-ins."""
    runtime = Runtime(config)
    out = PRIVATE / "replay"
    out.mkdir(parents=True, exist_ok=True)
    status = load(STAGE.parent / "stage04" / "val_reject_metrics.json")
    examples = {}
    for row in status["samples"]:
        if row["joint_correct"] and row["expected"] not in examples:
            examples[row["expected"]] = row["id"]
    frozen = load(STAGE.parent / "stage04" / "data_manifest.json")
    by_id = {r["id"]: r for r in frozen["samples"]}
    ids = [*examples.values(), "room_office", "U_A_hgr2B_id17_1", "V_A_hgr2B_id17_1"]
    results = {}
    hands = {}
    for key in ids:
        row = by_id[key]
        with Image.open(DATA / row["image"]) as source:
            raw = source.convert("RGB")
        for mode in ("stored", "mirror"):
            frame = ImageOps.mirror(raw) if mode == "mirror" else raw
            t0 = perf_counter()
            masks, slots, label, tip, state = runtime.infer(frame)
            result = {"label": label, "tip": tip, "state": state, "slots": slots,
                      "ms": (perf_counter()-t0)*1000, "dimensions": frame.size}
            results[f"{key}_{mode}"] = result
            frame.save(out/f"{key}_{mode}_rgb.png")
            display = frame
            for j, (_, _, mask) in enumerate(masks):
                assert mask.size == frame.size
                mask.save(out/f"{key}_{mode}_mask_{j}.png")
                display = overlay(display,mask)
            if tip:
                x,y = tip[0]*(frame.width-1),tip[1]*(frame.height-1)
                ImageDraw.Draw(display).ellipse((x-4,y-4,x+4,y+4),outline="yellow",width=2)
            display.save(out/f"{key}_{mode}_overlay.png")
            if key in examples.values() and mode == "stored":
                shown, mirrored, pointer = for_display(frame,masks,tip,config["mirror"])
                for _,_,mask in mirrored:
                    assert mask.size == shown.size
                    shown = overlay(shown,mask)
                shown.save(out/f"{key}_live_display.png")
                hands[next(k for k,v in examples.items() if v==key)] = (label,pointer)
    control = Controller(config)
    actions = {}
    for i, pose in enumerate(("one","fist","peace","palm")):
        label, tip = hands[pose]
        actions[pose] = feed(control,label,i*.4,tip=tip)
    save(STAGE/"offline_replay.json", {"source":"stored public images, no live camera", "results":results,
                                     "sequence_actions":actions, "weight_sha256":config["weight_sha256"]})
    print("Replayed", len(results), "image inputs:", {k:[event[1] for event in v] for k,v in actions.items()})


def report(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    meta = rows[0]
    frames = [r for r in rows if r["type"] == "frame"]
    begins = {r["segment"]:r["t"] for r in rows if r["type"]=="segment_start"}
    ends = {r["segment"]:r["t"] for r in rows if r["type"]=="segment_end"}
    result = []
    for name, label, wanted, minimum in meta.get("plan", PLAN):
        samples = [r for r in frames if r["segment"] == name]
        seconds = ends.get(name, 0) - begins.get(name, 0)
        intents = [a["kind"] for r in samples for a in r["actions"]]
        captured = [a for r in samples for a in r["actions"] if a["sent"]]
        counted = [a["kind"] for a in captured] if meta["mode"] == "real" else intents
        allowed = {"move", "click"} if wanted == "click" else {wanted} if wanted else set()
        wrong = [kind for kind in counted if kind not in allowed]
        missed = bool(wanted and counted.count(wanted) < (2 if wanted.startswith("scroll") else 1))
        extra_clicks = max(0,counted.count("click")-1)
        movements = [a["value"][0] for r in samples for a in r["actions"] if a["kind"]=="move"]
        motion_ok = (wanted != "move" or
                     (len(movements)>1 and max(movements)-min(movements)>=.08
                      and any(b>a+.002 for a,b in zip(movements,movements[1:]))
                      and any(a>b+.002 for a,b in zip(movements,movements[1:]))))
        release = name in ("stop","release")
        stable_stop = not release or not any(
            r["actions"] and r["t"] >= begins.get(name, 0) + .25 for r in samples)
        # Ignore the first 250 ms of release only for the stopped-within-window metric.
        passed = (seconds>=minimum and bool(samples) and not wrong and not missed and
                  not extra_clicks and motion_ok and stable_stop)
        result.append({"segment":name, "expected":wanted, "seconds":seconds, "frames":len(samples),
                       "prediction_counts":dict(Counter(r["label"] or r["state"] for r in samples)),
                       "states":dict(Counter(r["state"] for r in samples)), "intents":dict(Counter(intents)),
                       "sent":dict(Counter(a["kind"] for a in captured)), "missed":missed,
                       "unexpected_actions":dict(Counter(wrong)), "extra_clicks":extra_clicks,
                       "bidirectional_move":motion_ok, "release_stopped":stable_stop, "passed":passed})
    ms = [r["latency_ms"] for r in frames]
    duration = frames[-1]["t"] - frames[0]["t"] if len(frames)>1 else 0
    latency = {"frame_count":len(frames), "fps":(len(frames)-1)/duration if duration else None,
               "median_ms":float(np.median(ms)) if ms else None,
               "p95_ms":float(np.percentile(ms,95)) if ms else None}
    paused_at = next((r["t"] for r in rows if r["type"]=="pause" and r["paused"]),None)
    stop_ok = False
    if paused_at is not None:
        resume_at = next((r["t"] for r in rows if r["type"]=="pause" and not r["paused"] and r["t"]>paused_at),float("inf"))
        stopped = [f for f in frames if paused_at <= f["t"] < resume_at]
        stop_ok = bool(stopped) and not any(a["sent"] for f in stopped for a in f["actions"])
    passed = (all(r["passed"] for r in result) and rows[-1]["type"]=="close" and
              not any(row["type"] in ("error","camera_disconnect") for row in rows) and
              (stop_ok if meta["mode"]=="real" else paused_at is None and not any(r["sent"] for r in result)))
    output = {"metadata":meta,"segments":result,"latency":latency,"emergency_pause_confirmed":stop_ok,"passed":passed}
    save(path.with_name("report.json"),output)
    print(path.parent.name, meta["mode"], "passed", passed, latency)
    return output


def approve(debug, independent):
    for path in (debug, independent):
        if path.resolve().parent.parent != (PRIVATE/"sessions").resolve() or path.name!="events.jsonl":
            raise ValueError("Use an actual local camera session events.jsonl.")
    assert debug.resolve() != independent.resolve()
    before, after = report(debug), report(independent)
    a,b = before["metadata"], after["metadata"]
    assert (a["source"] == b["source"] == "camera" and a["mode"] == "debug" and b["mode"] == "verify"
            and a["begun_at"] < b["begun_at"] and b["config_hash"] == digest(CONFIG)
            and b["code_hashes"] == source_hashes() and b.get("plan") == [list(row) for row in PLAN]
            and after["passed"]), "Independent camera verification incomplete"
    save(PRIVATE/"camera_approval.json", {"passed":True,"config_hash":digest(CONFIG),"code_hashes":source_hashes(),
         "log_sha256":{path.parent.name:digest(path) for path in (debug,independent)}})
    print("Independent preview passed. Real-mode sandbox still requires explicit Enable real mouse.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(dest="command", required=True)
    cmd.add_parser("tests")
    cmd.add_parser("replay")
    cmd.add_parser("report").add_argument("log",type=Path)
    gate = cmd.add_parser("approve")
    gate.add_argument("debug",type=Path)
    gate.add_argument("independent",type=Path)
    args = cli.parse_args()
    if args.command == "tests":
        print(len(tests(load(CONFIG))), "controller checks passed")
    elif args.command == "replay":
        replay(load(CONFIG))
    elif args.command == "report":
        report(args.log)
    else:
        approve(args.debug,args.independent)


if __name__ == "__main__":
    main()
