"""Capture nine seconds by consent or replay RGB through the desktop recognizer."""
import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import inspect
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4
from zipfile import ZipFile

from PIL import Image, ImageOps

from stage02_data import ROOT, digest, overlay, save


DIRECTORY = ROOT / "artifacts/stage05/private/three_pose_diagnostic"
POSES = (("spread_three", "食指、中指、无名指分开，拇指和小指收起"),
         ("peace", "改做 V 字：只伸食指和中指并分开"),
         ("palm", "改做张掌：五指分开"))
SECONDS_PER_POSE = 3


def workspace_hashes():
    import camera_hand_guard
    import desktop_gestures
    import live_gesture

    return {Path(module.__file__).name: {"file": module.__file__, "sha256": digest(Path(module.__file__))}
            for module in (live_gesture, desktop_gestures, camera_hand_guard)}


def capture(config, config_path):
    import cv2
    import tkinter as tk
    from tkinter import ttk
    from PIL import ImageTk

    root = tk.Tk()
    root.title("Desktop | 三指只读诊断")
    info = tk.StringVar(value="准备好后点击开始。在常用距离做三指 → V 字 → 张掌。无需按 F9。")
    ttk.Label(root, textvariable=info, padding=12).pack()
    preview = ttk.Label(root)
    preview.pack()
    camera = archive = destination = None
    frames = []
    started = None
    failures = 0

    def close(reason):
        nonlocal camera, archive
        if camera is not None:
            camera.release()
            camera = None
        if archive is not None:
            archive.close()
            archive = None
            save(destination / "frames.json", frames)
            save(destination / "capture.json", {"end": reason, "frames": len(frames), "failed_reads": failures,
                                                 "source": workspace_hashes(), "config": str(config_path),
                                                 "mouse_events_sent": 0, "mirrored_preview_only": True})
            print(f"Saved {len(frames)} RGB frames: {destination}", flush=True)
        root.destroy()

    def tick():
        nonlocal failures
        elapsed = perf_counter() - started
        if elapsed >= 1 + SECONDS_PER_POSE * len(POSES):
            close("completed")
            return
        index = int((elapsed - 1) // SECONDS_PER_POSE)
        pose, prompt = POSES[index] if index >= 0 else (None, "请把一只手放在常用距离，准备三指")
        remaining = 1 + index * SECONDS_PER_POSE + SECONDS_PER_POSE - elapsed
        info.set(f"{max(0, index + 1)}/3 · {prompt}   {remaining:.1f}s · 仅记录画面")
        ok, bgr = camera.read()
        captured_at = perf_counter() - started
        if ok:
            rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            member = f"{len(frames):04}.png"
            with BytesIO() as encoded:
                rgb.save(encoded, format="PNG", compress_level=1)
                archive.writestr(member, encoded.getvalue())
            frames.append({"member": member, "seconds": captured_at, "prompt": pose, "size": rgb.size})
            shown = ImageOps.mirror(rgb) if config.get("mirror", True) else rgb.copy()
            shown.thumbnail((720, 540))
            preview.photo = ImageTk.PhotoImage(shown)
            preview.configure(image=preview.photo)
        else:
            failures += 1
        root.after(55, tick)

    def start():
        nonlocal camera, archive, destination, started
        camera = cv2.VideoCapture(config["camera"], cv2.CAP_DSHOW)
        if not camera.isOpened():
            camera.release()
            camera = None
            info.set("未能打开摄像头。关闭占用摄像头的程序后可以重试。")
            return
        button.configure(state="disabled")
        destination = DIRECTORY / "sessions" / f"{datetime.now():%Y%m%dT%H%M%S}_{uuid4().hex[:8]}"
        destination.mkdir(parents=True)
        archive = ZipFile(destination / "rgb.zip", "w")
        started = perf_counter()
        tick()

    button = ttk.Button(root, text="开始只读诊断", command=start)
    button.pack(pady=10)
    root.protocol("WM_DELETE_WINDOW", lambda: close("closed_by_user"))
    root.mainloop()


def replay(rows, default_archive, output, config_path):
    from desktop_gestures import DesktopController
    from live_gesture import Runtime
    from stage02_data import load

    config = load(config_path)
    runtime = Runtime(config, desktop=True)
    trace_supported = "trace_three" in inspect.signature(runtime.infer).parameters
    output.mkdir(parents=True, exist_ok=True)
    controller = DesktopController(config)
    records = []
    with ExitStack() as stack:
        archives = {}
        for i, row in enumerate(rows):
            path = row.get("archive", default_archive)
            if path not in archives:
                archives[path] = stack.enter_context(ZipFile(path))
            with Image.open(BytesIO(archives[path].read(row["member"]))) as original:
                original = original.convert("RGB")
            if "max_size" in row:
                original.thumbnail(tuple(row["max_size"]))
            args = {"trace_three": True} if trace_supported else {}
            masks, _, label, tip, state = runtime.infer(original, **args)
            evidence = runtime.raw_evidence
            actions = []
            if "seconds" in row:
                actions = [a.kind for a in controller.step(row["seconds"], label, tip,
                           track=evidence.get("track"), state=state, geometry=evidence.get("index_geometry"))]
            records.append({**row, "size": original.size, "label": label, "state": state,
                            "recognition": evidence.get("spread_three"), "simulated_actions": actions,
                            "track": evidence.get("track"),
                            "hold_confirmed": controller.holding_left, "action_reason": controller.pointer_reason,
                            "rgb_sha256": sha256(original.tobytes()).hexdigest()})
            for j, raw in enumerate(getattr(runtime, "three_raw_masks", None) or ()):
                raw.save(output / f"{i:04}_{j}_raw.png")
                overlay(original, raw).save(output / f"{i:04}_{j}_raw_overlay.jpg")
            if masks:
                for j, (_, _, mask) in enumerate(masks):
                    assert original.size == mask.size
                    mask.save(output / f"{i:04}_{j}_mask.png")
                    overlay(original, mask).save(output / f"{i:04}_{j}_overlay.jpg")
    save(output / "frames.json", records)
    counts = Counter((r.get("label_expected", r.get("prompt")), r["label"], r["state"]) for r in records)
    summary = {"source": workspace_hashes(), "config_sha256": digest(config_path), "frames": len(records),
               "counts": [{"expected_or_prompt": k[0], "label": k[1], "state": k[2], "frames": n}
                          for k, n in counts.items()], "mouse_events_sent": 0}
    save(output / "summary.json", summary)
    print(output / "summary.json")


def main():
    from live_gesture import DESKTOP_CONFIG

    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--session", type=Path, help="Directory printed by the read-only capture")
    inputs.add_argument("--manifest", type=Path, help="JSON rows containing ZIP archive and image member")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DESKTOP_CONFIG)
    args = parser.parse_args()
    manifest = args.manifest or args.session / "frames.json"
    replay(json.loads(manifest.read_text(encoding="utf-8")), args.session / "rgb.zip" if args.session else None,
           args.output, args.config)


if __name__ == "__main__":
    main()
