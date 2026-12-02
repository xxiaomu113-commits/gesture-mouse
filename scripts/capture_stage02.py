"""Explicitly start webcam preview and save original frames only while recording."""

import argparse
import json
import re
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk
from uuid import uuid4

from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
LABELS = ("one", "fist", "peace", "palm", "empty", "hard", "transition")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--ui-check", action="store_true", help="Build and close UI without opening camera.")
    args = parser.parse_args()
    import cv2

    window = tk.Tk()
    window.title("Stage 02 | 手势采集")
    form = ttk.Frame(window, padding=12)
    form.pack(fill="x")
    entries = {}
    for row, (key, title, initial) in enumerate([
        ("session", "独立场次（S01–S05）", "S01"),
        ("participant", "参与者代号", "P01"),
        ("conditions", "背景 / 距离 / 光线 / 角度", ""),
    ]):
        ttk.Label(form, text=title).grid(row=row, column=0, sticky="w")
        variable = tk.StringVar(value=initial)
        entries[key] = variable
        ttk.Entry(form, textvariable=variable, width=55).grid(row=row, column=1, sticky="ew")
    label = tk.StringVar(value="one")
    ttk.Label(form, text="片段类别").grid(row=3, column=0, sticky="w")
    ttk.Combobox(form, textvariable=label, values=LABELS, state="readonly").grid(row=3, column=1, sticky="w")
    consent = tk.BooleanVar()
    ttk.Checkbutton(form, text="画面仅含本人或已明确同意的参与者", variable=consent).grid(row=4, columnspan=2, sticky="w")
    status = tk.StringVar(value="摄像头关闭")
    display = ttk.Label(window)
    bar = ttk.Frame(window, padding=8)
    bar.pack()
    ttk.Label(window, textvariable=status).pack()
    display.pack()
    camera = None
    clip = None
    frame_index = 0
    count = 0
    next_save = 0.0
    record_from = 0.0
    log = None
    timer = None

    def preview():
        nonlocal camera
        if camera is not None or not consent.get():
            if camera is None:
                messagebox.showwarning("采集", "请先确认参与者同意。")
            return
        camera = cv2.VideoCapture(args.device, cv2.CAP_DSHOW)
        if not camera.isOpened():
            camera.release()
            camera = None
            messagebox.showerror("摄像头", "打开失败。请关闭其他摄像头程序并重试。")
            return
        status.set("预览中，未保存画面")
        tick()

    def stop():
        nonlocal clip, log
        if log is not None:
            log.close()
            log = None
        if clip is not None:
            clip = None
            status.set(f"录制已停止，保存 {count} 张原始帧。")

    def start():
        nonlocal clip, count, log, next_save, record_from
        if clip is not None:
            return
        values = {key: variable.get().strip() for key, variable in entries.items()}
        if (camera is None or not consent.get() or not values["conditions"]
                or not all(re.fullmatch(r"[A-Za-z0-9_-]{1,30}", values[key]) for key in ("session", "participant"))):
            messagebox.showwarning("采集", "请确认同意、开启预览、填写条件并使用字母数字场次/人员代号。")
            return
        clip_id = f'{values["session"]}_{label.get()}_{uuid4().hex[:10]}'
        directory = RAW / values["session"] / clip_id
        directory.mkdir(parents=True)
        clip = {**values, "label": label.get(), "clip_id": clip_id, "consent": True,
                "device": args.device, "source_interval_seconds": 0.35,
                "start_local": datetime.now().astimezone().isoformat()}
        (directory / "clip.json").write_text(json.dumps(clip, ensure_ascii=False, indent=2), encoding="utf-8")
        log = (directory / "frames.jsonl").open("x", encoding="utf-8")
        count = 0
        record_from = next_save = time.monotonic() + 2
        status.set(f'{clip_id} | 2 秒后保存，请摆好姿势')

    def tick():
        nonlocal frame_index, next_save, count, timer
        timer = None
        if camera is None:
            return
        if not consent.get():
            close_camera()
            return
        ok, frame = camera.read()
        if ok:
            frame_index += 1
            rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            now = time.monotonic()
            if clip is not None and now >= next_save:
                name = f"frame_{frame_index:08d}.png"
                directory = RAW / clip["session"] / clip["clip_id"]
                try:
                    rgb.save(directory / name)
                    log.write(json.dumps({"file": name, "frame": frame_index,
                                          "seconds": round(now - record_from, 3),
                                          "captured_local": datetime.now().astimezone().isoformat()}) + "\n")
                    log.flush()
                except OSError as error:
                    stop()
                    messagebox.showerror("保存失败", str(error))
                else:
                    count += 1
                    next_save = now + 0.35
                    status.set(f'{clip["label"]} | 正在保存 {count} 张 | 可按停止')
            rgb.thumbnail((800, 520))
            display.image = ImageTk.PhotoImage(rgb)
            display.configure(image=display.image)
        else:
            stop()
            status.set("读取失败，未保存该帧。")
        timer = window.after(30, tick)

    def close_camera():
        nonlocal camera, timer
        stop()
        if timer is not None:
            window.after_cancel(timer)
            timer = None
        if camera is not None:
            camera.release()
            camera = None
        display.configure(image="")
        display.image = None
        status.set("摄像头关闭")

    for title, action in [("开启预览", preview), ("开始录制", start), ("停止录制", stop), ("关闭摄像头", close_camera)]:
        ttk.Button(bar, text=title, command=action).pack(side="left", padx=4)
    window.protocol("WM_DELETE_WINDOW", lambda: (close_camera(), window.destroy()))
    if args.ui_check:
        window.after(200, window.destroy)
    window.mainloop()
    if args.ui_check:
        print(f"Capture UI initialized with OpenCV {cv2.__version__}; camera unopened")


if __name__ == "__main__":
    main()
