"""Local polygon annotation and explicit human review."""

import argparse
import tkinter as tk
from datetime import datetime
from tkinter import messagebox, ttk

from PIL import Image, ImageDraw, ImageTk

from stage02_data import CATEGORIES, DATA, digest, load, overlay, save


class ReviewApp:
    def __init__(self, window, rows):
        self.window = window
        self.rows = rows
        self.index = 0
        self.vertices = []
        self.label = tk.StringVar()
        self.reviewer = tk.StringVar()
        self.count = tk.StringVar(value="?")
        self.reason = tk.StringVar()
        self.header = tk.StringVar()
        self.confirm = tk.BooleanVar()
        self.original_only = tk.BooleanVar()
        window.title("Stage 02 | 本地标注与人工复核")
        ttk.Label(window, textvariable=self.header).pack()
        self.canvas = tk.Canvas(window, width=960, height=620, background="#222222")
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.point)
        self.canvas.bind("<Button-3>", lambda event: self.undo_point())
        fields = ttk.Frame(window)
        fields.pack()
        for column, (title, variable, values) in enumerate([
            ("类别", self.label, (*CATEGORIES, "empty", "hard", "transition")),
            ("可见手数", self.count, ("?", "0", "1", "2+")),
            ("复核者代号", self.reviewer, None),
            ("排除 / 返修原因", self.reason, None),
        ]):
            ttk.Label(fields, text=title).grid(row=0, column=column)
            control = (ttk.Combobox(fields, values=values, textvariable=variable, state="readonly", width=13)
                       if values else ttk.Entry(fields, textvariable=variable, width=24))
            control.grid(row=1, column=column, padx=4)
        checks = ttk.Frame(window)
        checks.pack()
        ttk.Checkbutton(checks, text="只看原图", variable=self.original_only, command=self.render).pack(side="left")
        ttk.Checkbutton(checks, text="已核对类别、手数、指尖、指缝、腕界及遮挡",
                        variable=self.confirm).pack(side="left")
        bar = ttk.Frame(window)
        bar.pack(pady=5)
        for title, command in [
            ("上一张", lambda: self.move(-1)), ("下一张", lambda: self.move(1)),
            ("填充多边形", lambda: self.commit(255)), ("擦除多边形", lambda: self.commit(0)),
            ("撤销顶点", self.undo_point), ("清空掩码", self.clear),
            ("保存草稿", lambda: self.record("pending")), ("批准", lambda: self.record("approved")),
            ("返修", lambda: self.record("repair")), ("排除", lambda: self.record("excluded")),
        ]:
            ttk.Button(bar, text=title, command=command).pack(side="left", padx=2)
        self.open_row()

    def open_row(self):
        self.row = self.rows[self.index]
        self.review_path = DATA / "reviews" / f'{self.row["id"]}.json'
        self.mask_path = DATA / "masks" / f'{self.row["id"]}.png'
        prior = load(self.review_path) if self.review_path.is_file() else {}
        self.annotation_source = prior.get("annotation_source") or (
            "auto_unreviewed" if self.row.get("proposal") else "manual")
        with Image.open(DATA / self.row["image"]) as original:
            self.image = original.convert("RGB")
        if self.mask_path.is_file():
            with Image.open(self.mask_path) as mask:
                self.mask = mask.convert("L")
        elif self.row.get("proposal"):
            with Image.open(DATA / self.row["proposal"]) as mask:
                self.mask = mask.convert("L")
        else:
            self.mask = Image.new("L", self.image.size)
        self.label.set(prior.get("label", self.row["label"]))
        self.count.set(str(prior.get("hand_count", "?")))
        self.reason.set(prior.get("reason", ""))
        self.confirm.set(False)
        self.vertices = []
        self.dirty = False
        self.header.set(f'{self.index + 1}/{len(self.rows)} | {self.row["id"]} | {prior.get("status", "pending")} | 左键加点，右键撤点')
        if prior.get("assistant_note"):
            self.header.set(f'{self.header.get()} | 助手：{prior["assistant_note"]}')
        self.render()

    def render(self):
        visual = self.image if self.original_only.get() else overlay(self.image, self.mask)
        width, height = visual.size
        scale = min(960 / width, 620 / height)
        size = (int(width * scale), int(height * scale))
        self.factor_x, self.factor_y = size[0] / width, size[1] / height
        self.photo = ImageTk.PhotoImage(visual.resize(size))
        self.canvas.delete("all")
        self.canvas.create_image((0, 0), image=self.photo, anchor="nw")
        points = [(x * self.factor_x, y * self.factor_y) for x, y in self.vertices]
        if len(points) > 1:
            self.canvas.create_line(*points, fill="yellow", width=2)
        for x, y in points:
            self.canvas.create_oval(x-2, y-2, x+2, y+2, fill="yellow")

    def point(self, event):
        x, y = int(event.x / self.factor_x), int(event.y / self.factor_y)
        if 0 <= x < self.image.width and 0 <= y < self.image.height:
            self.vertices.append((x, y))
            self.render()

    def undo_point(self):
        if self.vertices:
            self.vertices.pop()
            self.render()

    def commit(self, color):
        if len(self.vertices) >= 3:
            ImageDraw.Draw(self.mask).polygon(self.vertices, fill=color)
            self.vertices.clear()
            self.confirm.set(False)
            self.dirty = True
            self.render()

    def clear(self):
        self.mask = Image.new("L", self.image.size)
        self.vertices.clear()
        self.confirm.set(False)
        self.dirty = True
        self.render()

    def move(self, direction):
        target = self.index + direction
        if 0 <= target < len(self.rows):
            if (self.dirty or self.vertices) and not messagebox.askyesno("标注", "有未保存修改，仍要翻页？"):
                return
            self.index = target
            self.open_row()

    def record(self, status):
        label = self.label.get()
        count = self.count.get()
        reviewer = self.reviewer.get().strip()
        reason = self.reason.get().strip()
        if self.vertices:
            messagebox.showwarning("标注", "请先填充、擦除或撤销当前多边形。")
            return
        if status in ("repair", "excluded") and not reason:
            messagebox.showwarning("标注", "请填写原因。")
            return
        if status == "approved":
            if (not reviewer or reviewer == "assistant_visual" or not self.confirm.get() or count != ("0" if label == "empty" else "1")
                    or (label in CATEGORIES and set(self.mask.getdata()) != {0, 255})):
                messagebox.showwarning("复核", "请确认手数、类别和轮廓，填写复核者。正类需要有效掩码。")
                return
        record = {"label": label, "hand_count": int(count) if count in ("0", "1") else count,
                  "status": status, "reason": reason, "reviewer": reviewer,
                  "reviewed_at": datetime.now().astimezone().isoformat(), "annotation_source": ""}
        # Invalidate previous approval before changing any approved mask.
        save(self.review_path, {**record, "status": "pending"})
        if label in CATEGORIES and self.mask.getbbox():
            self.mask_path.parent.mkdir(parents=True, exist_ok=True)
            self.mask.save(self.mask_path)
            picture_path = DATA / "overlays" / self.mask_path.name
            picture_path.parent.mkdir(parents=True, exist_ok=True)
            overlay(self.image, self.mask).save(picture_path)
            origin = ("auto_reviewed" if status == "approved" else "auto_unreviewed"
                      ) if self.annotation_source.startswith("auto_") else "manual"
            if self.annotation_source.startswith("assistant_visual_wrist_"):
                origin = "auto_reviewed" if status == "approved" else "auto_unreviewed"
            elif self.annotation_source.startswith("assistant_"):
                origin = "assistant_trace_human_reviewed" if status == "approved" else "assistant_visual_trace"
            record.update(annotation_source=origin, mask_sha256=digest(self.mask_path))
        else:
            self.mask_path.unlink(missing_ok=True)
            (DATA / "overlays" / self.mask_path.name).unlink(missing_ok=True)
        save(self.review_path, record)
        self.dirty = False
        self.header.set(f'{self.index + 1}/{len(self.rows)} | {self.row["id"]} | 已保存 {status}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session")
    parser.add_argument("--split", choices=("train", "val", "test"))
    parser.add_argument("--pending-only", action="store_true")
    parser.add_argument("--ui-check", action="store_true", help="Display one candidate and close without writing.")
    args = parser.parse_args()
    source = DATA / "candidates.json"
    rows = load(source) if source.is_file() else []
    if args.session:
        rows = [row for row in rows if row["session"] == args.session]
    if args.split:
        from stage02_data import EVIDENCE

        config = load(EVIDENCE / "splits.json")
        rows = [row for row in rows if
                config["groups"].get(row.get("split_group") or row[config["mode"]]) == args.split]
    if args.pending_only:
        rows = [row for row in rows if not (path := DATA / "reviews" / f'{row["id"]}.json').is_file()
                or load(path)["status"] in ("pending", "repair")]
    if not rows:
        print("No matching candidates. Record and run stage02_data.py extract first.")
        return
    window = tk.Tk()
    ReviewApp(window, rows)
    if args.ui_check:
        window.after(200, window.destroy)
    window.mainloop()
    if args.ui_check:
        print(f"Review UI read image and mask proposal for {rows[0]['id']}; nothing written")


if __name__ == "__main__":
    main()
