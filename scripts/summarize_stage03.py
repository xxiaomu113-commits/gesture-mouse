"""Archive pilot metrics and create private prediction/target comparison sheets."""
import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

from stage02_data import CATEGORIES, EVIDENCE, digest, load, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=("pilot", "extended"))
    args = parser.parse_args()
    stage = EVIDENCE.parent / "stage03"
    private = stage / "private"
    directory = private / args.run
    predictions = private / ("reloaded_val" if args.run == "pilot" else "extended_reloaded")
    results = load(predictions / "predictions.json")["results"]
    selected = []
    for kind in CATEGORIES:
        bucket = [row for row in results if row["expected"] == kind]
        if bucket:
            selected.append(max(bucket, key=lambda row: (row["success"], bool(row["instances"]),
                max((item["iou"] for item in row["instances"]), default=0))))
    failures = [row for row in results if row["success"] is False]
    for category in ("empty", "hard"):
        row = next((r for r in failures if r["expected"] == category), None)
        if row:
            selected.append(row)
    missed = next((r for r in failures if r["expected"] in CATEGORIES and not r["instances"]), None)
    if missed and missed not in selected:
        selected.append(missed)
    sheet = Image.new("RGB", (1280, 310 * ((len(selected) + 3) // 4)), "#18212a")
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(selected):
        x, y = i % 4 * 320, i // 4 * 310
        guesses = ", ".join(f"{item['label']} {item['confidence']:.2f}" for item in row["instances"])
        draw.text((x + 6, y + 3), row["sample_id"], fill="white")
        draw.text((x + 6, y + 20), f"{row['expected']} > {guesses or 'none'}", fill="white")
        for j, filename in enumerate(("ground_truth.png", "prediction.png")):
            path = predictions / row["sample_id"] / filename
            if not path.exists():
                path = path.with_name("original.png")
            with Image.open(path) as image:
                img = image.convert("RGB")
                img.thumbnail((153, 244))
                sheet.paste(img, (x + 6 + j * 155, y + 46))
        draw.text((x + 6, y + 290), "Target / original       Prediction", fill="white")
    sheet.save(private / f"{args.run}_predictions.png")
    for name in ("metrics.csv", "baseline.json", "best_metrics.json", "run_config.json"):
        shutil.copyfile(directory / name, stage / f"{args.run}_{name}")
    last = list(csv.DictReader((directory / "metrics.csv").open(encoding="utf-8")))[-1]
    save(stage / f"{args.run}_summary.json", {
        "completed_epochs": int(last["epoch"]), "best": load(directory / "best_metrics.json"),
        "last_epoch": last, "checkpoint_sha256": digest(directory / "best.pt"),
        "validation_prediction_labels": dict(Counter(item["label"] for row in results for item in row["instances"])),
        "validation_hard_false_positives": sum(r["expected"] == "hard" and not r["success"] for r in results),
        "validation_hard_images": sum(r["expected"] == "hard" for r in results),
        "illustrated_samples": [r["sample_id"] for r in selected],
        "failures": failures,
    })
    print(args.run, "illustrated", len(selected), "failures", len(failures))


if __name__ == "__main__":
    main()
