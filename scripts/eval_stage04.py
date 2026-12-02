"""Lock model choices on validation, then evaluate frozen test data in a separate process."""
import argparse
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
import torch

from freeze_stage04 import FROZEN, STAGE, verify
from gesture_model import GestureInstances, LABELS
from predict_gesture import predict
from stage02_data import CATEGORIES, DATA, decode_mask, digest, load, overlay, save

LOCK = STAGE / "evaluation_lock.json"
NAMES = tuple(CATEGORIES)
NONE = "miss_or_no_match"


def code_hashes():
    return {name: digest(Path(__file__).with_name(name))
            for name in ("eval_stage04.py", "gesture_model.py", "predict_gesture.py", "train_stage04.py")}


def lock():
    if LOCK.is_file():
        raise ValueError("A validation lock already exists. Keeping that preregistered selection.")
    config = load(STAGE / "config.json")
    selections = {name: load(STAGE / f"{name}_selection.json") for name in ("baseline", "reject")}
    for sel in selections.values():
        assert digest(STAGE / sel["weight"]) == sel["sha256"]
        assert sel["data_sha256"] == digest(STAGE / "data_manifest.json")
        assert sel["config_sha256"] == digest(STAGE / "config.json")
    floor = math.ceil(config["recall_fraction"] * max(s["highest_validation_match"] for s in selections.values()))
    eligible = [name for name, s in selections.items() if s["chosen"]["correct_iou50"] >= floor]
    if not eligible:
        eligible = ["baseline", "reject"]
    def rank(name):
        row = selections[name]["chosen"]
        return row["empty_fp"] + row["hard_fp"], -row["correct_iou50"], -row["mean_iou"], name
    winner = min(eligible, key=rank)
    save(LOCK, {"locked_at": datetime.now().astimezone().isoformat(),
                "candidate": winner, "global_recall_floor": floor, "eligible_variants": eligible,
                "selection_rule": "global validation recall floor, then fewer validation triggers, more correct+IoU50, better mask IoU",
                "models": selections, "config_sha256": digest(STAGE / "config.json"),
                "data_sha256": digest(STAGE / "data_manifest.json"), "source_sha256": code_hashes(),
                "evaluation": {"coordinate_space": "original image", "boundary_tolerance_px": config["boundary_tolerance_px"],
                               "boundary_metric": "inner 8-neighbor contour; Chebyshev pixel tolerance",
                               "matching": "one labelled hand maximum; highest IoU above 0, independent of class; lower slot ties",
                               "miss_metrics": "zero IoU/Dice/BF1; unmatched or wrong-class outputs count as FP",
                               "joint": "class correct and IoU >= .5; denominator all positive images",
                               "negative": "any emitted nonempty target-class mask is a trigger",
                               "latency": "decoded RGB -> preprocessing, CUDA forward, thresholds, original-size binary masks; sync, 20 warmup + 100 timed"}},
         )
    print("Locked candidate using validation only:", winner, "global recall floor", floor)


def mask_shape(mask, operation, radius):
    image = Image.fromarray(mask.astype(np.uint8) * 255)
    filt = ImageFilter.MinFilter if operation == "erode" else ImageFilter.MaxFilter
    padded = ImageOps.expand(image, border=radius, fill=0)
    return np.asarray(padded.filter(filt(2 * radius + 1)).crop(
        (radius, radius, radius+image.width, radius+image.height))) > 0


def geometry(target, estimate, tolerance):
    target, estimate = np.asarray(target) > 0, np.asarray(estimate) > 0
    inter = int((target & estimate).sum())
    ta, ea = int(target.sum()), int(estimate.sum())
    union = ta + ea - inter
    edge_a = target & ~mask_shape(target, "erode", 1)
    edge_b = estimate & ~mask_shape(estimate, "erode", 1)
    precision = (edge_b & mask_shape(edge_a, "dilate", tolerance)).sum() / max(1, edge_b.sum())
    recall = (edge_a & mask_shape(edge_b, "dilate", tolerance)).sum() / max(1, edge_a.sum())
    return {"iou": inter / union, "dice": 2 * inter / (ta + ea),
            "boundary_f1": float(2*precision*recall/(precision+recall)) if precision+recall else 0.0}


def score_rows(rows):
    truth_names = (*NAMES, "empty", "hard")
    confusion = {truth: dict.fromkeys((*NAMES, NONE), 0) for truth in truth_names}
    predicted_count, true_count, correct_count = Counter(), Counter(), Counter()
    positive = [row for row in rows if row["expected"] in NAMES]
    for row in rows:
        truth = row["expected"]
        confusion[truth][row["confusion_prediction"]] += 1
        predicted_count.update(item["class"] for item in row["instances"])
        if truth in NAMES:
            true_count[truth] += 1
            correct_count[truth] += row["confusion_prediction"] == truth
    ratio = lambda n, d: n / d if d else 0.0
    per_class = {}
    for kind in NAMES:
        tp = correct_count[kind]
        p, r = ratio(tp, predicted_count[kind]), ratio(tp, true_count[kind])
        per_class[kind] = {"samples": true_count[kind], "predictions": predicted_count[kind], "tp": tp,
                           "fp": predicted_count[kind]-tp, "fn": true_count[kind]-tp,
                           "precision": p, "recall": r, "f1": ratio(2*p*r, p+r)}
    n = len(positive)
    negative = {}
    for kind in ("empty", "hard"):
        examples = [row for row in rows if row["expected"] == kind]
        fp = sum(bool(row["instances"]) for row in examples)
        negative[kind] = {"false_triggers": fp, "images": len(examples), "rate": ratio(fp, len(examples))}
    return {"classes": per_class, "confusion": confusion, "positive_images": n,
            "class_correct": sum(correct_count.values()),
            "class_and_iou50": sum(row["joint_correct"] for row in positive),
            "miss_no_match": sum(row["confusion_prediction"] == NONE for row in positive),
            **{f"mean_{k}": ratio(sum(row[k] for row in positive), n) for k in ("iou", "dice", "boundary_f1")},
            "negative": negative}


def source_rows(split):
    coco = load(FROZEN / f"{split}.json")
    ann = {a["image_id"]: a for a in coco["annotations"]}
    rows = [{"id": r["sample_id"], "image": r["file_name"], "annotation": ann.get(r["id"])} for r in coco["images"]]
    rows.extend({"id": r["id"], "image": r["image"], "hard": True}
                for r in load(FROZEN / "rejection.json") if r["split"] == split)
    return rows


def check_sample(row, model, device, choice, target_dir, tolerance, size):
    source = DATA / row["image"]
    with Image.open(source) as raw:
        image = raw.convert("RGB")
    found = predict(model, image, size, device, choice["score"], choice["mask"])
    annotation = row.get("annotation")
    expected = LABELS[annotation["category_id"]] if annotation else "hard" if row.get("hard") else "empty"
    truth = decode_mask(annotation["segmentation"]) if annotation else None
    result_dir = target_dir / row["id"]
    result_dir.mkdir(parents=True, exist_ok=True)
    image.save(result_dir / "original.png")
    if truth is not None:
        assert truth.size == image.size
        truth.save(result_dir / "target_mask.png")
        overlay(image, truth).save(result_dir / "target_overlay.png")
    instances = []
    displayed = image
    for index, (kind, confidence, mask) in enumerate(found):
        assert mask.size == image.size and mask.getbbox()
        filename = f"prediction_mask_{index}.png"
        mask.save(result_dir / filename)
        displayed = overlay(displayed, mask)
        stats = geometry(truth, mask, tolerance) if truth is not None else {}
        instances.append({"class": LABELS[kind], "confidence": confidence, "mask": filename, **stats})
    displayed.save(result_dir / "prediction_overlay.png")
    best = None
    if instances:
        if truth is not None:
            best = max(instances, key=lambda item: item["iou"])
            if best["iou"] == 0:
                best = None
        else:
            best = max(instances, key=lambda item: item["confidence"])
    prediction = best["class"] if best else NONE
    geo = {k: best[k] if best and truth is not None else 0.0 for k in ("iou", "dice", "boundary_f1")}
    return {"id": row["id"], "expected": expected, "confusion_prediction": prediction,
            "joint_correct": expected == prediction and geo["iou"] >= .5, **geo, "instances": instances}


def sheet(rows, out):
    selected = []
    for kind in NAMES:
        examples = [r for r in rows if r["expected"] == kind]
        best = max(examples, key=lambda r: (r["joint_correct"], r["iou"]))
        selected.append(best)
        failure = next((r for r in examples if not r["joint_correct"] and r is not best), None)
        if failure:
            selected.append(failure)
    for kind in ("empty", "hard"):
        selected.append(max((r for r in rows if r["expected"] == kind), key=lambda r: bool(r["instances"])))
    canvas = Image.new("RGB", (1350, 256 * math.ceil(len(selected)/3)), "#17212a")
    draw = ImageDraw.Draw(canvas)
    for index, r in enumerate(selected):
        x, y = index % 3 * 450, index // 3 * 256
        folder = out / r["id"]
        draw.text((x+4,y+2), f"{r['id']} | {r['expected']} > {r['confusion_prediction']}", fill="white")
        draw.text((x+4,y+18), f"IoU {r['iou']:.2f}  BF1 {r['boundary_f1']:.2f}  | original / target / prediction", fill="white")
        boxes = []
        for mask in folder.glob("*mask*.png"):
            with Image.open(mask) as im:
                if im.getbbox():
                    boxes.append(im.getbbox())
        with Image.open(folder / "original.png") as first:
            if boxes and r["expected"] in NAMES:
                crop = (max(0,min(b[0] for b in boxes)-12), max(0,min(b[1] for b in boxes)-12),
                        min(first.width,max(b[2] for b in boxes)+12), min(first.height,max(b[3] for b in boxes)+12))
            else:
                crop = (0, 0, first.width, first.height)
        for j, name in enumerate(("original.png", "target_overlay.png", "prediction_overlay.png")):
            path = folder / name
            if not path.exists():
                path = folder / "original.png"
            with Image.open(path) as img:
                panel = img.crop(crop)
                panel = ImageOps.contain(panel, (145, 211))
                canvas.paste(panel, (x+150*j, y+40))
    canvas.save(out / "examples.png")


def latency(model, device, choice, size):
    row = next(r for r in source_rows("val") if r.get("annotation"))
    with Image.open(DATA / row["image"]) as original:
        image = original.convert("RGB")
    for _ in range(20):
        predict(model, image, size, device, choice["score"], choice["mask"])
    times = []
    for _ in range(100):
        torch.cuda.synchronize(device)
        started = perf_counter()
        predict(model, image, size, device, choice["score"], choice["mask"])
        torch.cuda.synchronize(device)
        times.append((perf_counter()-started)*1000)
    return {"sample": row["id"], "input_size": size, "source_size": image.size, "warmup": 20,
            "n": len(times), "mean_ms": float(np.mean(times)), "median_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)), "trials_ms": times}


@torch.inference_mode()
def evaluate(split):
    frozen = load(LOCK)
    assert frozen["source_sha256"] == code_hashes()
    assert frozen["config_sha256"] == digest(STAGE / "config.json")
    assert frozen["data_sha256"] == digest(STAGE / "data_manifest.json")
    verify((split,))
    device = torch.device("cuda")
    torch.set_num_threads(2)
    tolerance = frozen["evaluation"]["boundary_tolerance_px"]
    for name, selected in frozen["models"].items():
        weight = STAGE / selected["weight"]
        assert digest(weight) == selected["sha256"]
        state = torch.load(weight, map_location=device, weights_only=True)
        assert state["epoch"] == selected["chosen"]["epoch"] and state["labels"] == LABELS
        model = GestureInstances(state["num_classes"]).to(device)
        model.load_state_dict(state["model"], strict=True)
        model.eval()
        output = STAGE / "private" / f"{split}_{name}"
        choice = selected["chosen"]
        rows = [check_sample(row, model, device, choice, output, tolerance, state["size"])
                for row in source_rows(split)]
        scores = score_rows(rows)
        sheet(rows, output)
        save(STAGE / f"{split}_{name}_metrics.json", {"metrics": scores, "samples": rows,
             "selection": choice, "weight": selected["weight"], "sha256": selected["sha256"],
             "evaluation_lock_sha256": digest(LOCK)})
        if split == "test":
            timings = latency(model, device, choice, state["size"])
            save(STAGE / f"{name}_latency.json", {"device": torch.cuda.get_device_name(device), **timings})
        print(split, name, scores["class_and_iou50"], "/", scores["positive_images"],
              "IoU", round(scores["mean_iou"], 4), "negatives", scores["negative"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("lock", "val", "test"))
    mode = parser.parse_args().mode
    if mode == "lock":
        lock()
    else:
        evaluate(mode)
