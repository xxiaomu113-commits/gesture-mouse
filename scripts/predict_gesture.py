"""Reload a pilot checkpoint and predict one RGB image or export validation examples."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from gesture_model import GestureInstances, LABELS, detect, image_tensor, letterbox
from stage02_data import DATA, decode_mask, load, overlay, save


def predict(model, image, size, device, score_threshold, mask_threshold):
    resized, box = letterbox(image, size)
    logits, categories = model(image_tensor(resized).unsqueeze(0).to(device))
    masks, labels, scores, valid = detect(logits, categories, score_threshold, mask_threshold)
    predictions = []
    for slot in torch.where(valid[0])[0].tolist():
        binary = Image.fromarray(masks[0, slot].cpu().numpy().astype(np.uint8) * 255)
        mask = binary.crop(box).resize(image.size, Image.Resampling.NEAREST)
        if mask.getbbox():
            predictions.append((int(labels[0, slot]), float(scores[0, slot]), mask))
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--val", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--score-threshold", type=float, default=0.45)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    checkpoint = torch.load(args.weights, map_location=device, weights_only=True)
    assert checkpoint["labels"] == LABELS
    model = GestureInstances(checkpoint.get("num_classes", len(LABELS))).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    annotations = {}
    if args.image:
        rows = [{"sample_id": args.image.stem, "path": args.image}]
    else:
        coco = load(DATA / "coco" / "val.json")
        annotations = {a["image_id"]: a for a in coco["annotations"]}
        rows = [{**image, "path": DATA / image["file_name"]} for image in coco["images"]]
        rows.extend({"sample_id": row["id"], "path": DATA / row["image"], "hard": True}
                    for row in load(DATA / "coco" / "rejection.json") if row["split"] == "val")
    results = []
    args.output.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for row in rows:
            with Image.open(row["path"]) as source_image:
                image = source_image.convert("RGB")
            predicted = predict(model, image, checkpoint["size"], device, args.score_threshold, args.mask_threshold)
            truth = annotations.get(row.get("id"))
            folder = args.output / row["sample_id"]
            folder.mkdir(exist_ok=True)
            image.save(folder / "original.png")
            visual = image
            items = []
            if truth:
                target = decode_mask(truth["segmentation"])
                overlay(image, target).save(folder / "ground_truth.png")
                target_array = np.asarray(target) > 0
            for i, (label, score, mask) in enumerate(predicted):
                name = f"mask_{i}.png"
                mask.save(folder / name)
                visual = overlay(visual, mask)
                iou = None
                if truth:
                    estimate = np.asarray(mask) > 0
                    iou = float((estimate & target_array).sum() / (estimate | target_array).sum())
                items.append({"label": LABELS[label], "category_id": label, "confidence": score,
                              "mask": name, "iou": iou})
            visual.save(folder / "prediction.png")
            expected = LABELS[truth["category_id"]] if truth else "hard" if row.get("hard") else "empty" if args.val else None
            success = (len(items) == 1 and items[0]["label"] == expected and items[0]["iou"] >= 0.5
                       if truth else not items if args.val else None)
            results.append({"sample_id": row["sample_id"], "expected": expected, "success": success, "instances": items})
    save(args.output / "predictions.json", {"weights": str(args.weights), "epoch": checkpoint["epoch"],
         "device": str(device), "score_threshold": args.score_threshold, "mask_threshold": args.mask_threshold,
         "results": results})
    print("Reloaded epoch", checkpoint["epoch"], "device", device, "images", len(results),
          "detections", sum(len(row["instances"]) for row in results),
          "failures", sum(row["success"] is False for row in results))


if __name__ == "__main__":
    main()
