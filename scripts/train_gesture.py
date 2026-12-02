"""Run pilot training and evaluate the fixed validation set."""
import argparse
import csv
import random
from collections import Counter

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from gesture_model import CocoHands, GestureInstances, LABELS, detect, letterbox, losses
from stage02_data import DATA, ROOT, load, overlay, save


def evaluate(model, loader, device, config):
    model.eval()
    totals = Counter()
    with torch.no_grad():
        for image, masks, classes in loader:
            image, masks, classes = [x.to(device) for x in (image, masks, classes)]
            logits, category = model(image)
            loss, _, _ = losses(logits, category, masks, classes)
            predicted, labels, _, valid = detect(logits, category, config["score_threshold"], config["mask_threshold"])
            positive = classes.ne(0)
            truth = masks.bool()
            raw_iou = (predicted & truth).sum((-2, -1)) / (predicted | truth).sum((-2, -1)).clamp_min(1)
            detected_iou = raw_iou * valid
            classified = valid & labels.eq(classes)
            empty = ~positive.any(1)
            totals.update(loss=loss.item() * len(image), images=len(image),
                          positive=positive.sum().item(), empty=empty.sum().item(),
                          raw_iou=raw_iou[positive].sum().item(),
                          detected_iou=detected_iou[positive].sum().item(),
                          class_correct=(classified & positive).sum().item(),
                          detected=(valid & positive).sum().item(),
                          matched=(classified & positive & raw_iou.ge(0.5)).sum().item(),
                          empty_fp=(valid.any(1) & empty).sum().item(),
                          extra_predictions=(valid & ~positive).sum().item())
    n = totals["positive"]
    return {"loss": totals["loss"] / totals["images"], "positives": n, "empty_images": totals["empty"],
            "mask_iou_raw": totals["raw_iou"] / n, "mask_iou": totals["detected_iou"] / n,
            "class_accuracy": totals["class_correct"] / n, "class_and_iou50": totals["matched"] / n,
            "detections_on_positive_slots": totals["detected"], "empty_fp": totals["empty_fp"],
            "extra_slot_predictions": totals["extra_predictions"]}


def save_preprocessing(dataset, output):
    output.mkdir(parents=True, exist_ok=True)
    samples = []
    for index, row in enumerate(dataset.rows):
        image, masks, classes = dataset[index]
        kind = LABELS[int(classes[0])]
        if kind not in ("peace", "palm") or kind in {r["class"] for r in samples}:
            continue
        original = Image.open(DATA / row["file_name"]).convert("RGB")
        rgb, box = letterbox(original, dataset.size)
        assert torch.equal(image.mul(255).round().byte().permute(1, 2, 0), torch.tensor(np.array(rgb)))
        binary = Image.fromarray(masks[0].byte().numpy() * 255)
        assert binary.getbbox()
        overlay(rgb, binary).save(output / f"{kind}_letterbox.png")
        binary.save(output / f"{kind}_letterbox_mask.png")
        samples.append({"class": kind, "id": row["sample_id"], "letterbox": box, "mask_bbox": binary.getbbox()})
    assert len(samples) == 2
    save(output.parent.parent / "preprocessing.json", samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="artifacts/stage03/pilot_config.json")
    args = parser.parse_args()
    config = load(ROOT / args.config)
    assert load(DATA / "coco" / "status.json")["training_ready"]
    seed = config["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    device = torch.device(config["device"])
    out = ROOT / config["output"]
    out.mkdir(parents=True, exist_ok=True)
    train = CocoHands("train", config["size"], config["per_class"], seed)
    val = CocoHands("val", config["size"])
    train_items, val_items = list(train), list(val)
    save_preprocessing(val, out / "preprocessing")
    save(out / "run_config.json", {**config, "train_sample_ids": [r["sample_id"] for r in train.rows],
                                  "val_sample_ids": [r["sample_id"] for r in val.rows],
                                  "category_mapping": LABELS, "weights_init": "random"})
    print("device", device, "torch", torch.__version__, "cuda", torch.version.cuda,
          "GPU", torch.cuda.get_device_name(device) if device.type == "cuda" else None,
          "train", len(train), "val", len(val), flush=True)
    model = GestureInstances().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"], eta_min=0.00008)
                 if config.get("lr_schedule") == "cosine" else None)
    loader = DataLoader(train_items, batch_size=config["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    fit_loader = DataLoader(train_items, batch_size=config["batch_size"])
    val_loader = DataLoader(val_items, batch_size=config["batch_size"])
    def checkpoint(epoch, path):
        torch.save({"model": model.state_dict(), "epoch": epoch, "size": config["size"], "labels": LABELS}, path)
    baseline = {"train": evaluate(model, fit_loader, device, config), "val": evaluate(model, val_loader, device, config)}
    save(out / "baseline.json", baseline)
    best = (-1.0, -1.0)
    history = []
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        accum = np.zeros(3)
        for i, (image, masks, classes) in enumerate(loader):
            image, masks, classes = [x.to(device) for x in (image, masks, classes)]
            optimizer.zero_grad(set_to_none=True)
            logits, category = model(image)
            total, mask_loss, class_loss = losses(logits, category, masks, classes)
            if not torch.isfinite(total):
                raise RuntimeError("Nonfinite pilot loss")
            total.backward()
            optimizer.step()
            if epoch == 1 and i == 0:
                checkpoint(0, out / "first_step.pt")
                print("First backward and optimizer step saved", flush=True)
            accum += np.array([total.item(), mask_loss.item(), class_loss.item()]) * len(image)
        fit = evaluate(model, fit_loader, device, config)
        metrics = evaluate(model, val_loader, device, config)
        entry = {"epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"],
                 **dict(zip(("train_loss", "train_mask_loss", "train_class_loss"), accum / len(train))),
                 **{f"fit_{k}": v for k, v in fit.items()}, **{f"val_{k}": v for k, v in metrics.items()}}
        history.append(entry)
        with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(entry))
            writer.writeheader()
            writer.writerows(history)
        rank = (metrics["class_and_iou50"], metrics["mask_iou"])
        if rank > best:
            best = rank
            checkpoint(epoch, out / "best.pt")
            save(out / "best_metrics.json", entry)
        checkpoint(epoch, out / "last.pt")
        if scheduler:
            scheduler.step()
        print(f"epoch={epoch:02} loss={entry['train_loss']:.4f} fit_match={fit['class_and_iou50']:.3f} "
              f"val_iou={metrics['mask_iou']:.3f} val_class={metrics['class_accuracy']:.3f} "
              f"val_match={metrics['class_and_iou50']:.3f}", flush=True)
    print("Parameters", sum(parameter.numel() for parameter in model.parameters()),
          "peak_cuda_bytes", torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None, flush=True)


if __name__ == "__main__":
    main()
