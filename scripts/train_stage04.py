"""Train formal baselines and sweep epochs/thresholds on validation only."""
import argparse
import csv
import math
import random
from pathlib import Path
from time import perf_counter

from PIL import Image
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from freeze_stage04 import FROZEN, STAGE, verify
from gesture_model import CocoHands, GestureInstances, LABELS, SLOTS, image_tensor, letterbox, losses
from stage02_data import DATA, digest, load, save

REJECT = 5


def negatives(split, size):
    output = []
    for row in load(FROZEN / "rejection.json"):
        if row["split"] == split:
            with Image.open(DATA / row["image"]) as image:
                output.append((row["id"], image_tensor(letterbox(image.convert("RGB"), size)[0])))
    return output


def build(variant):
    model = GestureInstances()
    if variant == "reject":
        old = model.classes[-1]
        new = nn.Linear(old.in_features, SLOTS * (len(LABELS) + 1))
        with torch.no_grad():
            new.weight.view(SLOTS, 6, -1)[:, :5].copy_(old.weight.view(SLOTS, 5, -1))
            new.bias.view(SLOTS, 6)[:, :5].copy_(old.bias.view(SLOTS, 5))
        model.classes[-1] = new
        model.num_classes = len(LABELS) + 1
    return model


@torch.inference_mode()
def validation(model, images, truth, expected, positive_count, empty_count, config, epoch):
    model.eval()
    logits, classes = model(images)
    scores, kinds = classes.softmax(-1).max(-1)
    gesture = kinds.ge(1) & kinds.le(4)
    truth = truth.unsqueeze(1).bool()
    rows = []
    for mask_cut in config["mask_grid"]:
        masks = logits.sigmoid().gt(mask_cut)
        exists = masks.flatten(2).any(-1)
        iou = (masks & truth).sum((-2, -1)) / (masks | truth).sum((-2, -1)).clamp_min(1)
        for score_cut in config["score_grid"]:
            emit = gesture & exists & scores.ge(score_cut)
            emits = emit.any(1)
            # Match the highest-overlap emitted slot, using the lower slot index on ties.
            overlap, slot = (iou * emit).max(1)
            category = kinds.gather(1, slot[:, None]).squeeze(1)
            correct = overlap.gt(0) & category.eq(expected)
            rows.append({"epoch": epoch, "score": score_cut, "mask": mask_cut,
                         "correct_iou50": int((correct & overlap.ge(0.5)).sum()),
                         "correct_class": int(correct.sum()),
                         "positive_emits": int(emits[:positive_count].sum()),
                         "mean_iou": float(overlap[:positive_count].mean()),
                         "empty_fp": int(emits[positive_count:positive_count+empty_count].sum()),
                         "hard_fp": int(emits[positive_count+empty_count:].sum()),
                         "positive_n": positive_count, "empty_n": empty_count,
                         "hard_n": len(emits)-positive_count-empty_count})
    return rows


def choose(rows, config):
    maximum = max(row["correct_iou50"] for row in rows)
    floor = math.ceil(maximum * config["recall_fraction"])
    eligible = [row for row in rows if row["correct_iou50"] >= floor]
    best = min(eligible, key=lambda r: (r["empty_fp"] + r["hard_fp"], -r["correct_iou50"],
                                        -r["mean_iou"], r["epoch"], r["score"], r["mask"]))
    return {"chosen": best, "recall_floor": floor, "highest_validation_match": maximum,
            "rule": "At least ceil(0.8 * variant maximum) correct+IoU50; minimize empty+hard triggers; then maximize correct+IoU50 and mean mask IoU; earlier epoch, lower thresholds break ties"}


def csv_write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("baseline", "reject"))
    args = parser.parse_args()
    verify(("train", "val"))
    config = load(STAGE / "config.json")
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    variant = args.variant
    out = STAGE / "private" / variant
    out.mkdir(parents=True, exist_ok=True)
    size, epochs = config["size"], config["epochs"]
    train = CocoHands("train", size, coco_root=FROZEN)
    val = CocoHands("val", size, coco_root=FROZEN)
    train_items = list(train)
    val_items = sorted(list(val), key=lambda item: int(item[2][0]) == 0)
    hard_val = negatives("val", size)
    hard_train = negatives("train", size) if variant == "reject" else []
    positive_n = sum(int(item[2][0]) != 0 for item in val_items)
    empty_n = len(val_items) - positive_n
    val_images = torch.stack([item[0] for item in val_items] + [x[1] for x in hard_val]).to(device)
    val_masks = torch.stack([item[1][0] for item in val_items] + [
        torch.zeros(size, size) for _ in hard_val]).to(device)
    expected = torch.tensor([int(item[2][0]) for item in val_items] + [-1] * len(hard_val), device=device)
    loader = DataLoader(train_items, batch_size=config["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    model = build(variant).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=config["min_lr"])
    hard_rng = random.Random(seed)
    hard_use = {key: 0 for key, _ in hard_train}
    history, sweep = [], []
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    for epoch in range(1, epochs+1):
        model.train()
        summed = np.zeros(4)
        order = list(hard_train)
        hard_rng.shuffle(order)
        start = perf_counter()
        for step, (images, masks, kinds) in enumerate(loader):
            images, masks, kinds = [t.to(device) for t in (images, masks, kinds)]
            optimizer.zero_grad(set_to_none=True)
            logits, category = model(images)
            total, mask_loss, category_loss = losses(logits, category, masks, kinds)
            reject_loss = total.new_zeros(())
            if order:
                count = config["hard_batch"]
                batch = [order[(step * count + j) % len(order)] for j in range(count)]
                for key, _ in batch:
                    hard_use[key] += 1
                _, rejected = model(torch.stack([x[1] for x in batch]).to(device))
                labels = torch.zeros(count, SLOTS, dtype=torch.long, device=device)
                labels[:, 0] = REJECT
                reject_loss = F.cross_entropy(rejected.flatten(0, 1), labels.flatten())
                total = total + config["reject_weight"] * reject_loss
            if not torch.isfinite(total):
                raise ValueError("Nonfinite training loss")
            total.backward()
            optimizer.step()
            summed += [total.item(), mask_loss.item(), category_loss.item(), reject_loss.item()]
        observed = validation(model, val_images, val_masks, expected, positive_n, empty_n, config, epoch)
        sweep.extend(observed)
        ref = next(row for row in observed if row["score"] == .45 and row["mask"] == .5)
        history.append({**ref, **dict(zip(("loss", "mask_loss", "class_loss", "reject_loss"), summed/len(loader))),
                        "lr": optimizer.param_groups[0]["lr"], "seconds": perf_counter()-start})
        scheduler.step()
        torch.save({"model": model.state_dict(), "epoch": epoch, "size": size,
                    "labels": LABELS, "num_classes": model.num_classes}, out / f"epoch_{epoch:03}.pt")
        csv_write(STAGE / f"{variant}_epochs.csv", history)
        print(variant, epoch, f"loss={history[-1]['loss']:.4f}",
              f"val_match={ref['correct_iou50']}/{positive_n}",
              f"FP empty={ref['empty_fp']}/{empty_n} hard={ref['hard_fp']}/{ref['hard_n']}", flush=True)
    csv_write(STAGE / f"{variant}_val_sweep.csv", sweep)
    selection = choose(sweep, config)
    winner = out / f"epoch_{selection['chosen']['epoch']:03}.pt"
    selection.update(weight=winner.relative_to(STAGE).as_posix(), sha256=digest(winner), variant=variant,
                     training_seconds=perf_counter()-started, training_updates=epochs*len(loader),
                     peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                     peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                     device=torch.cuda.get_device_name(), torch=torch.__version__,
                     parameters=sum(p.numel() for p in model.parameters()),
                     train_image_ids=[r["sample_id"] for r in train.rows], hard_training_use=hard_use,
                     config_sha256=digest(STAGE/"config.json"), data_sha256=digest(STAGE/"data_manifest.json"),
                     training_source_sha256={"trainer": digest(Path(__file__)),
                                             "model": digest(Path(__file__).with_name("gesture_model.py"))})
    save(STAGE / f"{variant}_selection.json", selection)
    print("Selected", selection["chosen"], flush=True)


if __name__ == "__main__":
    main()
