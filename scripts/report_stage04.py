"""Summarize immutable stage 04 results into report tables."""
import csv

from freeze_stage04 import STAGE
from stage02_data import load, save


def write(name, rows):
    with (STAGE / name).open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    lock = load(STAGE / "evaluation_lock.json")
    comparison, classes, confusion, tradeoffs = [], [], [], []
    for name, sel in lock["models"].items():
        with (STAGE / f"{name}_val_sweep.csv").open(encoding="utf-8") as source:
            grid = list(csv.DictReader(source))
        chosen = sel["chosen"]
        for r in grid:
            if int(r["epoch"]) == chosen["epoch"] and float(r["mask"]) == chosen["mask"]:
                tradeoffs.append({"variant": name, "locked": float(r["score"]) == chosen["score"], **r})
        for split in ("val", "test"):
            metrics = load(STAGE / f"{split}_{name}_metrics.json")["metrics"]
            comparison.append({"split": split, "variant": name, "candidate": name == lock["candidate"],
                               "epoch": chosen["epoch"], "confidence": chosen["score"], "mask_threshold": chosen["mask"],
                               **{key: metrics[key] for key in ("positive_images", "class_correct", "class_and_iou50",
                                  "miss_no_match", "mean_iou", "mean_dice", "mean_boundary_f1")},
                               **{f"{group}_{key}": value for group, values in metrics["negative"].items()
                                  for key, value in values.items()}})
            classes.extend({"split": split, "variant": name, "class": kind, **row}
                           for kind, row in metrics["classes"].items())
            confusion.extend({"split": split, "variant": name, "truth": kind, **row}
                             for kind, row in metrics["confusion"].items())
    write("comparison.csv", comparison)
    write("per_class.csv", classes)
    write("confusion.csv", confusion)
    write("validation_tradeoffs.csv", tradeoffs)
    candidate = lock["models"][lock["candidate"]]
    save(STAGE / "final_candidate.json", {"variant": lock["candidate"], "weight": candidate["weight"],
         "sha256": candidate["sha256"], "thresholds": candidate["chosen"],
         "test_metrics": f"test_{lock['candidate']}_metrics.json"})
    print("Report tables saved. Candidate:", lock["candidate"])


if __name__ == "__main__":
    main()
