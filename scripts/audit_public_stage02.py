"""Audit public candidates without promoting any candidate to the formal dataset."""

from collections import Counter
from itertools import combinations

from PIL import Image, ImageDraw

from stage02_data import CATEGORIES, DATA, EVIDENCE, SPLITS, decode_mask, digest, encode_mask, load, overlay, save


def main():
    config = load(EVIDENCE / "splits.json")
    rows = load(DATA / "public" / "candidates.json")
    stats = {}
    duplicates, pairs = [], 0
    for a, b in combinations(rows, 2):
        if config["groups"][a["participant"]] == config["groups"][b["participant"]]:
            continue
        pairs += 1
        assert a["participant"] != b["participant"] and a["clip_id"] != b["clip_id"]
        distance = (int(a["dhash"], 16) ^ int(b["dhash"], 16)).bit_count()
        if a["sha256"] == b["sha256"] or distance <= 6:
            duplicates.append({"a": a["id"], "b": b["id"], "distance": distance,
                               "exact": a["sha256"] == b["sha256"]})
    private = EVIDENCE / "private"
    private.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        group = [row for row in rows if config["groups"][row["participant"]] == split]
        stats[split] = {"class_counts": dict(Counter(row["label"] for row in group)),
                        "participants": sorted({row["participant"] for row in group}),
                        "images": len(group), "empty": 0}
        sheet = Image.new("RGB", (1000, 460), "#171717")
        draw = ImageDraw.Draw(sheet)
        test_coco = {"images": [], "annotations": [], "categories": [
            {"id": category_id, "name": name} for name, category_id in CATEGORIES.items()
        ], "status": "tooling_check_only_unreviewed"}
        previews = Counter()
        for index, row in enumerate(group, 1):
            assert digest(DATA / row["image"]) == row["sha256"]
            with Image.open(DATA / row["image"]) as rgb, Image.open(DATA / row["proposal"]) as mask:
                assert rgb.size == mask.size == (row["width"], row["height"])
                assert mask.mode == "L" and set(mask.getdata()) == {0, 255}
                kind = row["label"]
                if kind in CATEGORIES:
                    left, top, right, bottom = mask.getbbox()
                    rle = encode_mask(mask)
                    test_coco["images"].append({"id": index, "file_name": row["image"],
                                                "width": row["width"], "height": row["height"]})
                    test_coco["annotations"].append({"id": index, "image_id": index,
                        "category_id": CATEGORIES[kind], "segmentation": rle, "iscrowd": 0,
                        "bbox": [left, top, right-left, bottom-top], "area": sum(rle["counts"][1::2])})
                if previews[kind] < 2:
                    x = (*CATEGORIES, "hard").index(kind) * 200
                    y = previews[kind] * 230
                    example = overlay(rgb, mask)
                    example.thumbnail((198, 207))
                    draw.text((x+3, y+2), f"{kind} {row['id']}", fill="white")
                    sheet.paste(example, (x, y+21))
                    previews[kind] += 1
        sheet.save(private / f"proposal_{split}.png")
        path = private / f"tooling_check_{split}.json"
        save(path, test_coco)
        for ann in load(path)["annotations"]:
            row = group[ann["image_id"] - 1]
            with Image.open(DATA / row["proposal"]) as mask:
                assert decode_mask(ann["segmentation"]).tobytes() == mask.tobytes(), row["id"]
        stats[split]["round_trip_masks"] = len(test_coco["annotations"])
    save(EVIDENCE / "public_candidate_audit.json", {"counts": stats, "cross_split_pairs": pairs,
        "duplicate_candidates": duplicates, "status": "unreviewed_not_training_ready"})
    print("candidate counts:", {s: stats[s]["images"] for s in SPLITS}, "cross-split pairs", pairs,
          "duplicate candidates", len(duplicates))


if __name__ == "__main__":
    main()
