"""Freeze the COCO manifests and hash the exact experiment inputs."""
import shutil
from collections import Counter
from itertools import combinations

from PIL import Image

from stage02_data import DATA, EVIDENCE, SPLITS, decode_mask, digest, load, save

STAGE = EVIDENCE.parent / "stage04"
FROZEN = STAGE / "private" / "frozen"


def verify(splits=SPLITS):
    manifest = load(STAGE / "data_manifest.json")
    for name, expected in manifest["manifests"].items():
        assert digest(FROZEN / name) == expected, name
    for row in manifest["samples"]:
        if row["split"] in splits:
            assert digest(DATA / row["image"]) == row["image_sha256"], row["id"]
            if row["mask"]:
                assert digest(DATA / row["mask"]) == row["mask_sha256"], row["id"]
    return manifest


def main():
    if (STAGE / "data_manifest.json").exists():
        verify()
        print("Existing frozen data verified")
        return
    FROZEN.mkdir(parents=True, exist_ok=True)
    names = [*(f"{s}.json" for s in SPLITS), "rejection.json"]
    for name in names:
        shutil.copyfile(DATA / "coco" / name, FROZEN / name)
    shutil.copyfile(EVIDENCE / "splits.json", FROZEN / "splits.json")
    names.append("splits.json")
    source = {r["id"]: r for r in load(DATA / "candidates.json")}
    samples, counts = [], {}
    for split in SPLITS:
        coco = load(FROZEN / f"{split}.json")
        by_image = {r["image_id"]: r for r in coco["annotations"]}
        assert len(by_image) == len(coco["annotations"]), "Pilot data assumes a single labelled hand"
        counts[split] = dict(Counter(row["category_id"] for row in by_image.values()))
        for row in coco["images"]:
            key = row["sample_id"]
            annotation = by_image.get(row["id"])
            mask = f"masks/{key}.png" if annotation else None
            if mask:
                with Image.open(DATA / mask) as image:
                    assert decode_mask(annotation["segmentation"]).tobytes() == image.tobytes()
            samples.append(make_sample(source[key], split, row["file_name"], mask, "positive" if mask else "empty"))
    for row in load(FROZEN / "rejection.json"):
        samples.append(make_sample(source[row["id"]], row["split"], row["image"], None, "hard"))
    pairs = 0
    for a, b in combinations(samples, 2):
        if a["split"] == b["split"]:
            continue
        pairs += 1
        assert a["group"] != b["group"] and a["clip"] != b["clip"]
        assert a["image_sha256"] != b["image_sha256"]
        assert (int(a["dhash"], 16) ^ int(b["dhash"], 16)).bit_count() > 6
    save(STAGE / "data_manifest.json", {"manifests": {name: digest(FROZEN / name) for name in names},
         "samples": samples, "category_counts": counts, "cross_split_pairs": pairs,
         "counts": {s: dict(Counter(r["role"] for r in samples if r["split"] == s)) for s in SPLITS}})
    print("Frozen", len(samples), "records", pairs, "cross-split pairs")


def make_sample(row, split, image, mask, role):
    assert digest(DATA / image) == row["sha256"]
    return {"id": row["id"], "split": split, "group": row.get("split_group") or row["participant"],
            "clip": row["clip_id"], "role": role, "image": image, "source_url": row.get("source_url"),
            "image_sha256": row["sha256"], "mask": mask, "mask_sha256": digest(DATA / mask) if mask else None,
            "dhash": row["dhash"]}


if __name__ == "__main__":
    main()
