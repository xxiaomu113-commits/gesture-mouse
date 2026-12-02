"""Extract attributable frames and export only manually approved records."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageChops, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EVIDENCE = ROOT / "artifacts" / "stage02"
CATEGORIES = dict(one=1, fist=2, peace=3, palm=4)
SPLITS = ("train", "val", "test")


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(image):
    pixels = list(ImageOps.grayscale(image).resize((17, 16), Image.Resampling.LANCZOS).getdata())
    return sum((pixels[y * 17 + x] > pixels[y * 17 + x + 1]) << (y * 16 + x)
               for y in range(16) for x in range(16))


def extract():
    rows, audit = [], []
    for metadata in sorted((DATA / "raw").glob("*/*/clip.json")):
        clip = load(metadata)
        assert clip["consent"] and metadata.parent.name == clip["clip_id"]
        assert metadata.parent.parent.name == clip["session"]
        assert clip["label"] in (*CATEGORIES, "empty", "hard", "transition")
        history = metadata.with_name("frames.jsonl")
        previous, kept = -999.0, []
        if not history.exists():
            audit.append({"clip": clip["clip_id"], "decision": "missing_frame_log"})
            continue
        for event in map(json.loads, history.read_text(encoding="utf-8").splitlines()):
            path = metadata.with_name(event["file"])
            sample_id = f'{clip["clip_id"]}_{event["frame"]:08d}'
            if not path.is_file():
                audit.append({"id": sample_id, "decision": "missing_raw_frame"})
                continue
            with Image.open(path) as image:
                image.load()
                width, height = image.size
                signature = fingerprint(image)
            reason = "kept"
            if event["seconds"] - previous < 0.85:
                reason = "temporal_spacing"
            elif any((signature ^ past).bit_count() <= 5 for past in kept):
                reason = "within_clip_near_duplicate"
            audit.append({"id": sample_id, "source": path.relative_to(DATA).as_posix(),
                          "frame": event["frame"], "decision": reason})
            if reason != "kept":
                continue
            previous = event["seconds"]
            kept.append(signature)
            rows.append({**clip, **event, "id": sample_id, "width": width, "height": height,
                         "image": path.relative_to(DATA).as_posix(), "sha256": digest(path),
                         "dhash": f"{signature:064x}"})
    public = DATA / "public" / "candidates.json"
    if public.is_file():
        rows.extend(load(public))
    supplemental = DATA / "public" / "supplemental.json"
    if supplemental.is_file():
        rows.extend(load(supplemental))
    repairs = DATA / "public" / "repairs.json"
    if repairs.is_file():
        by_id = load(repairs)
        rows = [{**row, **by_id.get(row["id"], {})} for row in rows]
    save(DATA / "candidates.json", rows)
    save(EVIDENCE / "extraction_log.json", audit)
    print("extraction", len(rows), dict(Counter(item["decision"] for item in audit)))


def encode_mask(mask):
    counts = []
    current = run = 0
    for pixel in mask.transpose(Image.Transpose.TRANSPOSE).getdata():
        value = int(pixel != 0)
        if value == current:
            run += 1
        else:
            counts.append(run)
            current = value
            run = 1
    counts.append(run)
    return {"size": [mask.height, mask.width], "counts": counts}


def decode_mask(rle):
    height, width = rle["size"]
    values = b"".join(bytes([255 * (i % 2)]) * count for i, count in enumerate(rle["counts"]))
    assert len(values) == height * width
    return Image.frombytes("L", (height, width), values).transpose(Image.Transpose.TRANSPOSE)


def overlay(image, mask):
    image = image.convert("RGB")
    edge = ImageChops.subtract(mask, mask.filter(ImageFilter.MinFilter(3)))
    tint = Image.blend(image, Image.new("RGB", image.size, "#10df94"), 0.22)
    result = Image.composite(tint, image, mask)
    result.paste("#00ffb0", mask=edge)
    return result


def export():
    config = load(EVIDENCE / "splits.json")
    assert config["mode"] in ("participant", "session")
    assert set(config["groups"].values()) <= set(SPLITS)
    rows = load(DATA / "candidates.json")
    assert len({row["id"] for row in rows}) == len(rows)
    datasets = {split: {"images": [], "annotations": [], "categories": [
        {"id": index, "name": name, "supercategory": "hand"} for name, index in CATEGORIES.items()
    ]} for split in SPLITS}
    stats = {split: {"images": 0, "instances": 0, "empty": 0, "rejection_only": 0,
                     "classes": dict.fromkeys(CATEGORIES, 0)} for split in SPLITS}
    sessions = defaultdict(set)
    groups = defaultdict(set)
    reviews, errors, negatives, approved = [], [], [], []
    people = {r["participant"] for r in rows}
    if config["mode"] == "session" and len(people) > 1:
        errors.append("Multiple participants require participant-group mode.")
    for row in rows:
        review_file = DATA / "reviews" / f'{row["id"]}.json'
        review = load(review_file) if review_file.is_file() else {}
        state = review.get("status", "pending")
        kind = review.get("label", row["label"])
        group = row.get("split_group") or row[config["mode"]]
        split = config["groups"].get(group)
        reviews.append({"id": row["id"], "participant": row["participant"], "session": row["session"],
                        "clip": row["clip_id"], "frame": row["frame"], "source": row["image"],
                        "source_url": row.get("source_url"), "source_members": row.get("source_members"),
                        "proposal": row.get("proposal"), "reviewed_at": review.get("reviewed_at"),
                        "captured_label": row["label"], "label": kind, "split": split,
                        "status": state, "reviewer": review.get("reviewer", ""),
                        "annotation_source": review.get("annotation_source", ""),
                        "reason": review.get("reason", ""), "assistant_note": review.get("assistant_note", ""),
                        "mask_sha256": review.get("mask_sha256"), "hand_count": review.get("hand_count")})
        if state in ("pending", "excluded", "repair"):
            continue
        try:
            assert review["reviewer"] and review["reviewed_at"], "unverified review"
            if state == "assistant_verified_negative":
                assert kind in ("empty", "hard", "transition") and kind == row["label"], "invalid negative review"
                assert review["reviewer"] == "assistant_visual" and review["image_sha256"] == row["sha256"], "unverified negative"
            elif state == "assistant_verified_positive":
                assert kind in CATEGORIES and kind == row["label"], "invalid visually verified class"
                assert review["reviewer"] == "assistant_visual" and review["image_sha256"] == row["sha256"], "unverified positive"
                assert review["assistant_note"] and review["proposal"] == row["proposal"], "missing visual evidence"
                assert digest(DATA / row["proposal"]) == review["mask_sha256"], "reviewed proposal changed"
            else:
                assert state == "approved", "unverified review"
            assert split in SPLITS, "session or participant has no configured split"
            assert kind in (*CATEGORIES, "empty", "hard", "transition"), "invalid class"
            assert review["hand_count"] == (0 if kind == "empty" else 1), "missing or extra visible hand"
            path = DATA / row["image"]
            assert digest(path) == row["sha256"], "source changed"
            with Image.open(path) as image:
                image.load()
                assert image.size == (row["width"], row["height"]), "source size mismatch"
            mask = None
            if kind in CATEGORIES:
                mask_path = DATA / "masks" / f'{row["id"]}.png'
                origins = ("assistant_visual_wrist_derived", "assistant_visual_wrist_repaired", "assistant_visual_trace") if state == "assistant_verified_positive" else ("manual", "auto_reviewed", "assistant_trace_human_reviewed")
                assert review["annotation_source"] in origins, "unapproved annotation origin"
                assert digest(mask_path) == review["mask_sha256"], "mask changed since review"
                with Image.open(mask_path) as source_mask:
                    mask = source_mask.copy()
                assert mask.size == (row["width"], row["height"]), "mask size mismatch"
                assert mask.mode == "L" and set(mask.getdata()) == {0, 255}, "invalid or empty mask"
                rle = encode_mask(mask)
                assert decode_mask(rle).tobytes() == mask.tobytes(), "RLE pixels changed"
        except (AssertionError, OSError, KeyError) as error:
            errors.append(f'{row["id"]}: {error}')
            continue
        collision = next((old for old, old_split in approved if old_split != split and (
            old["session"] == row["session"] or old["clip_id"] == row["clip_id"] or
            bool(row["participant"] and old["participant"] == row["participant"]) or
            old["sha256"] == row["sha256"] or
            (int(old["dhash"], 16) ^ int(row["dhash"], 16)).bit_count() <= 6)), None)
        if collision:
            errors.append(f'{row["id"]}: cross-split source, exact duplicate, or near duplicate of {collision["id"]}')
            continue
        approved.append((row, split))
        sessions[split].add(row["session"])
        groups[split].add(group)
        if kind in ("hard", "transition"):
            negatives.append({**row, "split": split, "label": kind})
            stats[split]["rejection_only"] += 1
            continue
        image_id = int(hashlib.sha256(row["id"].encode()).hexdigest()[:13], 16)
        datasets[split]["images"].append({"id": image_id, "file_name": row["image"], "width": row["width"],
                                          "height": row["height"], "sample_id": row["id"],
                                          "session": row["session"], "participant": row["participant"],
                                          "frame": row["frame"], "source_clip": row["clip_id"]})
        stats[split]["images"] += 1
        if mask is None:
            stats[split]["empty"] += 1
            continue
        left, top, right, bottom = mask.getbbox()
        datasets[split]["annotations"].append({"id": image_id, "image_id": image_id,
            "category_id": CATEGORIES[kind], "segmentation": rle,
            "bbox": [left, top, right-left, bottom-top], "area": sum(rle["counts"][1::2]), "iscrowd": 0})
        stats[split]["classes"][kind] += 1
        stats[split]["instances"] += 1
        if stats[split]["classes"][kind] <= 3:
            dest = EVIDENCE / "private" / "overlays" / split / kind / f'{row["id"]}.png'
            dest.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(DATA / row["image"]) as image:
                overlay(image, mask).save(dest)
    for split in SPLITS:
        stats[split]["independent_sessions"] = sorted(sessions[split])
        stats[split]["groups"] = sorted(groups[split])
    positive_groups = {s: {im["participant"] or im["session"] for im in datasets[s]["images"]
                           if any(ann["image_id"] == im["id"] for ann in datasets[s]["annotations"])} for s in SPLITS}
    ready = (not errors and all(positive_groups.values())
             and all(all(stats[s]["classes"].values()) for s in SPLITS)
             and stats["train"]["empty"] > 0 and bool(negatives))
    for split, dataset in datasets.items():
        path = DATA / "coco" / f"{split}.json"
        save(path, dataset)
        exported = load(path)
        assert len({image["id"] for image in exported["images"]}) == len(exported["images"])
        images = {image["id"]: image for image in exported["images"]}
        for ann in exported["annotations"]:
            sample_id = images[ann["image_id"]]["sample_id"]
            with Image.open(DATA / "masks" / f"{sample_id}.png") as mask:
                assert decode_mask(ann["segmentation"]).tobytes() == mask.tobytes()
    save(DATA / "coco" / "rejection.json", negatives)
    save(DATA / "coco" / "status.json", {"training_ready": ready, "scope": "pilot",
                                       "positive_groups": {s: sorted(g) for s, g in positive_groups.items()}})
    save(EVIDENCE / "statistics.json", stats)
    save(EVIDENCE / "review_manifest.json", reviews)
    save(EVIDENCE / "validation.json", {"training_ready": ready, "errors": errors,
                                       "candidates": len(rows), "review_states": dict(Counter(r["status"] for r in reviews)),
                                       "decoded_annotations": sum(stats[s]["instances"] for s in SPLITS),
                                       "cross_split_pairs_compared": sum(a != b for i, (_, a) in enumerate(approved)
                                                                        for _, b in approved[:i])})
    print("training_ready", ready, "errors", len(errors), "accepted", len(approved))
    return 1 if errors else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("extract", "export", "all"))
    action = parser.parse_args().action
    if action in ("extract", "all"):
        extract()
    if action in ("export", "all"):
        raise SystemExit(export())
