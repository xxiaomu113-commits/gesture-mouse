"""Recheck reviewed candidates and make private split-wise confirmation sheets."""
from collections import Counter
from itertools import combinations

from PIL import Image, ImageDraw

from stage02_data import CATEGORIES, DATA, EVIDENCE, SPLITS, decode_mask, digest, encode_mask, load, overlay, save


def main():
    rows = {row["id"]: row for row in load(DATA / "candidates.json")}
    review = load(EVIDENCE / "review_manifest.json")
    included = [r for r in review if r["status"] not in ("excluded", "repair")]
    counts, duplicate_pairs, repaired, compared = {}, [], [], 0
    for a, b in combinations(included, 2):
        if a["split"] == b["split"]:
            continue
        x, y = rows[a["id"]], rows[b["id"]]
        assert x["clip_id"] != y["clip_id"] and x["session"] != y["session"]
        assert not x["participant"] or x["participant"] != y["participant"]
        compared += 1
        distance = (int(x["dhash"], 16) ^ int(y["dhash"], 16)).bit_count()
        if x["sha256"] == y["sha256"] or distance <= 6:
            duplicate_pairs.append((a["id"], b["id"], distance))
    private = EVIDENCE / "private"
    for split in SPLITS:
        entries = [r for r in included if r["split"] == split]
        pending = Counter(r["label"] for r in entries if r["status"] == "pending")
        counts[split] = {"pending": dict(pending), "pending_total": sum(pending.values()),
                         "excluded": sum(r["split"] == split and r["status"] == "excluded" for r in review)}
        sheet = Image.new("RGB", (1100, 422), "#222222")
        painter = ImageDraw.Draw(sheet)
        previewed = Counter()
        anns = []
        for r in entries:
            row = rows[r["id"]]
            assert not (r["label"] in CATEGORIES and row["id"].startswith("hagrid") and split != "train")
            image_path = DATA / row["image"]
            assert digest(image_path) == row["sha256"]
            with Image.open(image_path) as original:
                assert original.size == (row["width"], row["height"])
                if r["label"] in CATEGORIES:
                    mask_path = DATA / row["proposal"]
                    with Image.open(mask_path) as mask:
                        assert mask.size == original.size and mask.mode == "L" and set(mask.getdata()) == {0, 255}
                        anns.append({"id": row["id"], "mask": row["proposal"], "segmentation": encode_mask(mask)})
                        if row.get("original_proposal"):
                            assert digest(mask_path) != digest(DATA / row["original_proposal"])
                            repaired.append(row["id"])
                        preview = overlay(original, mask)
                else:
                    preview = original.convert("RGB")
                kind = r["label"]
                if kind not in (*CATEGORIES, "empty") or previewed[kind] >= 2:
                    continue
                x = (*CATEGORIES, "empty").index(kind) * 220
                y = previewed[kind] * 210
                painter.text((x+2, y+3), f'{kind} {row["id"]}', fill="white")
                preview.thumbnail((215, 186))
                sheet.paste(preview, (x, y+18))
                previewed[kind] += 1
        path = private / f"screened_rle_{split}.json"
        save(path, {"status": "candidate_validation_only", "annotations": anns})
        for annotation in load(path)["annotations"]:
            with Image.open(DATA / annotation["mask"]) as mask:
                assert decode_mask(annotation["segmentation"]).tobytes() == mask.tobytes()
        counts[split]["candidate_masks_round_trip"] = len(anns)
        sheet.save(private / f"screened_{split}.png")
    save(EVIDENCE / "post_review_audit.json", {"counts": counts, "cross_split_pairs": compared,
        "duplicate_pairs": duplicate_pairs, "repaired_masks_verified": repaired})
    print("Post-review", counts, "cross-split pairs", compared, "duplicate pairs", len(duplicate_pairs))
    return int(bool(duplicate_pairs))


if __name__ == "__main__":
    raise SystemExit(main())
