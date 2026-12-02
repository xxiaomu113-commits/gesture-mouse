"""Promote explicitly selected, individually screened proposals to the pilot dataset."""
import shutil
from datetime import datetime

from PIL import Image

from stage02_data import CATEGORIES, DATA, EVIDENCE, decode_mask, digest, encode_mask, export, extract, load, save

STAGE = EVIDENCE.parent / "stage03"
# IDs from the observed full-image/contour panels and the three repaired overlays.
HGR = {
    "1_A": (1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18),
    "5_A": (1, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18),
    "A_P": (1, 2, 3, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18),
    "S_A": (1, 2, 3, 5, 7, 10, 11, 12, 13, 14, 15, 18),
    "V_A": (1, 2, 4, 6, 7, 10, 11, 12, 14, 15, 17, 18),
}
SELECTED = {f"{pose}_hgr2B_id{number:02d}_1" for pose, ids in HGR.items() for number in ids}
SELECTED.update(("hagrid_12381", "hagrid_14159", "hagrid_15927", "hagrid_3549"))
REPAIRED_NOTES = {
    "S_A_hgr2B_id03_1": "修正叠加图中拳峰、完整掌根连续，腕线沿手腕转折，前臂未纳入。",
    "S_A_hgr2B_id18_1": "修正后拳峰、弯曲手指与掌缘完整，斜腕线截断于掌根下。",
    "V_A_hgr2B_id18_1": "修正后两指尖及掌面完整，V 缝连通背景，腕线沿掌根。",
}
HOLDS = {
    "1_A_hgr2B_id06_1": "深色指甲处边界仍有小偏差，留待放大复核。",
    "1_A_hgr2B_id09_1": "拇指侧额外突出且低光，留待放大复核。",
    "5_A_hgr2B_id04_1": "戒指旁局部背景孔洞边界待复查。",
    "hagrid_12382": "腕界模糊。",
    "hagrid_3548": "拳峰略虚，边界留待复查。",
}


def main():
    extract()
    rows = {r["id"]: r for r in load(DATA / "candidates.json")}
    evidence = {r["id"]: r for r in load(EVIDENCE / "assistant_visual_review.json")}
    prior_manifest = {r["id"]: r for r in load(STAGE / "review_manifest_before.json")}
    repairs = load(EVIDENCE / "wrist_repairs.json")
    config = load(EVIDENCE / "splits.json")
    passed = []
    for key in sorted(SELECTED):
        row, observed, prior = rows[key], evidence[key], prior_manifest[key]
        path = DATA / "reviews" / f"{key}.json"
        current = load(path)
        assert observed["status"] == prior["status"] == "pending"
        assert current["status"] in ("pending", "assistant_verified_positive")
        assert observed["label"] == prior["label"] == current["label"] == row["label"] and row["label"] in CATEGORIES
        assert observed["split"] == prior["split"] == config["groups"][row.get("split_group") or row["participant"]]
        assert current["hand_count"] == 1 and prior["reviewer"] == "assistant_visual"
        assert digest(DATA / row["image"]) == row["sha256"] == current["image_sha256"]
        assert row["proposal"] == prior["proposal"]
        source = DATA / row["proposal"]
        if key in repairs:
            assert row["proposal"] == repairs[key]["proposal"]
            assert source.with_name(f"{key}_overlay.png").is_file()
        with Image.open(source) as mask:
            assert mask.mode == "L" and mask.size == (row["width"], row["height"])
            assert set(mask.getdata()) == {0, 255}
            assert decode_mask(encode_mask(mask)).tobytes() == mask.tobytes()
        destination = DATA / "masks" / f"{key}.png"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        note = REPAIRED_NOTES.get(key, observed["note"])
        origin = ("assistant_visual_wrist_repaired" if key in repairs else "assistant_visual_trace"
                  if key.startswith("hagrid") else "assistant_visual_wrist_derived")
        record = {**current, "status": "assistant_verified_positive", "reviewer": "assistant_visual",
                  "reviewed_at": datetime.now().astimezone().isoformat(), "assistant_note": note,
                  "annotation_source": origin, "proposal": row["proposal"], "mask_sha256": digest(source)}
        save(path, record)
        passed.append({**record, "id": key, "split": observed["split"], "panel": observed.get("panel"),
                       "source_members": row.get("source_members"), "wrist_repair": repairs.get(key)})
    assert SELECTED | HOLDS.keys() == {r["id"] for r in evidence.values() if r["status"] == "pending"}
    save(STAGE / "pilot_visual_signoff.json", {"passed": passed, "pending": HOLDS, "human_signoff": False})
    result = export()
    for name in ("statistics.json", "validation.json", "review_manifest.json"):
        shutil.copyfile(EVIDENCE / name, STAGE / name)
    shutil.copyfile(DATA / "coco" / "status.json", STAGE / "data_status.json")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
