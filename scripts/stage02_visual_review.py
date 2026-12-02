"""Apply recorded visual findings without assigning human approval."""
import csv
import shutil
from collections import Counter
from datetime import datetime

from PIL import Image

from import_hgr_stage02 import wrist_trim
from stage02_data import DATA, EVIDENCE, ROOT, digest, fingerprint, load, overlay, save


HAGRID_NOTES = {
    "hagrid_12381": "单食指尖完整，蓝色袖口处截腕",
    "hagrid_12382": "仅一只目标手完整入画，食指尖保留，腕部有模糊",
    "hagrid_14159": "四处指间背景均可见，腕线沿掌根",
    "hagrid_15927": "两指尖完整，V 缝通背景，收拢手指自遮挡",
    "hagrid_3548": "握拳外缘与袖口可辨，拳峰略虚",
    "hagrid_3549": "弯指与掌缘连续，腕线沿可见腕褶",
}
WRIST_REPAIRS = {
    "S_A_hgr2B_id03_1": (243, 317, 302, 309),
    "S_A_hgr2B_id18_1": (297, 352, 350, 337),
    "V_A_hgr2B_id18_1": (287, 337, 336, 315),
}


def public_image(key, label, path, group, source_url, note):
    with Image.open(path) as image:
        image.load()
        width, height = image.size
        dhash = f"{fingerprint(image):064x}"
    return {"id": key, "label": label, "image": path.relative_to(DATA).as_posix(),
            "source_url": source_url, "frame": None, "clip_id": key,
            "participant": None, "session": group, "split_group": group,
            "width": width, "height": height, "sha256": digest(path), "dhash": dhash,
            "assistant_note": note}


def record(row, state, note):
    path = DATA / "reviews" / f'{row["id"]}.json'
    prior = load(path) if path.is_file() else {}
    if prior and (prior.get("status") == "assistant_verified_positive"
                  or prior.get("reviewer") not in ("", None, "assistant_visual")):
        return
    save(path, {"label": row["label"], "status": state, "reviewer": "assistant_visual",
                "reviewed_at": datetime.now().astimezone().isoformat(), "assistant_note": note,
                "reason": note if state == "excluded" else "", "image_sha256": row["sha256"],
                "hand_count": 0 if row["label"] == "empty" else 1,
                "annotation_source": ("assistant_visual_negative" if state == "assistant_verified_negative"
                                      else "assistant_visual_trace" if row["id"].startswith("hagrid")
                                      else "auto_unreviewed")})


def main():
    notes = (EVIDENCE / "hgr_visual_notes.txt").read_text(encoding="utf-8-sig").splitlines()
    rows = load(DATA / "public" / "candidates.json")
    assert len(rows) == len(notes) == 124 and [row["id"] for row in rows] == sorted(row["id"] for row in rows)
    supplemental, review, repairs = [], [], {}
    config = load(EVIDENCE / "splits.json")
    for index, (row, note) in enumerate(zip(rows, notes)):
        number, detail = note.split(" ", 1)
        assert int(number) == index
        status = ("excluded" if detail.startswith("排除 ") else
                  "assistant_verified_negative" if row["label"] == "hard" else "pending")
        if row["id"] in WRIST_REPAIRS:
            key = row["id"]
            source = DATA / "public" / "hgr" / "hgr2b"
            with Image.open(source / "source_skin" / f"{key}.bmp") as skin:
                mask, endpoints = wrist_trim(skin.convert("L"), (source / "wrist" / f"{key}.xml").read_bytes(),
                                             WRIST_REPAIRS[key])
            path = source / "repaired" / f"{key}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            mask.save(path)
            with Image.open(DATA / row["image"]) as rgb:
                overlay(rgb, mask).save(path.with_name(f"{key}_overlay.png"))
            repairs[key] = {"proposal": path.relative_to(DATA).as_posix(), "original_proposal": row["proposal"],
                            "original_wrist_points": row["wrist_points"], "assistant_wrist_points": endpoints}
            status = "pending"
            detail = f"原问题：{detail.removeprefix('排除 ')}。助手按原图重选腕线，仍待人工确认。"
        record(row, status, detail)
        review.append({"id": row["id"], "split": config["groups"][row["participant"]],
                       "label": row["label"], "status": status, "note": detail, "panel": index // 12})
    stage1 = ROOT / "artifacts" / "stage01"
    with (stage1 / "samples.csv").open(encoding="utf-8-sig") as source:
        for old in csv.DictReader(source):
            key = old["sample_id"]
            if key not in HAGRID_NOTES:
                continue
            dest = DATA / "public" / "hagrid_supplement" / key
            dest.mkdir(parents=True, exist_ok=True)
            for field in ("rgb", "mask", "overlay"):
                original = stage1 / old[field]
                shutil.copyfile(original, dest / original.name)
            row = public_image(key, old["gesture"], dest / "rgb.jpg", "hagrid_public_train",
                               old["source_url"], HAGRID_NOTES[key])
            row.update(proposal=(dest / "mask.png").relative_to(DATA).as_posix(),
                       source_members=[old["source_id"]], source_series="HaGRID 384p preview subset",
                       license="Upstream HaGRID custom attribution license; preview card lists CC BY-SA 4.0")
            supplemental.append(row)
            record(row, "pending", HAGRID_NOTES[key])
            review.append({"id": key, "split": "train", "label": row["label"],
                           "status": "pending", "note": HAGRID_NOTES[key]})
    room_manifest = EVIDENCE / "room_sources.json"
    if room_manifest.is_file():
        for room in load(room_manifest):
            key = f'room_{room["key"]}'
            row = public_image(key, "empty", DATA / "public" / "rooms" / f'{room["key"]}.jpg',
                               key, room["page"], room["note"])
            row.update(license=room["license"], author=room["author"], asset_url=room["asset_url"])
            supplemental.append(row)
            record(row, "assistant_verified_negative", room["note"])
            review.append({"id": key, "split": config["groups"][key], "label": "empty",
                           "status": "assistant_verified_negative", "note": room["note"]})
    save(DATA / "public" / "supplemental.json", supplemental)
    save(DATA / "public" / "repairs.json", repairs)
    save(EVIDENCE / "wrist_repairs.json", repairs)
    save(EVIDENCE / "assistant_visual_review.json", review)
    print("Visual records", len(review), dict(Counter(item["status"] for item in review)))


if __name__ == "__main__":
    main()
