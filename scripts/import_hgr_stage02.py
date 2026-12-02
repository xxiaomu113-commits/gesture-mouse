"""Stage HGR2B images and wrist-trimmed proposals for local review."""

from collections import Counter
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.ndimage import label as components

from stage02_data import DATA, EVIDENCE, decode_mask, digest, encode_mask, fingerprint, overlay, save

BASE_URL = "https://sun.aei.polsl.pl/~mkawulok/gestures/"
ARCHIVES = ("hgr2b_images.zip", "hgr2b_skin.zip", "hgr2b_feature_pts.zip")
MAP = {"1_A": "one", "A_P": "fist", "S_A": "fist", "V_A": "peace",
       "5_A": "palm", "U_A": "hard", "5_S": "hard"}


def member_index(archive, extension):
    members = [n for n in archive.namelist() if Path(n).suffix.lower() == extension]
    result = {Path(name).stem: name for name in members}
    if len(result) != len(members):
        raise ValueError(f"Duplicate archive member stem: {archive.filename}")
    return result


def wrist_trim(skin, xml, wrist_override=None):
    """Keep original foreground pixels on the finger side of annotated wrist."""
    points = ElementTree.fromstring(xml)
    assert (int(points.attrib["WIDTH"]), int(points.attrib["HEIGHT"])) == skin.size
    marks = points.findall("./hand/FeaturePoint")
    coords = {p.attrib["type"]: (int(p.attrib["x"]), int(p.attrib["y"]))
              for p in marks if p.attrib["category"] == "Wrist"}
    ax, ay, bx, by = wrist_override or (*coords["WristThumb"], *coords["WristPinky"])
    hand_points = [(int(p.attrib["x"]), int(p.attrib["y"])) for p in marks
                   if p.attrib["category"] in ("IndexFinger", "MiddleFinger", "RingFinger", "Pinky")]
    if not hand_points:
        raise ValueError("No finger landmarks to disambiguate wrist side")
    tx, ty = np.median(hand_points, axis=0)
    sign = np.sign((bx - ax) * (ty - ay) - (by - ay) * (tx - ax))
    if not sign:
        raise ValueError("Wrist side is ambiguous")
    corners = [skin.getpixel(xy) for xy in ((0, 0), (skin.width - 1, 0),
               (0, skin.height - 1), (skin.width - 1, skin.height - 1))]
    if corners.count(255) < 3:
        raise ValueError("Unexpected mask polarity at image corners")
    values = np.asarray(skin)
    if not set(np.unique(values)) <= {0, 255}:
        raise ValueError("Source skin mask is not binary")
    y, x = np.ogrid[:skin.height, :skin.width]
    side = sign * ((bx - ax) * (y - ay) - (by - ay) * (x - ax))
    ids, n = components((values == 0) & (side >= 0), structure=np.ones((3, 3)))
    if not n:
        raise ValueError("No pixels after wrist cut")
    largest = np.argmax(np.bincount(ids.ravel())[1:]) + 1
    result = Image.fromarray(np.where(ids == largest, 255, 0).astype(np.uint8))
    return result, (ax, ay, bx, by)


def main():
    source = DATA / "public" / "hgr"
    output = source / "hgr2b"
    for subdir in ("rgb", "source_skin", "wrist", "proposals", "overlays"):
        (output / subdir).mkdir(parents=True, exist_ok=True)
    rows, skipped = [], []
    with ZipFile(source / ARCHIVES[0]) as images, ZipFile(source / ARCHIVES[1]) as masks, ZipFile(source / ARCHIVES[2]) as marks:
        indexes = [member_index(archive, ext) for archive, ext in [(images, ".jpg"), (masks, ".bmp"), (marks, ".xml")]]
        for stem, image_member in sorted(indexes[0].items()):
            token, language, series, user, repetition = stem.split("_")
            gesture = MAP.get(f"{token}_{language}")
            if gesture is None:
                continue
            try:
                image_bytes = images.read(image_member)
                mask_bytes = masks.read(indexes[1][stem])
                xml = marks.read(indexes[2][stem])
                with Image.open(BytesIO(image_bytes)) as source_rgb, Image.open(BytesIO(mask_bytes)) as source_mask:
                    rgb, skin = source_rgb.convert("RGB"), source_mask.convert("L")
                assert rgb.size == skin.size, "Source image and mask sizes differ"
                mask, wrist = wrist_trim(skin, xml)
                assert set(mask.getdata()) == {0, 255}, "Empty or full proposal"
                assert decode_mask(encode_mask(mask)).tobytes() == mask.tobytes(), "RLE mismatch"
            except (AssertionError, KeyError, ValueError) as error:
                skipped.append({"id": stem, "reason": str(error)})
                continue
            rgb_path = output / "rgb" / f"{stem}.jpg"
            rgb_path.write_bytes(image_bytes)
            (output / "source_skin" / f"{stem}.bmp").write_bytes(mask_bytes)
            (output / "wrist" / f"{stem}.xml").write_bytes(xml)
            proposal_path = output / "proposals" / f"{stem}.png"
            mask.save(proposal_path)
            overlay(rgb, mask).save(output / "overlays" / f"{stem}.png")
            participant = f"HGR2B_{user}"
            rows.append({"id": stem, "label": gesture, "image": rgb_path.relative_to(DATA).as_posix(),
                         "proposal": proposal_path.relative_to(DATA).as_posix(), "source_url": BASE_URL,
                         "source_members": [image_member, indexes[1][stem], indexes[2][stem]],
                         "source_label": f"{token}_{language}", "source_series": series,
                         "source_repetition": int(repetition), "participant": participant,
                         "session": participant, "clip_id": stem, "frame": None,
                         "conditions": "HGR2B controlled green background, flash; still RGB photo",
                         "width": rgb.width, "height": rgb.height, "wrist_points": wrist,
                         "sha256": digest(rgb_path), "dhash": f"{fingerprint(rgb):064x}"})
    save(DATA / "public" / "candidates.json", rows)
    save(EVIDENCE / "public_import.json", {
        "source": BASE_URL, "archives": {name: {"sha256": digest(source / name),
                                               "bytes": (source / name).stat().st_size} for name in ARCHIVES},
        "class_mapping": MAP, "counts": dict(Counter(row["label"] for row in rows)),
        "participant_count": len({row["participant"] for row in rows}),
        "skipped": skipped, "lossless_rle_checks": len(rows), "status": "pending_human_review",
    })
    print("Public candidates:", len(rows), dict(Counter(row["label"] for row in rows)), "skipped", len(skipped))


if __name__ == "__main__":
    main()
