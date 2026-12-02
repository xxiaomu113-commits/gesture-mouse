"""Compare the locked segmenter and deployment guard on saved debug frames."""
import argparse

from PIL import Image, ImageOps

from live_gesture import CONFIG, ROOT, Runtime
from stage02_data import load, overlay, save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("session")
    args = parser.parse_args()
    directory = ROOT / args.session
    out = directory / "guard_replay"
    out.mkdir(exist_ok=True)
    config = load(CONFIG)
    runtime = Runtime(config)
    rows = []
    snapshots = [(path, bool(config["mirror"])) for path in directory.glob("*_rgb.png")]
    snapshots += [(path, False) for path in directory.glob("*_native.png")]
    for source, mirrored in sorted(snapshots):
        with Image.open(source) as original:
            image = ImageOps.mirror(original.convert("RGB")) if mirrored else original.convert("RGB")
        raw, slots, probability_masks = runtime.network(image, raw_masks=True)
        checked, _, label, tip, reason = runtime.infer(image)
        stem = source.stem.removesuffix("_rgb").removesuffix("_native")
        result = image
        for i, mask in enumerate(probability_masks):
            mask.save(out/f"{stem}_slot_{i}_prob.png")
        for i, (_,_, mask) in enumerate(checked):
            mask.save(out/f"{stem}_checked_{i}.png")
            result = overlay(result,mask)
        result.save(out/f"{stem}_checked_overlay.png")
        row = {"file": source.name, "raw_candidates": [key for key,_,_ in raw], "raw_slots": slots,
               "guard": runtime.raw_evidence, "deployment_label":label, "reason":reason, "tip":tip}
        rows.append(row)
        print(stem, row["raw_candidates"], runtime.raw_evidence["landmark_hands"],
              runtime.raw_evidence["pose"], label, reason)
    save(out/"comparison.json",rows)


if __name__ == "__main__":
    main()
