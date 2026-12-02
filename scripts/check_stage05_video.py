"""Check a local demo's duration and decoded frames and save timestamps for human coverage review."""
import argparse
from math import isfinite
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

import cv2

from stage02_data import ROOT, digest, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    directory=ROOT/"artifacts/stage05/private"
    directory.mkdir(parents=True,exist_ok=True)
    from os.path import relpath
    with NamedTemporaryFile(dir=directory,suffix=args.video.suffix,delete=False) as temp:
        path=Path(temp.name)
    try:
        shutil.copyfile(args.video,path)
        return inspect(relpath(path),args)
    finally:
        path.unlink(missing_ok=True)


def inspect(path,args):
    cap = cv2.VideoCapture(str(path))
    frames, last_ms, dimensions = 0, 0, None
    try:
        if not cap.isOpened():
            raise ValueError("Video cannot be opened.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        declared = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames += 1
            last_ms = max(last_ms,cap.get(cv2.CAP_PROP_POS_MSEC))
            dimensions = [frame.shape[1],frame.shape[0]]
    finally:
        cap.release()
    if not frames or not isfinite(fps) or fps <= 0:
        raise ValueError("Missing decoded video or usable FPS.")
    duration = last_ms/1000 + 1/fps if last_ms > 0 else frames/fps
    passed = 10 <= duration <= 120 and (not declared or frames >= declared-1)
    save(args.output, {"video":str(args.video),"sha256":digest(args.video),"fps":fps,
         "declared_frames":declared,"decoded_frames":frames,"dimensions":dimensions,
         "duration_seconds":duration,"technical_check":passed,
         "action_coverage":"requires visual review of contour preview and controlled window"})
    print(f"{frames} decoded frames, {duration:.2f}s, technical check {passed}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
