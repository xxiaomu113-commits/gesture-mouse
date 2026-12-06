"""Independent hand geometry checks for camera deployment."""
import math

import numpy as np
from PIL import Image


class HandGuard:
    def __init__(self, asset):
        import cv2
        import mediapipe as mp

        self.cv2, self.mp = cv2, mp
        vision = mp.tasks.vision
        self.detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=asset.read_bytes()),
            num_hands=2))

    def hands(self, frame):
        arr = np.ascontiguousarray(frame, dtype=np.uint8)
        result = self.detector.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=arr))
        return [np.array([(p.x*frame.width, p.y*frame.height) for p in hand])
                for hand in result.hand_landmarks]

    def tracked_hands(self, frame):
        arr = np.ascontiguousarray(frame, dtype=np.uint8)
        result = self.detector.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=arr))
        return [(np.array([(p.x*frame.width,p.y*frame.height) for p in hand]), side[0].category_name)
                for hand,side in zip(result.hand_landmarks,result.handedness)]

    @staticmethod
    def gesture(points, fist_ratio=None):
        wrist = points[0]
        extended = []
        curled = []
        ratios = []
        for start in (5,9,13,17):
            a,b,c,d = points[start:start+4]
            first, last = b-a, d-c
            cosine = np.dot(first,last) / max(1e-6,np.linalg.norm(first)*np.linalg.norm(last))
            ratio = np.linalg.norm(d-wrist) / max(1,np.linalg.norm(b-wrist))
            ratios.append(float(ratio))
            extended.append(bool(cosine > .65 and ratio > 1.13))
            curled.append(bool(cosine < .35 or ratio < 1.02))
        digits = tuple(extended)
        if digits == (True,False,False,False) and all(curled[1:]):
            return "one"
        if digits == (True,True,False,False) and all(curled[2:]):
            a,b = points[8]-points[5],points[12]-points[9]
            cosine = np.dot(a,b)/max(1e-6,np.linalg.norm(a)*np.linalg.norm(b))
            spread = math.degrees(math.acos(float(np.clip(cosine,-1,1))))
            if spread >= 15:
                return "peace"
        if all(extended) and np.linalg.norm(points[4]-points[5]) > .42*np.linalg.norm(points[5]-points[17]):
            return "palm"
        if all(curled) and (fist_ratio is None or max(ratios)<fist_ratio):
            return "fist"
        return None

    @staticmethod
    def folded_index_fist(points, fist_ratio):
        """Check a folded index whose wrist distance overstates its extension."""
        wrist = points[0]
        palm_width = np.linalg.norm(points[5] - points[17])
        # An exposed thumb is ambiguous here. The desktop thumbs-up check runs first.
        if palm_width < 8 or np.linalg.norm(points[4] - points[5]) > .60 * palm_width:
            return False
        digits = points[5:].reshape(4, 4, 2)
        wrist_reach = np.linalg.norm(digits[:, 3] - wrist, axis=1) / np.maximum(
            1, np.linalg.norm(digits[:, 1] - wrist, axis=1))
        if not (fist_ratio <= wrist_reach[0] < .96 and np.all(wrist_reach[1:] < fist_ratio)):
            return False
        proximal, middle, distal = np.diff(digits[0], axis=0)
        lengths = np.linalg.norm((proximal, middle, distal), axis=1)
        alignment = np.dot(proximal, distal) / max(1e-6, lengths[0] * lengths[2])
        arc_ratio = np.linalg.norm(digits[0, 3] - digits[0, 0]) / max(1, lengths.sum())
        return bool(alignment < -.65 and arc_ratio < .56)

    @staticmethod
    def region(points, size, scale):
        low, high = points.min(0),points.max(0)
        x,y = (low+high)/2
        margin = max(high-low)*scale/2
        return (max(0,round(x-margin)),max(0,round(y-margin)),
                min(size[0],round(x+margin)),min(size[1],round(y+margin)))

    def refine(self, mask, points, pose, detail=None):
        if detail is None:
            detail = {}
        w,h = mask.size
        x0,y0,x1,y1 = self.region(points, mask.size, 1.35)
        detail["refine_roi"] = [x0,y0,x1,y1]
        if x1 <= x0 or y1 <= y0:
            detail["rejection"] = "invalid_roi"
            return None
        binary = np.asarray(mask, dtype=np.uint8)
        n, labels, stats, _ = self.cv2.connectedComponentsWithStats(binary[y0:y1,x0:x1], connectivity=8)
        if n <= 1:
            detail["rejection"] = "no_foreground_component"
            return None
        palm = np.mean(points[[0,5,9,13,17]],0)
        index = int(np.argmax(stats[1:, self.cv2.CC_STAT_AREA]))+1
        component = labels == index
        area = int(component.sum())
        raw_area = int(np.count_nonzero(binary))
        detail.update(raw_area=raw_area, component_area=area)
        def covers(point):
            x,y = np.round(point).astype(int) - (x0,y0)
            return (0 <= x < x1-x0 and 0 <= y < y1-y0
                    and bool(component[max(0,y-3):y+4,max(0,x-3):x+4].any()))
        if pose == "spread_three":
            detail["tip_coverage"] = {name: covers(points[i]) for name, i in
                                      (("index", 8), ("middle", 12), ("ring", 16))}
            gaps = detail["gap_coverage"] = {}
            for name, a, b in (("index_middle", 8, 12), ("middle_ring", 12, 16)):
                # A 7x7 neighborhood touching either finger does not fill the gap.
                # Check the central part of the line across the actual finger separation.
                first, last = points[a], points[b]
                sample = first + np.linspace(.36, .64, num=9)[:, None] * (last - first)
                xy = np.unique(np.round(sample).astype(int) - [x0, y0], axis=0)
                center = np.round((first + last) / 2).astype(int) - [x0, y0]
                background = sum(0 <= x < x1-x0 and 0 <= y < y1-y0 and not component[y, x] for x, y in xy)
                x, y = center
                gaps[name] = {"nearby_foreground": covers((first + last)/2), "center_foreground": bool(
                    0 <= x < x1-x0 and 0 <= y < y1-y0 and component[y, x]),
                    "background_pixels": int(background), "sample_pixels": len(xy),
                    "filled": not bool(background >= 2 and 2 * background >= len(xy))}
        if area < 70 or area < .65 * raw_area:
            detail["rejection"] = "fragmented_foreground"
            return None
        if not covers(palm):
            detail["rejection"] = "palm_uncovered"
            return None
        required = {"one":(8,), "peace":(8,12), "palm":(4,8,12,16,20),
                    "fist":(6,10,14,18), "spread_three":(8,12,16)}
        missing = [i for i in required[pose] if not covers(points[i])]
        if missing:
            detail.update(rejection="landmarks_uncovered", missing_landmarks=missing)
            return None
        if pose == "spread_three":
            filled = [name for name, check in gaps.items() if check["filled"]]
            if filled:
                detail.update(rejection="spread_three_gap_filled", filled_gaps=filled)
                return None
        if pose == "peace":
            tips = required[pose]
            if any(covers((points[a]+points[b])/2) for a,b in zip(tips, tips[1:])):
                detail["rejection"] = f"{pose}_gap_filled"
                return None
        result = np.zeros((h,w),dtype=np.uint8)
        result[y0:y1,x0:x1] = component.astype(np.uint8)*255
        return Image.fromarray(result)
