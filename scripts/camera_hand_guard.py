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
    def region(points, size, scale):
        low, high = points.min(0),points.max(0)
        x,y = (low+high)/2
        margin = max(high-low)*scale/2
        return (max(0,round(x-margin)),max(0,round(y-margin)),
                min(size[0],round(x+margin)),min(size[1],round(y+margin)))

    def refine(self, mask, points, pose):
        w,h = mask.size
        x0,y0,x1,y1 = self.region(points, mask.size, 1.35)
        if x1 <= x0 or y1 <= y0:
            return None
        binary = np.asarray(mask, dtype=np.uint8)
        n, labels, stats, _ = self.cv2.connectedComponentsWithStats(binary[y0:y1,x0:x1], connectivity=8)
        if n <= 1:
            return None
        palm = np.mean(points[[0,5,9,13,17]],0)
        index = int(np.argmax(stats[1:, self.cv2.CC_STAT_AREA]))+1
        component = labels == index
        area = int(component.sum())
        if area < 70 or area < .65*np.count_nonzero(binary):
            return None
        def covers(point):
            x,y = np.round(point).astype(int) - (x0,y0)
            return (0 <= x < x1-x0 and 0 <= y < y1-y0
                    and bool(component[max(0,y-3):y+4,max(0,x-3):x+4].any()))
        if not covers(palm):
            return None
        required = {"one":(8,), "peace":(8,12), "palm":(4,8,12,16,20), "fist":(6,10,14,18)}
        if not all(covers(points[i]) for i in required[pose]):
            return None
        if pose == "peace":
            gap = (points[8]+points[12])/2
            if covers(gap):
                return None
        result = np.zeros((h,w),dtype=np.uint8)
        result[y0:y1,x0:x1] = component.astype(np.uint8)*255
        return Image.fromarray(result)
