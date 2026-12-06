"""Apply the separately trained pixel segmenter with independent pose checks."""
import numpy as np
from PIL import Image
import torch

from adapt_camera_masks import CameraSegmenter
from gesture_actions import index_tip
from gesture_model import image_tensor,letterbox
from stage02_data import CATEGORIES,ROOT,digest


class CameraDomain:
    def __init__(self,settings,guard):
        self.settings,self.guard=settings,guard
        path=ROOT/settings["weight"]
        if digest(path)!=settings["sha256"]:
            raise ValueError("Camera-domain weights changed")
        payload=torch.load(path,map_location="cuda",weights_only=True)
        self.size=payload["size"]
        self.model=CameraSegmenter().cuda().eval()
        self.model.load_state_dict(payload["model"],strict=True)
        self.classifier=None
        if settings.get("classifier"):
            from final_pose import PoseClassifier
            cfg=settings["classifier"]
            weights=ROOT/cfg["weight"]
            if digest(weights)!=cfg["sha256"]:
                raise ValueError("Pose classifier weights changed")
            self.classifier=PoseClassifier().cuda().eval()
            self.classifier.load_state_dict(torch.load(weights,map_location="cuda",weights_only=True))

    @torch.inference_mode()
    def segment(self,frame,points,*,scale=None):
        crop=self.guard.region(points,frame.size,self.settings["roi_scale"] if scale is None else scale)
        x0,y0,x1,y1=crop
        roi,box=letterbox(frame.crop(crop),self.size)
        q=self.model(image_tensor(roi)[None].cuda())[0,0].sigmoid().cpu().numpy()
        score=Image.fromarray(np.round(q*255).astype(np.uint8)).crop(box).resize((x1-x0,y1-y0),Image.Resampling.BILINEAR)
        full=Image.new("L",frame.size)
        full.paste(score,(x0,y0))
        binary=full.point(lambda p: 255 if p>=round(self.settings["mask_threshold"]*255) else 0)
        return binary

    @torch.inference_mode()
    def segment_upright_index(self, frame, points):
        """Put an oblique index upright in the segmentation crop and undo the transform."""
        direction = points[8] - points[5]
        angle = float(np.degrees(np.arctan2(direction[0], -direction[1])))
        # Skip the retry if the hand itself is clipped or already roughly upright.
        if not 25 <= abs(angle) <= 75 or not np.all((points >= 2) & (points < np.array(frame.size)-2)):
            return None
        cv2 = self.guard.cv2
        rotation = cv2.getRotationMatrix2D((0, 0), angle, 1)
        mapped = cv2.transform(points[None], rotation)[0]
        low, high = mapped.min(axis=0), mapped.max(axis=0)
        # Give the rotated wrist extra context when the original crop is near an edge.
        width = float(max(high - low)) * 2.1
        if width <= 1:
            return None
        scale = self.size / width
        transform = rotation * scale
        transform[:,2] += self.size / 2 - (low + high) * scale / 2
        roi = cv2.warpAffine(np.asarray(frame), transform, (self.size, self.size),
                             flags=cv2.INTER_LINEAR, borderValue=(114,114,114))
        probability = self.model(image_tensor(Image.fromarray(roi))[None].cuda())[0,0].sigmoid().cpu().numpy()
        score = cv2.warpAffine(probability, transform, frame.size,
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        return Image.fromarray((score >= self.settings["mask_threshold"]).astype(np.uint8) * 255)

    @torch.inference_mode()
    def infer(self,frame,tip_config,*,hands=None,raw=None,desktop=False):
        hands=self.guard.tracked_hands(frame) if hands is None else hands
        detail={"landmark_hands":len(hands),"pose":None}
        if len(hands)!=1:
            return [],None,None,"guard_no_hand" if not hands else "conflict",detail
        points,side=hands[0]
        center=points[[0,5,9,13,17]].mean(0)
        span=np.linalg.norm(points[0]-points[9])
        if span>=8:
            detail["track"]=[float(center[0]),float(center[1]),float(span),side]
        ratio = self.settings["fist_ratio"]
        pose=self.guard.gesture(points,ratio)
        folded_index = desktop and pose is None and self.guard.folded_index_fist(points, ratio)
        if folded_index:
            pose = "fist"
            detail["folded_index_fist"] = True
        if desktop:
            detail["roi"] = self.guard.region(points, frame.size, self.settings["roi_scale"])
            detail["landmarks_outside_frame"] = np.flatnonzero(
                ~np.all((points >= 0) & (points < frame.size), axis=1)).tolist()
        confidence=None
        if self.classifier is not None:
            from final_pose import POSES,features
            probabilities=self.classifier(torch.from_numpy(features(points))[None].cuda())[0].softmax(0)
            score,index=probabilities.max(0)
            confidence=float(score)
            detail["class_probabilities"]=dict(zip(POSES,probabilities.tolist()))
            if self.settings["classifier"].get("use_for_decision",True):
                chosen=POSES[int(index)]
                pose=chosen if chosen!="reject" and confidence>=self.settings["classifier"]["threshold"] else None
            else:
                confidence=detail["class_probabilities"].get(pose)
        detail["pose"]=pose
        if not pose:
            return [],None,None,"guard_ambiguous_pose",detail
        raw=self.segment(frame,points) if raw is None else raw
        mask_check = {}
        kept=self.guard.refine(raw,points,pose,mask_check if desktop else None)
        if desktop:
            detail["mask_check"] = mask_check
        # At some scales the tighter crop leaves a low-confidence hole in a fist.
        # Retest the same pixels with more context, retaining the mask threshold
        # and all knuckle/palm checks. Do not combine two fallback decisions.
        if desktop and pose == "fist" and kept is None and not folded_index:
            wider_scale = self.settings["roi_scale"] * (1.8 / 1.55)
            alternate = self.segment(frame, points, scale=wider_scale)
            retry_check = {"roi": self.guard.region(points, frame.size, wider_scale)}
            kept = self.guard.refine(alternate, points, pose, retry_check)
            detail["wider_fist_mask"] = retry_check
            if kept is not None:
                raw = alternate
        if kept is None:
            return [],None,None,"guard_no_agreeing_mask",detail
        tip=None
        if pose=="one":
            tip=index_tip(kept,tip_config["tip_min_aspect"],tip_config["tip_axis_min_up"])
            if tip is None:
                return [],None,None,"unstable_tip",detail
            landmark=points[8]/[frame.width-1,frame.height-1]
            if np.linalg.norm(np.asarray(tip)-landmark)>.055:
                return [],None,None,"tip_disagreement",detail
        # Pose output is a checked geometry decision. Score is mask foreground coverage,
        # and is deliberately not represented as a calibrated gesture probability.
        score=np.count_nonzero(np.asarray(kept))/max(1,np.count_nonzero(np.asarray(raw)))
        detail["mask_component_fraction"]=score
        return [(CATEGORIES[pose],score if confidence is None else confidence,kept)],pose,tip,"gesture",detail
