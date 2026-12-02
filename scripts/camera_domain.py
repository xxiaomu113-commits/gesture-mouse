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
    def segment(self,frame,points):
        crop=self.guard.region(points,frame.size,self.settings["roi_scale"])
        x0,y0,x1,y1=crop
        roi,box=letterbox(frame.crop(crop),self.size)
        q=self.model(image_tensor(roi)[None].cuda())[0,0].sigmoid().cpu().numpy()
        score=Image.fromarray(np.round(q*255).astype(np.uint8)).crop(box).resize((x1-x0,y1-y0),Image.Resampling.BILINEAR)
        full=Image.new("L",frame.size)
        full.paste(score,(x0,y0))
        binary=full.point(lambda p: 255 if p>=round(self.settings["mask_threshold"]*255) else 0)
        return binary

    @torch.inference_mode()
    def infer(self,frame,tip_config,*,hands=None,raw=None):
        hands=self.guard.tracked_hands(frame) if hands is None else hands
        detail={"landmark_hands":len(hands),"pose":None}
        if len(hands)!=1:
            return [],None,None,"guard_no_hand" if not hands else "conflict",detail
        points,side=hands[0]
        center=points[[0,5,9,13,17]].mean(0)
        span=np.linalg.norm(points[0]-points[9])
        if span>=8:
            detail["track"]=[float(center[0]),float(center[1]),float(span),side]
        pose=self.guard.gesture(points,self.settings["fist_ratio"])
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
        kept=self.guard.refine(raw,points,pose)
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
