"""Evaluate the camera candidate on existing debug material only."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from adapt_camera_masks import OUT, OLDER, RECENT, STAGE
from camera_domain import CameraDomain
from gesture_actions import Controller
from live_gesture import CONFIG, Runtime
from stage02_data import digest,load,overlay,save

LABELS={
 "click_near_early_native":"one","click_near_mid_native":"one","click_near_late_native":"one",
 "empty_early_native":"empty","empty_mid_native":"empty",
 "half_open_early_native":"hard","half_open_mid_native":"hard",
 "joined_two_early_native":"hard","joined_two_mid_native":"hard",
 "one_near_early_native":"one","one_near_mid_native":"one",
 "palm_near_early_native":"peace","palm_near_mid_native":"palm",
 "peace_near_early_native":"fist","peace_near_mid_native":"peace",
 "release_early_native":"empty","release_mid_native":"empty",
 "release_peace_action_rgb":"palm",
 "peace_far_low_confidence_or_empty_mask_no_action_rgb":"fist",
 "one_far_low_confidence_or_empty_mask_no_action_rgb":"one",
}


def iou(a,b):
    a,b=np.asarray(a)>0,np.asarray(b)>0
    return float((a&b).sum()/max(1,(a|b).sum()))


def main():
    config=load(CONFIG)
    config.pop("camera_domain",None)
    runtime=Runtime(config)
    weight=OUT/"camera_mask.pt"
    settings={"weight":weight.relative_to(STAGE.parents[1]).as_posix(),"sha256":digest(weight),
              "roi_scale":1.55,"mask_threshold":.5,"fist_ratio":.82}
    model=CameraDomain(settings,runtime.guard)
    reference={row["file"]:row["class"] for row in load(STAGE/"camera_reference_manifest.json")}
    out=OUT/"evaluation"
    out.mkdir(exist_ok=True)
    rows=[]
    representative={}
    for key,expected in LABELS.items():
        session=OLDER if key.endswith("_rgb") else RECENT
        source=STAGE/"private/sessions"/session/f"{key}.png"
        with Image.open(source) as opened:
            image=opened.convert("RGB")
        if session==OLDER:
            image=ImageOps.mirror(image)
        old,slots,old_label,_,old_status=runtime.infer(image)
        new,label,tip,state,_=model.infer(image,config)
        folder=out/key
        folder.mkdir(exist_ok=True)
        image.save(folder/"original.png")
        for name,candidates in (("old",old),("new",new)):
            visual=image
            for n,(_,_,mask) in enumerate(candidates):
                mask.save(folder/f"{name}_mask_{n}.png")
                visual=overlay(visual,mask)
            visual.save(folder/f"{name}_overlay.png")
        ref_iou,raw_old=None,None
        if key in reference:
            with Image.open(OUT/"references"/reference[key]/"mask.png") as target:
                ref_iou=iou(new[0][2],target) if new else 0
                _,_,legacy=runtime.network(image,raw_masks=True)
                raw_old=max(iou(prob.point(lambda p:255 if p>=102 else 0),target) for prob in legacy)
        ok=label==expected if expected not in ("empty","hard") else label is None
        if ok and new and expected not in representative:
            representative[expected]=(label,tip)
        rows.append({"sample":key,"sha256":digest(source),"session":session,"actual_rgb_label":expected,
                     "old_output":old_label,"old_state":old_status,"new_output":label,"new_state":state,
                     "reference_iou":ref_iou,"old_best_raw_slot_iou":raw_old,"pass":ok})
        print(key,expected,old_label,label,state,ref_iou,flush=True)
    c=Controller(config)
    actions={}
    for i,kind in enumerate(("one","fist","peace","palm")):
        label,tip=representative.get(kind,(None,None))
        actions[kind]=[a.kind for j in range(8) for a in c.step(i*.4+j*.05,label,tip)]
    save(STAGE/"camera_adaptation_comparison.json",{"scope":"debug reuse, not independent",
         "settings":settings,"samples":rows,"held_frame_controller_actions":actions,
         "all_four_action_types":all(actions.values())})
    print(actions)


if __name__=="__main__":
    main()
