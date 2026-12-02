"""Offline comparison of the saved event stream and separately saved RGB samples."""
from collections import Counter
from itertools import groupby
import importlib.util
import json
import sys

from PIL import Image, ImageOps

from gesture_actions import Controller
from live_gesture import CONFIG, PRIVATE, STAGE, Runtime
from stage02_data import digest, load, overlay, save

SESSION = PRIVATE/"sessions/20261201T121331_cf3134e0"
OUT = PRIVATE/"offline_regression"
FOCUS = ("click_near","click_far","joined_two","palm_near")


def replay(events, controller, assume_continuity=False):
    counts, details = {}, []
    for row in events:
        kind = row["type"]
        if kind in ("segment_start","segment_end","pause","close","camera_disconnect","error"):
            controller.reset()
        if kind != "frame" or not row.get("segment"):
            continue
        segment=row["segment"]
        if row["state"]=="stale_frame":
            controller.reset()
            continue
        known=row.get("diagnostic",{}).get("track")
        if assume_continuity and segment=="click_near" and row["diagnostic"]["landmark_hands"]==1:
            known=(240,300,60,"synthetic")
        actions=(controller.step(row["t"],row["label"],row["tip"],track=known,state=row["state"])
                 if isinstance(controller,Controller) else controller.step(row["t"],row["label"],row["tip"]))
        counts.setdefault(segment,Counter()).update(a.kind for a in actions)
        details.extend({"id":row["id"],"t":row["t"],"kind":a.kind,"segment":segment} for a in actions)
    return counts,details


def continuity_assertions(config):
    anchor=(240,300,60,"Left")
    def play(interrupt=None, replacement=None, initial=True, delay=0):
        c=Controller(config)
        if initial:
            for n in range(6):
                c.step(n*.04,"one",(.4,.3),track=anchor,state="gesture")
        if interrupt=="pause":
            c.reset()
        elif interrupt:
            c.step(.24,None,track=anchor if interrupt=="unstable_tip" else None,state=interrupt)
        result=[]
        for n in range(16):
            if n<2 and interrupt=="unstable_tip":
                result+=c.step(.28+n*.04,None,track=anchor,state="guard_ambiguous_pose")
            else:
                result+=c.step(.28+n*.04+delay,"fist",track=replacement or anchor,state="gesture")
        return sum(a.kind=="click" for a in result)
    cases={
        "same hand short uncertain transition, sustained fist":play("unstable_tip"),
        "startup fist":play(initial=False),
        "hand leaves and enters":play("guard_no_hand"),
        "multiple hands":play("conflict"),
        "track changes":play("unstable_tip",(450,300,60,"Left")),
        "handedness changes":play("unstable_tip",(240,300,60,"Right")),
        "pause":play("pause"),
        "dropped frames":play("unstable_tip",delay=.5),
    }
    assert list(cases.values())==[1,0,0,0,0,0,0,0]
    return cases


def images(config):
    runtime=Runtime(config)
    out=OUT/"images"
    out.mkdir(exist_ok=True)
    result=[]
    for path in sorted(SESSION.glob("*_native.png")):
        name=path.stem.removesuffix("_native")
        meta=load(SESSION/f"{name}_diagnostic.json")
        with Image.open(path) as source:
            image=source.convert("RGB")
        preds,_,label,tip,state=runtime.infer(image)
        canvas=ImageOps.mirror(image) if config["mirror"] else image
        exact=[]
        for i,(_,_,mask) in enumerate(preds):
            rendered=ImageOps.mirror(mask) if config["mirror"] else mask
            saved=SESSION/f"{name}_accepted_{i}.png"
            if saved.exists():
                with Image.open(saved) as previous:
                    exact.append(rendered.tobytes()==previous.tobytes())
            canvas=overlay(canvas,rendered)
        canvas.save(out/f"{name}_overlay.png")
        result.append({"file":path.name,"t":meta["t"],"before":meta["label"],"after":label,
                       "state":state,"tip_valid":tip is not None,"native_track":runtime.raw_evidence.get("track"),
                       "mask_equal_pixels":exact})
    return result


def main():
    config=load(CONFIG)
    old_spec=importlib.util.spec_from_file_location("old_stage05_actions",OUT/"gesture_actions_before.py")
    old=importlib.util.module_from_spec(old_spec)
    sys.modules[old_spec.name]=old
    old_spec.loader.exec_module(old)
    events=[json.loads(row) for row in (SESSION/"events.jsonl").read_text(encoding="utf-8").splitlines()]
    originals={}
    for row in events:
        if row["type"]=="frame" and row.get("segment"):
            originals.setdefault(row["segment"],Counter()).update(a["kind"] for a in row["actions"])
    before,_=replay(events,old.Controller(load(STAGE/"config_before_offline_regression.json")))
    after,_=replay(events,Controller(config))
    proxy,_=replay(events,Controller(config),True)
    assert before==originals
    assert after["joined_two"]["move"]==0 and after["palm_near"]["scroll_up"]==0
    assert after["click_near"]["click"]==after["click_far"]["click"]==0
    assert proxy["click_near"]["click"]==1 and proxy["click_far"]["click"]==0
    for s,k in (("one_near","move"),("one_far","move"),("peace_near","scroll_up"),("palm_far","scroll_down")):
        assert after[s][k]>0
    fault={}
    for segment in FOCUS:
        frames=[r for r in events if r["type"]=="frame" and r["segment"]==segment]
        phases=[]
        for labels,group in groupby(frames,lambda r:(r["label"],r["state"],r["tip"] is not None)):
            g=list(group)
            phases.append({"start":g[0]["t"],"end":g[-1]["t"],"frames":len(g),
                           "label":labels[0],"state":labels[1],"tip_valid":labels[2]})
        fault[segment]={"phases":phases,"key_frames":[r for r in frames if any(
            a["kind"]==("move" if segment=="joined_two" else "scroll_up") for a in r["actions"])]}
    checks=continuity_assertions(config)
    picture=images(config)
    assert all(r["before"]==r["after"] and all(r["mask_equal_pixels"]) for r in picture)
    save(STAGE/"offline_regression.json",{"before":before,"after":after,"faults":fault,
         "synthetic_continuity_clicks":{k:proxy[k]["click"] for k in FOCUS},"safety_checks":checks,
         "image_replay":picture,"session_report_sha256":digest(SESSION/"report.json"),
         "event_sha256":digest(SESSION/"events.jsonl"),"config_sha256":digest(CONFIG)})
    print("exact original event replay",len(originals),"segments; images",len(picture),
          "matched binary masks",sum(len(r["mask_equal_pixels"]) for r in picture))
    for s in (*FOCUS,"one_near","one_far","peace_near","palm_far"):
        print(s,dict(before[s]),"->",dict(after[s]))
    print("conditional proxy click near:",proxy["click_near"]["click"],"security cases",checks)


if __name__=="__main__":
    main()
