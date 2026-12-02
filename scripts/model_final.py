"""Freeze, train and evaluate offline without initializing the camera UI."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
import torch

from eval_camera_adaptation import LABELS as CAMERA_LABELS, OLDER, RECENT
from eval_stage04 import geometry
from final_pose import POSES, PoseClassifier, features
from live_gesture import CONFIG, Runtime
from stage02_data import CATEGORIES, DATA, ROOT, SPLITS, digest, fingerprint, load, overlay, save

OUT = ROOT/"artifacts/model_final"
STAGE5 = ROOT/"artifacts/stage05"
STAGE4 = ROOT/"artifacts/stage04"
FROZEN = STAGE4/"private/frozen"
BASE = OUT/"baseline_config.json"


def distance(a,b):
    return bin(a^b).count("1")


def freeze():
    config = load(CONFIG)
    config["camera_domain"].pop("classifier",None)
    save(BASE,config)
    manifest = load(STAGE4/"data_manifest.json")
    for path, sha in manifest["manifests"].items():
        assert digest(FROZEN/path)==sha
    classes = {}
    names = {v:k for k,v in CATEGORIES.items()}
    for split in SPLITS:
        coco=load(FROZEN/f"{split}.json")
        by_id={r["id"]:r["sample_id"] for r in coco["images"]}
        classes.update({by_id[r["image_id"]]:names[r["category_id"]] for r in coco["annotations"]})
    rows=[]
    for r in manifest["samples"]:
        image=DATA/r["image"]
        assert digest(image)==r["image_sha256"]
        if r["mask"]:
            assert digest(DATA/r["mask"])==r["mask_sha256"]
        rows.append({**r,"image":image.relative_to(ROOT).as_posix(),
                     "mask":(DATA/r["mask"]).relative_to(ROOT).as_posix() if r["mask"] else None,
                     "label":classes.get(r["id"],r["role"]), "evaluation_scope":"stage04_reused"})
    ref={r["file"]:r for r in load(STAGE5/"camera_reference_manifest.json")}
    chosen=[]
    excluded=[]
    # Keep camera aliases within their original session, and prioritize reviewed polygon references.
    for key, label in sorted(CAMERA_LABELS.items(),key=lambda pair:pair[0] not in ref):
        session=OLDER if key.endswith("_rgb") else RECENT
        image=STAGE5/"private/sessions"/session/f"{key}.png"
        with Image.open(image) as rgb:
            normalized=ImageOps.mirror(rgb) if session==OLDER else rgb
            dhash=fingerprint(normalized)
        if any(group==session and old_label==label and distance(sig,dhash)<=12
               for group,old_label,sig in chosen):
            excluded.append({"id":key,"reason":"same-session same-label visual hash distance <=12"})
            continue
        chosen.append((session,label,dhash))
        mask=None
        if key in ref:
            mask=STAGE5/"private/adaptation/references"/label/"mask.png"
            assert digest(mask)==ref[key]["reference_sha256"] and digest(image)==ref[key]["source_sha256"]
        rows.append({"id":key,"split":"camera_regression","group":session,"evaluation_scope":"previously_used_camera",
                      "label":label,"image":image.relative_to(ROOT).as_posix(),"mirror_back":session==OLDER,
                      "mask":mask.relative_to(ROOT).as_posix() if mask else None,
                      "image_sha256":digest(image),"mask_sha256":digest(mask) if mask else None,
                      "dhash":f"{dhash:064x}"})
    used={r["image_sha256"] for r in rows}
    for filename, split in (("local_extra.json","camera_regression"),("independent_extra.json","independent"),
                            ("independent_fallback_extra.json","independent")):
        path=OUT/filename
        if path.is_file():
            for row in load(path):
                sha=digest(ROOT/row["image"])
                if sha in used:
                    excluded.append({"id":row["id"],"reason":"duplicate RGB hash"})
                    continue
                assert sha==row["image_sha256"]
                with Image.open(ROOT/row["image"]) as img:
                    dhash=fingerprint(img)
                if any(old.get("dhash") and distance(int(old["dhash"],16),dhash)<=12
                       and (old["split"]!=split or (old["group"]==row["group"] and old["label"]==row["label"]))
                       for old in rows):
                    excluded.append({"id":row["id"],"reason":"near duplicate RGB"})
                    continue
                used.add(sha)
                rows.append({**row,"split":split,"evaluation_scope":split,"dhash":f"{dhash:064x}",
                             "mask_sha256":digest(ROOT/row["mask"]) if row.get("mask") else None})
    for a,b in combinations(rows,2):
        if a["split"]!=b["split"]:
            assert a["group"]!=b["group"] and a["image_sha256"]!=b["image_sha256"]
            if "dhash" in a and "dhash" in b:
                assert distance(int(a["dhash"],16),int(b["dhash"],16))>6
    save(OUT/"data_manifest.json",{"samples":rows,"excluded":excluded,
        "sources":{"stage04":digest(STAGE4/"data_manifest.json"),"camera_references":digest(STAGE5/"camera_reference_manifest.json"),
                   "camera_original_training":digest(STAGE5/"camera_mask_training.json")},
        "counts":{s:dict(Counter(r["label"] for r in rows if r["split"]==s)) for s in sorted({r["split"] for r in rows})}})
    print("Frozen records",len(rows),"filtered",len(excluded))


def read(row):
    source=ROOT/row["image"]
    assert digest(source)==row["image_sha256"]
    with Image.open(source) as opened:
        rgb=opened.convert("RGB")
    if row.get("mirror_back"):
        rgb=ImageOps.mirror(rgb)
    truth=None
    if row.get("mask"):
        assert digest(ROOT/row["mask"])==row["mask_sha256"]
        with Image.open(ROOT/row["mask"]) as img:
            truth=img.convert("L")
        assert truth.size==rgb.size and set(truth.getdata())=={0,255}
    return rgb,truth


class Evaluator:
    def __init__(self,settings,samples):
        self.runtime=Runtime(settings)
        self.config=settings
        self.items=[]
        for row in samples:
            rgb,truth=read(row)
            hands=self.runtime.guard.tracked_hands(rgb)
            raw=self.runtime.domain.segment(rgb,hands[0][0]) if len(hands)==1 else None
            self.items.append((row,rgb,truth,hands,raw))

    def evaluate(self,name,files=False):
        records=[]
        for row,rgb,truth,hands,raw in self.items:
            pred, label, tip, state, details=self.runtime.domain.infer(rgb,self.config,hands=hands,raw=raw)
            mask=pred[0][2] if pred else None
            zeros=dict(iou=0.,dice=0.,boundary_f1=0.)
            record={"id":row["id"],"split":row["split"],"label":row["label"],"predicted":label or "reject",
                    "located":len(hands)==1,"state":state,"tip_valid":tip is not None,
                    "roi_pose":details.get("pose"),
                    "confidence":pred[0][1] if pred else None}
            if truth is not None:
                record["raw_geometry"]=geometry(truth,raw,2) if raw is not None else zeros
                record["geometry"]=geometry(truth,mask,2) if mask is not None else zeros
            records.append(record)
            if files:
                folder=OUT/"private/examples"/name/row["split"]/row["id"]
                folder.mkdir(parents=True,exist_ok=True)
                rgb.save(folder/"rgb.png")
                if truth is not None:
                    truth.save(folder/"truth.png")
                if mask is not None:
                    mask.save(folder/"predicted.png")
                elif raw is not None:
                    raw.save(folder/"rejected_raw_mask.png")
                (overlay(rgb,mask) if mask else rgb).save(folder/"overlay.png")
                save(folder/"prediction.json",record)
        return {"records":records,"by_split":{s:metrics([r for r in records if r["split"]==s])
                    for s in sorted({r["split"] for r in records})}}


def metrics(rows):
    confusion={k:dict.fromkeys(POSES,0) for k in (*POSES[1:],"empty","hard")}
    for r in rows:
        confusion[r["label"]][r["predicted"]]+=1
    per={}
    for k in POSES[1:]:
        actual=[r for r in rows if r["label"]==k]
        gt=[r for r in actual if "geometry" in r]
        tp=confusion[k][k]
        n_pred=sum(v[k] for v in confusion.values())
        per[k]={"n":len(actual),"correct":tp,"located":sum(r["located"] for r in actual),
                "precision":tp/n_pred if n_pred else None,"recall":tp/len(actual) if actual else None,
                "mask_n":len(gt),"joint_iou50":sum(r["predicted"]==k and r["geometry"]["iou"]>=.5 for r in gt)}
        for name in ("raw_geometry","geometry"):
            for field in ("iou","boundary_f1"):
                per[k][f"{name}_{field}"]=sum(r[name][field] for r in gt)/len(gt) if gt else None
    return {"per_class":per,"confusion":confusion,
            "negative":{k:{"n":sum(confusion[k].values()),"false":sum(confusion[k][q] for q in POSES[1:])}
                        for k in ("empty","hard")}}


def training():
    data=load(OUT/"data_manifest.json")
    rows=[r for r in data["samples"] if r["split"] in ("train","val")]
    evaluator=Evaluator(load(BASE),rows)
    save(OUT/"baseline_validation.json",evaluator.evaluate("baseline"))
    feats=defaultdict(list)
    label_counts=Counter()
    skipped=[]
    for row,_,_,hands,_ in evaluator.items:
        if row["split"]!="train":
            continue
        if row["label"]=="empty" or len(hands)!=1:
            skipped.append(row["id"])
            continue
        kind="reject" if row["label"]=="hard" else row["label"]
        feats[kind].append(features(hands[0][0]))
        label_counts[kind]+=1
    x=torch.tensor(np.stack([xx for k in POSES for xx in feats[k]]),device="cuda")
    y=torch.tensor([i for i,k in enumerate(POSES) for _ in feats[k]],device="cuda")
    val_pairs=[(features(hands[0][0]),POSES.index("reject" if row["label"]=="hard" else row["label"]))
               for row,_,_,hands,_ in evaluator.items if row["split"]=="val" and row["label"]!="empty" and len(hands)==1]
    val_x=torch.tensor(np.stack([pair[0] for pair in val_pairs]),device="cuda")
    val_y=torch.tensor([pair[1] for pair in val_pairs],device="cuda")
    weight=torch.tensor([len(y)/(len(POSES)*len(feats[k])) for k in POSES],device="cuda")
    model=PoseClassifier().cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.003)
    history=[]
    checkpoints={}
    start=perf_counter()
    for epoch in range(1,81):
        model.train()
        perm=torch.randperm(len(x),device="cuda")
        losses=[]
        for ids in perm.split(16):
            noisy=x[ids]+.018*torch.randn_like(x[ids])
            loss=torch.nn.functional.cross_entropy(model(noisy),y[ids],weight=weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            train_correct=int((model(x).argmax(1)==y).sum())
            val_correct=int((model(val_x).argmax(1)==val_y).sum())
        entry={"epoch":epoch,"loss":float(np.mean(losses)),"train_region_correct":train_correct,
               "train_region_total":len(y),"val_region_correct":val_correct,"val_region_total":len(val_y)}
        if epoch%10==0:
            checkpoints[epoch]={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        history.append(entry)
        print(epoch,round(entry["loss"],4),flush=True)
    folder=OUT/"private/weights"
    folder.mkdir(parents=True,exist_ok=True)
    validation=Evaluator(load(BASE),[r for r in rows if r["split"]=="val"])
    validation.runtime.domain.classifier=model.eval()
    sweep=[]
    for epoch,state in checkpoints.items():
        model.load_state_dict(state)
        for threshold in (.55,.65,.75,.85):
            validation.runtime.domain.settings["classifier"]={"threshold":threshold}
            outcome=validation.evaluate("sweep")["by_split"]["val"]
            correct=sum(q["joint_iou50"] for q in outcome["per_class"].values())
            false=sum(q["false"] for q in outcome["negative"].values())
            sweep.append({"epoch":epoch,"threshold":threshold,"correct_iou50":correct,"false":false,
                         "correct_labels":sum(q["correct"] for q in outcome["per_class"].values())})
    best=max(sweep,key=lambda r:(r["correct_iou50"]-r["false"],-r["false"],r["correct_labels"],-r["epoch"]))
    path=folder/"hand_pose.pt"
    torch.save(checkpoints[best["epoch"]],path)
    config=load(BASE)
    config["camera_domain"]["classifier"]={"weight":path.relative_to(ROOT).as_posix(),"sha256":digest(path),
                                         "threshold":best["threshold"]}
    save(OUT/"candidate_config.json",config)
    save(OUT/"training.json",{"epochs":80,"seed":27,"seconds":perf_counter()-start,"classes_trained":label_counts,
        "skipped_no_unique_hand_or_empty":skipped,"config":{"optimizer":"AdamW","lr":.003,"batch":16,"noise_std":.018},
        "history":history,"validation_sweep":sweep,"locked":best,"sha256":digest(path),
        "validation_rule":"maximize joint correct minus negative false, then fewer false, then class correct, then earlier checkpoint"})
    print("locked",best,flush=True)


def evaluate():
    rows=[r for r in load(OUT/"data_manifest.json")["samples"] if r["split"]!="train"]
    baseline=Evaluator(load(BASE),rows)
    base_result=baseline.evaluate("baseline",True)
    baseline.config=load(OUT/"candidate_config.json")
    # Keep the exact same RGB, hand localizations and segmentation inputs.
    baseline.runtime.domain=Runtime(baseline.config).domain
    new_result=baseline.evaluate("candidate",True)
    results={"baseline":base_result,"candidate":new_result}
    recommendation=OUT/"recommended_config.json"
    if recommendation.is_file():
        baseline.config=load(recommendation)
        baseline.runtime.domain=Runtime(baseline.config).domain
        result=baseline.evaluate("recommended")
        for old,new in zip(base_result["records"],result["records"]):
            assert {k:v for k,v in old.items() if k!="confidence"}=={k:v for k,v in new.items() if k!="confidence"}
        results["recommended"]=result
    save(OUT/"metrics.json",results)
    print({m:{s:{k:v["correct"] for k,v in t["per_class"].items()} for s,t in r["by_split"].items()}
           for m,r in (("baseline",base_result),("candidate",new_result))})


def predict(path,output,config):
    runtime=Runtime(load(config))
    with Image.open(path) as image:
        rgb=image.convert("RGB")
    candidates,_,label,tip,state=runtime.infer(rgb)
    output.mkdir(parents=True,exist_ok=True)
    visual=rgb
    instances=[]
    for i,(category,score,mask) in enumerate(candidates):
        assert mask.size==rgb.size and set(mask.getdata())=={0,255}
        name=f"mask_{i}.png"
        mask.save(output/name)
        visual=overlay(visual,mask)
        instances.append({"class":label,"category_id":category,"score":score,"mask":name})
    visual.save(output/"overlay.png")
    payload={"image":str(path),"size":rgb.size,"state":state,"tip":tip,"instances":instances,
             "score_kind":runtime.raw_evidence["score_kind"]}
    save(output/"prediction.json",payload)
    print(payload)


if __name__=="__main__":
    from pathlib import Path
    cli=argparse.ArgumentParser()
    sub=cli.add_subparsers(dest="mode",required=True)
    for mode in ("freeze","train","evaluate"):
        sub.add_parser(mode)
    p=sub.add_parser("predict")
    p.add_argument("image",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--config",type=Path,default=OUT/"recommended_config.json")
    args=cli.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(27)
    {"freeze":freeze,"train":training,"evaluate":evaluate,
     "predict":lambda:predict(args.image,args.output,args.config)}[args.mode]()
