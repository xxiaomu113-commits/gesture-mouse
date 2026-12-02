"""Run offline recording checks or inspect a sealed click-only session."""
import argparse
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from PIL import Image, ImageOps

from click_diagnostics import CLICK_PLAN, ClickDiagnostics
from gesture_actions import Controller
from live_gesture import CONFIG, PRIVATE, STAGE
from regress_stage05 import SESSION, continuity_assertions
from stage02_data import load, save


def audit(path, events_path=None):
    events = {}
    if events_path:
        for line in events_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["type"] == "frame" and row.get("segment"):
                events[row["id"]] = row
    with ZipFile(path) as z:
        assert z.testzip() is None
        index = json.loads(z.read("index.json"))
        frames = index["frames"]
        assert all(a["id"] < b["id"] and a["t"] < b["t"] for a,b in zip(frames,frames[1:]))
        if events_path:
            assert set(events)=={f["id"] for f in frames}
        masks = 0
        for frame in frames:
            with Image.open(io.BytesIO(z.read(frame["rgb"]))) as rgb:
                assert rgb.mode=="RGB" and list(rgb.size)==frame["size"]
                rgb.load()
            for name in frame["masks"]:
                with Image.open(io.BytesIO(z.read(name))) as mask:
                    assert mask.mode=="L" and list(mask.size)==frame["size"]
                    assert set(mask.getdata()) <= {0,255}
                masks += 1
            assert not any(a["sent"] for a in frame["actions"])
            if events_path:
                event=events[frame["id"]]
                for key in ("t","segment","state","actions"):
                    assert frame[key]==event[key]
        return index,masks


def test():
    config=load(CONFIG)
    checks=continuity_assertions(config)
    slow=Controller(config)
    first=None
    continued=0
    for n in range(100):
        t=n*.04
        actions=slow.step(t,"one",(.30+t*.012,.50),track=(200+t*2,200,60,"Left"),state="gesture")
        if any(a.kind=="move" for a in actions):
            first=t if first is None else first
            continued+=1
    assert first is not None and continued>10
    # Alignment test uses three RGB files and their corresponding historical events,
    # not a reconstruction of the uncaptured transition.
    events=[json.loads(line) for line in (SESSION/"events.jsonl").read_text(encoding="utf-8").splitlines()]
    used=[]
    for marker in ("early","mid","late"):
        stem=f"click_near_{marker}"
        meta=load(SESSION/f"{stem}_diagnostic.json")
        event=next(r for r in events if r["type"]=="frame" and r["t"]==meta["t"])
        with Image.open(SESSION/f"{stem}_native.png") as image:
            rgb=image.convert("RGB")
        with Image.open(SESSION/f"{stem}_accepted_0.png") as image:
            mask=ImageOps.mirror(image)
        used.append((event,rgb,mask))
    root=PRIVATE/"offline_regression"
    with TemporaryDirectory(dir=root) as tmp:
        path=Path(tmp)/"click_frames.zip"
        log=Path(tmp)/"events.jsonl"
        record=ClickDiagnostics(path,"offline_sparse_saved_rgb")
        t0=perf_counter()
        for r,rgb,mask in used:
            record.frame(frame_id=r["id"],time=r["t"],segment=r["segment"],rgb=rgb,masks=[mask],
                         state=r["state"],controller={"historical_track":"not_logged"},
                         actions=r["actions"],diagnostic=r["diagnostic"])
        record.close("offline_test")
        write_ms=(perf_counter()-t0)*1000/len(used)
        log.write_text("\n".join(json.dumps(r) for r,_,_ in used),encoding="utf-8")
        index,n=audit(path,log)
        with ZipFile(path) as z:
            for frame,(_,rgb,mask) in zip(index["frames"],used):
                for member,expected in ((frame["rgb"],rgb),(frame["masks"][0],mask)):
                    with Image.open(io.BytesIO(z.read(member))) as result:
                        assert result.tobytes()==expected.tobytes()
        evidence=root/"click_alignment_replay.zip"
        if not evidence.exists():
            evidence.write_bytes(path.read_bytes())
    save(STAGE/"click_diagnostics_checks.json",{"archive_records":len(used),"masks":n,
         "aligned_frame_ids":[r["id"] for r,_,_ in used],"source":"saved RGB only; no continuous camera recording",
         "png_zip_ms_per_saved_pair":write_ms,"safe_click_cases":checks,
         "slow_move":{"speed_normalized_per_s":.012,"first_action_s":first,"actions":continued,
                      "start_distance":config["move_onset_distance"]}})
    print("PNG/RGB/mask/event alignment:",len(used),"frames;",n,"masks; mean encode/write ms",round(write_ms,2))
    print("Slow move first action",first,"seconds; actions",continued)
    print("Click safety",checks)


def summarize(directory):
    index,masks=audit(directory/"click_frames.zip",directory/"events.jsonl")
    frames=index["frames"]
    rows=[]
    for name,_,wanted,minimum in CLICK_PLAN:
        part=[r for r in frames if r["segment"]==name]
        clicks=[r for r in part if any(a["kind"]=="click" for a in r["actions"])]
        duration=part[-1]["t"]-part[0]["t"] if len(part)>1 else 0
        passed=duration>=minimum-.10
        if wanted:
            passed &= (len(clicks)==1 and all(a["kind"] in ("move","click") for r in part for a in r["actions"]))
            if clicks:
                click=clicks[0]
                passed &= (click["controller"]["stable"]=="fist" and click["controller"]["track_continuous"]
                           and any(r["t"]<click["t"] and r["controller"]["stable"]=="one" for r in part))
                if name=="click_hold":
                    tail=[r for r in part if r["t"]>=click["t"]]
                    held=[]
                    for r in tail:
                        if r["controller"]["stable"]!="fist":
                            break
                        held.append(r)
                    passed &= bool(held) and held[-1]["t"]-click["t"]>=1.5
        else:
            first=next((i for i,r in enumerate(part) if r["state"]=="guard_no_hand"),len(part))
            tail=part[first:]
            passed &= bool(tail) and tail[-1]["t"]-tail[0]["t"]>=.75 and all(
                r["state"]=="guard_no_hand" and not r["actions"] for r in tail)
            passed &= not clicks
        rows.append({"segment":name,"seconds":duration,"frames":len(part),"clicks":len(clicks),"passed":passed})
    report={"scope":"click-only; cannot approve real mouse","archive_reason":index["reason"],
            "frames":len(frames),"masks":masks,"segments":rows,
            "passed":index["source"]=="camera" and index["reason"]=="completed_plan" and all(r["passed"] for r in rows)}
    save(directory/"click_report.json",report)
    print(report)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session",type=Path)
    args=parser.parse_args()
    summarize(args.session) if args.session else test()
