"""Train a camera ROI binary segmenter with source masks and visual traces."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch
from torch import nn
from torch.nn import functional as F

from gesture_model import conv, letterbox, image_tensor
from stage02_data import DATA, ROOT, digest, load, save, overlay

STAGE=ROOT/"artifacts/stage05"
OUT=STAGE/"private/adaptation"
SIZE=128
RECENT="20261201T120449_6e9f2697"
OLDER="20261130T213857_2c62badb"
TRACES=[
 ("one",OLDER,"one_far_low_confidence_or_empty_mask_no_action_rgb",(247,248),[(12,124),(7,106),(8,91),(14,73),(24,62),(45,58),(67,54),(75,44),(78,28),(85,12),(91,7),(99,10),(101,18),(99,31),(92,53),(88,63),(91,76),(102,88),(100,104),(91,113),(77,118),(65,132),(47,139),(30,142)]),
 ("fist",OLDER,"peace_far_low_confidence_or_empty_mask_no_action_rgb",(164,250),[(8,144),(12,117),(13,90),(12,66),(16,39),(23,24),(35,16),(48,18),(55,12),(66,9),(79,16),(89,12),(98,15),(107,26),(108,42),(115,53),(112,71),(103,89),(89,103),(65,117),(52,134),(31,145)]),
 ("palm",OLDER,"release_peace_action_rgb",(121,207),[(66,199),(58,170),(47,138),(30,114),(14,95),(8,80),(8,67),(15,63),(23,68),(40,89),(53,105),(64,112),(72,110),(67,94),(59,65),(52,42),(52,28),(56,20),(64,21),(70,31),(77,54),(84,79),(91,97),(98,94),(99,75),(100,48),(102,23),(103,8),(109,2),(117,2),(121,9),(122,30),(121,56),(119,80),(118,96),(126,98),(135,89),(148,65),(163,43),(170,32),(178,29),(184,36),(182,47),(168,71),(157,94),(150,118),(149,138),(155,146),(165,146),(178,137),(190,124),(205,115),(213,117),(214,125),(205,136),(191,151),(175,166),(157,182),(136,193),(120,204),(101,211),(84,216)]),
 ("peace",RECENT,"peace_near_mid_native",(173,233),[(16,237),(10,222),(6,198),(10,177),(13,164),(25,153),(26,142),(40,130),(47,123),(49,110),(44,90),(39,68),(36,48),(33,30),(35,18),(41,14),(49,15),(54,23),(57,36),(63,58),(68,84),(72,105),(76,110),(90,112),(99,105),(105,91),(113,71),(119,53),(126,39),(134,33),(140,36),(143,44),(138,62),(132,81),(125,104),(118,125),(114,149),(113,175),(115,195),(112,221),(110,247),(45,247)]),
]


class CameraSegmenter(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=nn.Sequential(conv(3,16),conv(16,16))
        self.b=nn.Sequential(conv(16,32,2),conv(32,32))
        self.c=nn.Sequential(conv(32,64,2),conv(64,64),conv(64,64))
        self.d=conv(96,32)
        self.e=conv(48,16)
        self.out=nn.Conv2d(16,1,1)

    def forward(self,x):
        a=self.a(x); b=self.b(a); c=self.c(b)
        d=self.d(torch.cat((b,F.interpolate(c,size=b.shape[-2:],mode="bilinear",align_corners=False)),1))
        e=self.e(torch.cat((a,F.interpolate(d,size=a.shape[-2:],mode="bilinear",align_corners=False)),1))
        return self.out(e)


def references():
    rows=[]
    for kind,session,key,(x,y),vertices in TRACES:
        original=STAGE/"private/sessions"/session/f"{key}.png"
        with Image.open(original) as opened:
            image=opened.convert("RGB")
        if session==OLDER:
            image=ImageOps.mirror(image)
        mask=Image.new("L",image.size)
        ImageDraw.Draw(mask).polygon([(x+a,y+b) for a,b in vertices],fill=255)
        path=OUT/"references"/kind
        path.mkdir(parents=True,exist_ok=True)
        image.save(path/"rgb.png"); mask.save(path/"mask.png")
        overlay(image,mask).save(path/"overlay.png")
        rows.append({"class":kind,"session":session,"file":key,"source_sha256":digest(original),
                     "reference_sha256":digest(path/"mask.png"),"origin":"assistant visual trace",
                     "split":"debug_train", "native_mirrored_back":session==OLDER})
    save(STAGE/"camera_reference_manifest.json",rows)
    return rows


def crop_box(box,size,scale):
    x,y=(box[0]+box[2])/2,(box[1]+box[3])/2
    half=max(box[2]-box[0],box[3]-box[1])*scale/2
    return (max(0,round(x-half)),max(0,round(y-half)),
            min(size[0],round(x+half)),min(size[1],round(y+half)))


def prepare(image,mask,scale):
    box=crop_box(mask.getbbox(),image.size,scale)
    x=letterbox(image.crop(box),SIZE)[0]
    y=letterbox(mask.crop(box),SIZE,True)[0]
    return image_tensor(x),torch.from_numpy(np.array(y)>0).float()[None]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--epochs",type=int,default=36)
    parser.add_argument("--seed",type=int,default=27)
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic=True
    rng=np.random.default_rng(args.seed)
    refs=references()
    frozen=load(ROOT/"artifacts/stage04/data_manifest.json")
    rows=[r for r in frozen["samples"] if r["split"]=="train" and r["role"]=="positive"]
    source=[]
    for row in rows:
        with Image.open(DATA/row["image"]) as rgb,Image.open(DATA/row["mask"]) as mask:
            source.extend(prepare(rgb.convert("RGB"),mask,scale) for scale in (1.40,1.66))
    live=[]
    for row in refs:
        p=OUT/"references"/row["class"]
        with Image.open(p/"rgb.png") as rgb,Image.open(p/"mask.png") as mask:
            live.extend(prepare(rgb,mask,scale) for scale in (1.35,1.50,1.65,1.80))
    x,y=map(torch.stack,zip(*source+live))
    x,y=x.cuda(),y.cuda()
    train=CameraSegmenter().cuda()
    optim=torch.optim.AdamW(train.parameters(),lr=.002)
    start=perf_counter()
    history=[]
    for epoch in range(1,args.epochs+1):
        # Keep original training split and oversample only the debug traces.
        order=np.concatenate((rng.permutation(len(source)),rng.choice(np.arange(len(source),len(x)),32)))
        rng.shuffle(order)
        loss_sum=0
        for batch in np.array_split(order,16):
            a,b=x[batch],y[batch]
            if rng.random()<.5:
                a,b=a.flip(-1),b.flip(-1)
            a=(a*float(rng.uniform(.70,1.25))+float(rng.uniform(-.10,.12))).clamp(0,1)
            z=train(a)
            q=z.sigmoid()
            dice=1-(2*(q*b).sum()+1)/(q.sum()+b.sum()+1)
            loss=F.binary_cross_entropy_with_logits(z,b)+dice
            optim.zero_grad(set_to_none=True)
            loss.backward(); optim.step()
            loss_sum+=float(loss.detach())
        history.append({"epoch":epoch,"loss":loss_sum/16})
        print(epoch,round(loss_sum/16,4),flush=True)
    weights=OUT/"camera_mask.pt"
    torch.save({"model":train.state_dict(),"size":SIZE,"epochs":args.epochs},weights)
    save(STAGE/"camera_mask_training.json",{"history":history,"seconds":perf_counter()-start,
         "weight":weights.relative_to(ROOT).as_posix(),"sha256":digest(weights),"seed":args.seed,
         "public_train":rows,"debug_train":refs,"examples_per_epoch":len(source)+32,
         "source_scales":[1.40,1.66],"debug_scales":[1.35,1.50,1.65,1.80],
         "augmentation":"mirroring and intensity affine transform; no independent camera frames used"})


if __name__=="__main__":
    main()
