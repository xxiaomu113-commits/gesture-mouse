"""Small fixed-slot instance segmentation model and COCO data adapter."""
from collections import defaultdict
import random

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from stage02_data import CATEGORIES, DATA, decode_mask, load

SLOTS = 2
LABELS = {0: "background", **{value: key for key, value in CATEGORIES.items()}}


def letterbox(image, size, is_mask=False):
    scale = min(size / dimension for dimension in image.size)
    width, height = (max(1, round(dimension * scale)) for dimension in image.size)
    x, y = (size - width) // 2, (size - height) // 2
    canvas = Image.new("L" if is_mask else "RGB", (size, size), 0 if is_mask else (114,) * 3)
    method = Image.Resampling.NEAREST if is_mask else Image.Resampling.BILINEAR
    canvas.paste(image.resize((width, height), method), (x, y))
    return canvas, (x, y, x + width, y + height)


def image_tensor(image):
    return torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1).float().div_(255)


class CocoHands(Dataset):
    def __init__(self, split, size, per_class=None, seed=0, coco_root=None):
        if split not in ("train", "val"):
            raise ValueError("Pilot loaders only support train and val.")
        coco = load((coco_root or DATA / "coco") / f"{split}.json")
        if {row["name"]: row["id"] for row in coco["categories"]} != CATEGORIES:
            raise ValueError("COCO category mapping differs from model mapping.")
        self.annotations = defaultdict(list)
        grouped = defaultdict(list)
        for annotation in coco["annotations"]:
            self.annotations[annotation["image_id"]].append(annotation)
        for img in coco["images"]:
            self.annotations[img["id"]].sort(key=lambda ann: ann["bbox"][0])
            annotations = self.annotations[img["id"]]
            if len(annotations) > SLOTS:
                raise ValueError("Image exceeds the configured instance slots.")
            grouped[annotations[0]["category_id"] if annotations else 0].append(img)
        if set(grouped) != set(LABELS):
            raise ValueError(f"{split} must contain all gesture classes and zero-instance images.")
        rng = random.Random(seed)
        self.rows = []
        for kind in sorted(grouped):
            group = grouped[kind]
            self.rows.extend(rng.sample(group, min(len(group), per_class)) if per_class and kind else group)
        self.size = size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(DATA / row["file_name"]) as original:
            image, box = letterbox(original.convert("RGB"), self.size)
        masks = torch.zeros(SLOTS, self.size, self.size)
        classes = torch.zeros(SLOTS, dtype=torch.long)
        for slot, ann in enumerate(self.annotations[row["id"]]):
            mask, mask_box = letterbox(decode_mask(ann["segmentation"]), self.size, is_mask=True)
            if mask_box != box or not mask.getbbox():
                raise ValueError(f"Invalid resized mask geometry for {row['sample_id']}")
            masks[slot] = torch.from_numpy(np.asarray(mask).copy()).gt(0)
            classes[slot] = ann["category_id"]
        return image_tensor(image), masks, classes


def conv(in_channels, out_channels, stride=1):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False),
                         nn.GroupNorm(4, out_channels), nn.SiLU())


class GestureInstances(nn.Module):
    """Shared encoder, skip decoder and distinct mask/class logits per slot."""
    def __init__(self, num_classes=len(LABELS)):
        super().__init__()
        self.stem = nn.Sequential(conv(3, 16, 2), conv(16, 16))
        self.enc2 = nn.Sequential(conv(16, 32, 2), conv(32, 32))
        self.enc3 = nn.Sequential(conv(32, 64, 2), conv(64, 64))
        self.enc4 = nn.Sequential(conv(64, 96, 2), conv(96, 96))
        self.dec3 = conv(96 + 64, 64)
        self.dec2 = conv(64 + 32, 32)
        self.dec1 = conv(32 + 16, 24)
        self.mask_head = nn.Conv2d(24, SLOTS, 1)
        self.num_classes = num_classes
        self.classes = nn.Sequential(nn.Linear(96 * 16 + (96 + 24) * SLOTS, 128), nn.SiLU(),
                                     nn.Linear(128, SLOTS * self.num_classes))

    def forward(self, image):
        a = self.stem(image)
        b = self.enc2(a)
        c = self.enc3(b)
        d = self.enc4(c)
        x = self.dec3(self.join(d, c))
        x = self.dec2(self.join(x, b))
        x = self.dec1(self.join(x, a))
        masks = self.mask_head(x)
        coarse = F.adaptive_avg_pool2d(d, (4, 4)).flatten(1)
        attention = masks.detach().sigmoid()
        context = torch.cat((coarse, self.pool(x, attention), self.pool(d, attention)), dim=1)
        classes = self.classes(context).reshape(-1, SLOTS, self.num_classes)
        return F.interpolate(masks, image.shape[-2:], mode="bilinear", align_corners=False), classes

    @staticmethod
    def pool(features, attention):
        weights = F.interpolate(attention, features.shape[-2:], mode="bilinear", align_corners=False)
        weighted = torch.einsum("bshw,bchw->bsc", weights, features)
        return (weighted / weights.sum((-1, -2)).unsqueeze(-1).clamp_min(1e-5)).flatten(1)

    @staticmethod
    def join(low, high):
        return torch.cat((F.interpolate(low, high.shape[-2:], mode="bilinear", align_corners=False), high), dim=1)


def losses(mask_logits, class_logits, masks, classes):
    active = classes.ne(0)
    pixel = F.binary_cross_entropy_with_logits(mask_logits, masks, reduction="none",
                                                pos_weight=mask_logits.new_tensor(6.0)).mean((-1, -2))
    probabilities = mask_logits.sigmoid().flatten(2)
    truth = masks.flatten(2)
    dice = 1 - (2 * (probabilities * truth).sum(2) + 1) / (probabilities.sum(2) + truth.sum(2) + 1)
    mask_loss = (pixel * torch.where(active, 1.0, 0.25)).mean() + (dice * active).sum() / active.sum().clamp_min(1)
    category_loss = F.cross_entropy(class_logits.flatten(0, 1), classes.flatten())
    return mask_loss + category_loss, mask_loss, category_loss


def detect(mask_logits, class_logits, score_threshold, mask_threshold):
    scores, categories = class_logits.softmax(-1).max(-1)
    masks = mask_logits.sigmoid().gt(mask_threshold)
    valid = categories.ge(1) & categories.le(len(CATEGORIES)) & scores.ge(score_threshold) & masks.flatten(-2).any(-1)
    return masks, categories, scores, valid
