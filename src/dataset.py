"""
PyTorch Dataset for Language-Driven Grasp Detection on Grasp-Anything++.
Generates dense ground-truth grasp maps (Q, cos 2theta, sin 2theta, w, h).
"""

import json
import math
import os
import random
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import CLIPTokenizer

from src.metrics import rect_to_box_points

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def build_grasp_maps(
    grasps: List[List[float]],
    img_size: int = 224,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Render ground-truth rotated rectangles (cx, cy, w, h, theta_rad) into
    5 dense target maps at resolution (img_size, img_size).
    """
    q_map = np.zeros((img_size, img_size), dtype=np.float32)
    cos_map = np.zeros((img_size, img_size), dtype=np.float32)
    sin_map = np.zeros((img_size, img_size), dtype=np.float32)
    w_map = np.zeros((img_size, img_size), dtype=np.float32)
    h_map = np.zeros((img_size, img_size), dtype=np.float32)

    for g in grasps:
        cx, cy, w, h, theta = g
        # Shrink to central region for sharp peak localization (standard GG-CNN / GR-ConvNet)
        inner_w = max(w * 0.4, 6.0)
        inner_h = max(h * 0.4, 6.0)
        pts = rect_to_box_points((cx, cy, inner_w, inner_h, theta))
        pts_int = np.round(pts).astype(np.int32)

        cv2.fillConvexPoly(q_map, pts_int, 1.0)
        cv2.fillConvexPoly(cos_map, pts_int, float(math.cos(2.0 * theta)))
        cv2.fillConvexPoly(sin_map, pts_int, float(math.sin(2.0 * theta)))
        cv2.fillConvexPoly(w_map, pts_int, float(np.clip(w / img_size, 0.02, 1.0)))
        cv2.fillConvexPoly(h_map, pts_int, float(np.clip(h / img_size, 0.02, 1.0)))

    return q_map, cos_map, sin_map, w_map, h_map


class GraspAnythingPPDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        split: str = "train",
        img_size: int = 224,
        clip_name: str = "openai/clip-vit-base-patch16",
        augment: bool = False,
        max_text_len: int = 32,
    ):
        self.data_root = data_root
        self.split = split
        self.img_size = img_size
        self.augment = augment
        self.max_text_len = max_text_len

        manifest_path = os.path.join(data_root, f"{split}_manifest.json")
        with open(manifest_path, "r", encoding="utf-8") as f:
            self.samples: List[Dict] = json.load(f)

        self.tokenizer = CLIPTokenizer.from_pretrained(clip_name)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        item = self.samples[idx]
        img_path = os.path.join(self.data_root, item["image"])
        img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(f"Missing image: {img_path}")
        orig_h, orig_w = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_rgb = cv2.resize(img_rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)

        sx = self.img_size / float(orig_w)
        sy = self.img_size / float(orig_h)

        # Scale ground-truth grasps to img_size x img_size
        grasps = []
        for g in item["grasps"]:
            cx, cy, w, h, theta = g
            grasps.append([cx * sx, cy * sy, w * sx, h * sy, theta])

        prompt = item["prompt"]

        # Semantic-safe horizontal flip augmentation (skip if prompt mentions left/right)
        if self.augment and random.random() < 0.5:
            p_low = prompt.lower()
            if "left" not in p_low and "right" not in p_low:
                img_rgb = np.ascontiguousarray(img_rgb[:, ::-1, :])
                flipped = []
                for cx, cy, w, h, theta in grasps:
                    flipped.append([self.img_size - 1.0 - cx, cy, w, h, -theta])
                grasps = flipped

        # Mild brightness/contrast jitter during training
        if self.augment and random.random() < 0.5:
            alpha = random.uniform(0.88, 1.12)
            beta = random.uniform(-12.0, 12.0)
            img_rgb = np.clip(img_rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        q_map, cos_map, sin_map, w_map, h_map = build_grasp_maps(grasps, self.img_size)

        img_norm = (img_rgb.astype(np.float32) / 255.0 - CLIP_MEAN) / CLIP_STD
        pixel_values = torch.from_numpy(img_norm).permute(2, 0, 1).contiguous()

        tok = self.tokenizer(
            prompt,
            padding="max_length",
            truncation=True,
            max_length=self.max_text_len,
            return_tensors="pt",
        )

        return {
            "id": item["id"],
            "pixel_values": pixel_values,
            "input_ids": tok["input_ids"].squeeze(0),
            "attention_mask": tok["attention_mask"].squeeze(0),
            "q_gt": torch.from_numpy(q_map).unsqueeze(0),
            "cos_gt": torch.from_numpy(cos_map).unsqueeze(0),
            "sin_gt": torch.from_numpy(sin_map).unsqueeze(0),
            "w_gt": torch.from_numpy(w_map).unsqueeze(0),
            "h_gt": torch.from_numpy(h_map).unsqueeze(0),
            "prompt": prompt,
            "grasps_json": json.dumps(grasps),
            "image_path": img_path,
        }
