"""
PyTorch Dataset for Language-Driven Grasp Detection on Grasp-Anything++ (v2).
Upgrades:
  1. 288x288 spatial resolution (18x18 ViT patches + high-res edge skip alignment)
  2. Confidence-ordered Gaussian-peak target map rendering (highest-score grasp never overwritten)
  3. Pixel-level part affordance mask loading (for auxiliary part-guided supervision)
  4. Semantic-safe horizontal flip + continuous in-plane rotation (+/-25 deg) augmentation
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
SPATIAL_WORDS = ("left", "right", "top", "bottom", "upper", "lower")


def wrap_half_pi(theta: float) -> float:
    """Wrap angle in radians into [-pi/2, pi/2)."""
    deg = math.degrees(theta) % 180.0
    if deg >= 90.0:
        deg -= 180.0
    return math.radians(deg)


def build_grasp_maps(
    grasps: List[List[float]],
    img_size: int = 288,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Render confidence-ranked ground-truth rectangles [cx, cy, w, h, theta, (score)]
    into 5 dense target maps (Q, cos2t, sin2t, w, h).
    Iterates from lowest-confidence to highest-confidence grasp so the top-ranked
    antipodal grasp always dominates overlapping regions with a smooth Gaussian center peak.
    """
    q_map = np.zeros((img_size, img_size), dtype=np.float32)
    cos_map = np.zeros((img_size, img_size), dtype=np.float32)
    sin_map = np.zeros((img_size, img_size), dtype=np.float32)
    w_map = np.zeros((img_size, img_size), dtype=np.float32)
    h_map = np.zeros((img_size, img_size), dtype=np.float32)

    if not grasps:
        return q_map, cos_map, sin_map, w_map, h_map

    # Filter out low-score noisy grasps when scores are present, keeping at least top-3
    best_score = grasps[0][5] if len(grasps[0]) >= 6 else 1.0
    selected = []
    for idx, g in enumerate(grasps[:8]):
        sc = g[5] if len(g) >= 6 else 1.0
        if idx < 3 or sc >= max(0.01, 0.30 * best_score):
            selected.append(g)

    yy, xx = np.ogrid[:img_size, :img_size]

    # Render from lowest confidence to highest confidence so grasps[0] is never overwritten!
    for rank_rev, g in enumerate(reversed(selected)):
        cx, cy, w, h, theta = g[:5]
        inner_w = max(w * 0.38, 7.0)
        inner_h = max(h * 0.42, 7.0)
        pts = rect_to_box_points((cx, cy, inner_w, inner_h, theta))
        pts_int = np.round(pts).astype(np.int32)

        poly = np.zeros((img_size, img_size), dtype=np.float32)
        cv2.fillConvexPoly(poly, pts_int, 1.0)
        if poly.max() <= 0:
            continue

        # Smooth Gaussian peak inside polygon so argmax localizes exact grasp center
        sigma = max(min(inner_w, inner_h) * 0.55, 4.0)
        gauss = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma)).astype(np.float32)
        # Slight rank bonus so top-1 grasp has peak 1.0
        is_top1 = (rank_rev == len(selected) - 1)
        peak_scale = 1.0 if is_top1 else 0.92
        q_cand = poly * (0.45 + 0.55 * gauss) * peak_scale

        upd = q_cand >= q_map
        p_bool = (poly > 0.5) & upd
        q_map = np.where(p_bool, q_cand, q_map)
        cos_map[p_bool] = float(math.cos(2.0 * theta))
        sin_map[p_bool] = float(math.sin(2.0 * theta))
        w_map[p_bool] = float(np.clip(w / img_size, 0.02, 1.0))
        h_map[p_bool] = float(np.clip(h / img_size, 0.02, 1.0))

    return q_map, cos_map, sin_map, w_map, h_map


class GraspAnythingPPDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        split: str = "train",
        img_size: int = 288,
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

        # Load binary part affordance mask if available
        if "mask" in item:
            mask_path = os.path.join(self.data_root, item["mask"])
            m_raw = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if m_raw is not None:
                m_resized = cv2.resize(m_raw, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
                part_mask = (m_resized > 127).astype(np.float32)
            else:
                part_mask = np.zeros((self.img_size, self.img_size), dtype=np.float32)
        else:
            part_mask = np.zeros((self.img_size, self.img_size), dtype=np.float32)

        sx = self.img_size / float(orig_w)
        sy = self.img_size / float(orig_h)

        grasps = []
        for g in item["grasps"]:
            cx, cy, w, h, theta = g[:5]
            sc = g[5] if len(g) >= 6 else 1.0
            grasps.append([cx * sx, cy * sy, w * sx, h * sy, theta, sc])

        prompt = item["prompt"]
        p_low = prompt.lower()

        # 1. Semantic-safe horizontal flip
        if self.augment and random.random() < 0.5:
            if "left" not in p_low and "right" not in p_low:
                img_rgb = np.ascontiguousarray(img_rgb[:, ::-1, :])
                part_mask = np.ascontiguousarray(part_mask[:, ::-1])
                grasps = [
                    [self.img_size - 1.0 - cx, cy, w, h, wrap_half_pi(-theta), sc]
                    for cx, cy, w, h, theta, sc in grasps
                ]

        # 2. Semantic-safe continuous in-plane rotation (+/- 25 deg)
        if self.augment and random.random() < 0.6:
            if not any(w in p_low for w in SPATIAL_WORDS):
                deg_phi = random.uniform(-25.0, 25.0)
                phi_rad = math.radians(deg_phi)
                center = (self.img_size * 0.5, self.img_size * 0.5)
                rot_mat = cv2.getRotationMatrix2D(center, deg_phi, 1.0)

                rot_grasps = []
                for cx, cy, w, h, theta, sc in grasps:
                    nx = float(rot_mat[0, 0] * cx + rot_mat[0, 1] * cy + rot_mat[0, 2])
                    ny = float(rot_mat[1, 0] * cx + rot_mat[1, 1] * cy + rot_mat[1, 2])
                    if 4.0 <= nx <= self.img_size - 5.0 and 4.0 <= ny <= self.img_size - 5.0:
                        rot_grasps.append([nx, ny, w, h, wrap_half_pi(theta - phi_rad), sc])

                if rot_grasps:
                    img_rgb = cv2.warpAffine(
                        img_rgb, rot_mat, (self.img_size, self.img_size),
                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
                    )
                    part_mask = cv2.warpAffine(
                        part_mask, rot_mat, (self.img_size, self.img_size),
                        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
                    )
                    grasps = rot_grasps

        # 3. Mild photometric jitter
        if self.augment and random.random() < 0.5:
            alpha = random.uniform(0.88, 1.12)
            beta = random.uniform(-12.0, 12.0)
            img_rgb = np.clip(img_rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        q_map, cos_map, sin_map, w_map, h_map = build_grasp_maps(grasps, self.img_size)
        # If part_mask was empty in raw data, fallback to union of positive grasp regions
        if part_mask.max() <= 0.0:
            part_mask = (q_map > 0.1).astype(np.float32)

        img_norm = (img_rgb.astype(np.float32) / 255.0 - CLIP_MEAN) / CLIP_STD
        pixel_values = torch.from_numpy(img_norm).permute(2, 0, 1).contiguous()

        tok = self.tokenizer(
            prompt,
            padding="max_length",
            truncation=True,
            max_length=self.max_text_len,
            return_tensors="pt",
        )

        eval_grasps = [g[:5] for g in grasps]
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
            "mask_gt": torch.from_numpy(part_mask).unsqueeze(0),
            "prompt": prompt,
            "grasps_json": json.dumps(eval_grasps),
            "image_path": img_path,
        }
