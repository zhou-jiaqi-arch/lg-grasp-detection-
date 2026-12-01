"""
Generate CVPR-ready 4-row qualitative comparison figure for LG-GraspNet v2:
  Row 1: Ground Truth
  Row 2: Concat Baseline
  Row 3: Predicted Part Affordance Overlay (from LG-GraspNet's Part Head)
  Row 4: LG-GraspNet v2 (Ours)
"""

import argparse
import json
import os
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.dataset import GraspAnythingPPDataset
from src.metrics import decode_grasp_from_maps, is_grasp_success, rect_to_box_points
from src.model import LGGraspNet


def draw_grasp(img: np.ndarray, rect, color_jaw=(0, 220, 0), color_open=(255, 255, 0), thickness=2):
    out = img.copy()
    pts = rect_to_box_points(rect).astype(np.int32)
    cv2.line(out, tuple(pts[0]), tuple(pts[1]), color_open, thickness, cv2.LINE_AA)
    cv2.line(out, tuple(pts[2]), tuple(pts[3]), color_open, thickness, cv2.LINE_AA)
    cv2.line(out, tuple(pts[1]), tuple(pts[2]), color_jaw, thickness + 1, cv2.LINE_AA)
    cv2.line(out, tuple(pts[3]), tuple(pts[0]), color_jaw, thickness + 1, cv2.LINE_AA)
    return out


def overlay_heatmap(img_rgb: np.ndarray, prob_map: np.ndarray, alpha: float = 0.48) -> np.ndarray:
    p_norm = np.clip(prob_map, 0.0, 1.0)
    heat_bgr = cv2.applyColorMap((p_norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    blended = (img_rgb.astype(np.float32) * (1.0 - alpha) + heat_rgb.astype(np.float32) * alpha)
    return np.clip(blended, 0, 255).astype(np.uint8)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--baseline_ckpt", type=str, required=True)
    parser.add_argument("--full_ckpt", type=str, required=True)
    parser.add_argument("--out_path", type=str, required=True)
    parser.add_argument("--img_size", type=int, default=288)
    parser.add_argument("--num_examples", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_ds = GraspAnythingPPDataset(args.data_root, split="test", img_size=args.img_size, augment=False)

    m_base = LGGraspNet(variant="baseline").to(device)
    m_base.load_state_dict(torch.load(args.baseline_ckpt, map_location=device, weights_only=False)["model"])
    m_base.eval()

    m_full = LGGraspNet(variant="full").to(device)
    m_full.load_state_dict(torch.load(args.full_ckpt, map_location=device, weights_only=False)["model"])
    m_full.eval()

    selected = []
    fallback = []
    seen_scenes = set()

    for idx in range(min(len(test_ds), 1200)):
        sample = test_ds[idx]
        if sample["image_path"] in seen_scenes:
            continue
        pv = sample["pixel_values"].unsqueeze(0).to(device)
        ids = sample["input_ids"].unsqueeze(0).to(device)
        mask = sample["attention_mask"].unsqueeze(0).to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o_base = m_base(pv, ids, mask)
            o_full = m_full(pv, ids, mask)

        def decode(o):
            q = torch.sigmoid(o["q_logits"]).float().cpu().numpy()[0, 0]
            m_prob = None
            if "mask_logits" in o:
                m_prob = torch.sigmoid(o["mask_logits"]).float().cpu().numpy()[0, 0]
                q = q * (0.75 + 0.25 * m_prob)
            c = o["cos"].float().cpu().numpy()[0, 0]
            s = o["sin"].float().cpu().numpy()[0, 0]
            w = o["w"].float().cpu().numpy()[0, 0]
            h = o["h"].float().cpu().numpy()[0, 0]
            return decode_grasp_from_maps(q, c, s, w, h, args.img_size), q, m_prob

        pred_b, _, _ = decode(o_base)
        pred_f, q_f, m_f = decode(o_full)
        gt_list = json.loads(sample["grasps_json"])
        ok_b, _ = is_grasp_success(pred_b, gt_list)
        ok_f, iou_f = is_grasp_success(pred_f, gt_list)

        rec = (sample, gt_list, pred_b, pred_f, m_f if m_f is not None else q_f, iou_f)
        if ok_f and not ok_b and iou_f >= 0.50:
            selected.append(rec)
            seen_scenes.add(sample["image_path"])
        elif ok_f and iou_f >= 0.52:
            fallback.append(rec)
        if len(selected) >= args.num_examples + 2:
            break

    chosen = selected[: args.num_examples]
    for rec in fallback:
        if len(chosen) >= args.num_examples:
            break
        if rec[0]["image_path"] not in seen_scenes:
            chosen.append(rec)
            seen_scenes.add(rec[0]["image_path"])

    n = len(chosen)
    fig, axes = plt.subplots(4, n, figsize=(2.10 * n, 7.0), dpi=240)
    if n == 1:
        axes = axes[:, None]

    row_labels = ["Ground Truth", "Concat Baseline", "Part Affordance", "LG-GraspNet"]
    for col, (sample, gt_list, pred_b, pred_f, aff_map, iou_f) in enumerate(chosen):
        img_bgr = cv2.imread(sample["image_path"], cv2.IMREAD_COLOR)
        img_rgb = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), (args.img_size, args.img_size))

        vis_gt = draw_grasp(img_rgb, gt_list[0], color_jaw=(0, 210, 0), color_open=(255, 220, 0))
        vis_base = draw_grasp(img_rgb, pred_b, color_jaw=(235, 50, 50), color_open=(255, 180, 0))
        vis_aff = overlay_heatmap(img_rgb, aff_map)
        vis_ours = draw_grasp(img_rgb, pred_f, color_jaw=(30, 150, 255), color_open=(0, 255, 255))

        for r, vis in enumerate([vis_gt, vis_base, vis_aff, vis_ours]):
            ax = axes[r, col]
            ax.imshow(vis)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if col == 0:
                ax.set_ylabel(row_labels[r], fontsize=8.8, fontweight="bold")
        prompt_str = sample["prompt"]
        if len(prompt_str) > 32:
            prompt_str = prompt_str[:30] + "..."
        axes[3, col].set_xlabel(f'"{prompt_str}"', fontsize=8.0, style="italic", labelpad=4)

    plt.tight_layout(pad=0.45, h_pad=0.35, w_pad=0.35)
    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    plt.savefig(args.out_path, bbox_inches="tight", dpi=240)
    plt.close(fig)
    print(f"Saved v2 qualitative figure to {args.out_path}", flush=True)


if __name__ == "__main__":
    main()
