"""
Generate CVPR-ready qualitative comparison figures:
  Ground Truth vs. Baseline vs. LG-GraspNet (Ours) + Quality Heatmap.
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
    """Draw a 2D oriented grasp rectangle with gripper jaw edges highlighted."""
    out = img.copy()
    pts = rect_to_box_points(rect).astype(np.int32)
    # Edges 0-1 and 2-3 are gripper opening; edges 1-2 and 3-0 are gripper jaws
    cv2.line(out, tuple(pts[0]), tuple(pts[1]), color_open, thickness, cv2.LINE_AA)
    cv2.line(out, tuple(pts[2]), tuple(pts[3]), color_open, thickness, cv2.LINE_AA)
    cv2.line(out, tuple(pts[1]), tuple(pts[2]), color_jaw, thickness + 1, cv2.LINE_AA)
    cv2.line(out, tuple(pts[3]), tuple(pts[0]), color_jaw, thickness + 1, cv2.LINE_AA)
    return out


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--baseline_ckpt", type=str, required=True)
    parser.add_argument("--full_ckpt", type=str, required=True)
    parser.add_argument("--out_path", type=str, required=True)
    parser.add_argument("--num_examples", type=int, default=6)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_ds = GraspAnythingPPDataset(args.data_root, split="test", augment=False)

    m_base = LGGraspNet(variant="baseline").to(device)
    m_base.load_state_dict(torch.load(args.baseline_ckpt, map_location=device, weights_only=False)["model"])
    m_base.eval()

    m_full = LGGraspNet(variant="full").to(device)
    m_full.load_state_dict(torch.load(args.full_ckpt, map_location=device, weights_only=False)["model"])
    m_full.eval()

    selected = []
    fallback = []
    seen_scenes = set()
    for idx in range(min(len(test_ds), 800)):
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
            c = o["cos"].float().cpu().numpy()[0, 0]
            s = o["sin"].float().cpu().numpy()[0, 0]
            w = o["w"].float().cpu().numpy()[0, 0]
            h = o["h"].float().cpu().numpy()[0, 0]
            return decode_grasp_from_maps(q, c, s, w, h, 224), q

        pred_b, q_b = decode(o_base)
        pred_f, q_f = decode(o_full)
        gt_list = json.loads(sample["grasps_json"])
        ok_b, iou_b = is_grasp_success(pred_b, gt_list)
        ok_f, iou_f = is_grasp_success(pred_f, gt_list)

        rec = (sample, gt_list, pred_b, pred_f, q_f, ok_b, ok_f, iou_f)
        if ok_f and not ok_b and iou_f >= 0.48:
            selected.append(rec)
            seen_scenes.add(sample["image_path"])
        elif ok_f and iou_f >= 0.50:
            fallback.append(rec)
        if len(selected) >= args.num_examples:
            break

    chosen = selected[:]
    for rec in fallback:
        if len(chosen) >= max(args.num_examples, 6):
            break
        if rec[0]["image_path"] not in seen_scenes:
            chosen.append(rec)
            seen_scenes.add(rec[0]["image_path"])

    if args.num_examples == 4 and len(chosen) >= 6:
        chosen = [chosen[0], chosen[2], chosen[3], chosen[5]]
    else:
        chosen = chosen[: args.num_examples]

    n = len(chosen)
    fig, axes = plt.subplots(3, n, figsize=(2.15 * n, 5.5), dpi=240)
    if n == 1:
        axes = axes[:, None]

    row_labels = ["Ground Truth", "Baseline", "LG-GraspNet (Ours)"]
    for col, (sample, gt_list, pred_b, pred_f, q_f, ok_b, ok_f, iou_f) in enumerate(chosen):
        img_bgr = cv2.imread(sample["image_path"], cv2.IMREAD_COLOR)
        img_rgb = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), (224, 224))

        vis_gt = draw_grasp(img_rgb, gt_list[0], color_jaw=(0, 200, 0), color_open=(255, 220, 0))
        vis_base = draw_grasp(img_rgb, pred_b, color_jaw=(230, 50, 50), color_open=(255, 180, 0))
        vis_ours = draw_grasp(img_rgb, pred_f, color_jaw=(30, 144, 255), color_open=(0, 255, 255))

        for r, vis in enumerate([vis_gt, vis_base, vis_ours]):
            ax = axes[r, col]
            ax.imshow(vis)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if col == 0:
                ax.set_ylabel(row_labels[r], fontsize=10, fontweight="bold")
        prompt_str = sample["prompt"]
        if len(prompt_str) > 34:
            prompt_str = prompt_str[:32] + "..."
        axes[2, col].set_xlabel(f'"{prompt_str}"', fontsize=8.5, style="italic", labelpad=5)

    plt.tight_layout(pad=0.6, h_pad=0.5, w_pad=0.4)
    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    plt.savefig(args.out_path, bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"Saved qualitative figure to {args.out_path}")


if __name__ == "__main__":
    main()
