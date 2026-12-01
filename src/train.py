"""
Training & evaluation script for LG-GraspNet v2 and its 5 ablation variants.
Supports 288x288 resolution, auxiliary Part-Mask supervision, and BF16 mixed precision.
"""

import argparse
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.dataset import GraspAnythingPPDataset
from src.metrics import decode_grasp_from_maps, is_grasp_success
from src.model import LGGraspNet


def bce_dice_loss(logits: torch.Tensor, target: torch.Tensor, pos_weight: float = 8.0) -> torch.Tensor:
    pw = torch.tensor([pos_weight], device=target.device, dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw)
    prob = torch.sigmoid(logits)
    inter = (prob * target).sum(dim=(1, 2, 3))
    dice = 1.0 - (2.0 * inter + 1.0) / (prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1.0)
    return bce + dice.mean()


def compute_grasp_loss(pred: dict, batch: dict):
    """
    Multi-task objective:
      1. Weighted BCE + Soft Dice on grasp quality map Q
      2. Confidence-weighted Smooth-L1 on (cos2t, sin2t, w, h) inside positive grasp core
      3. (For 'full' variant) Auxiliary Part-Affordance Segmentation BCE + Dice loss on M*
    """
    q_gt = batch["q_gt"]
    cos_gt = batch["cos_gt"]
    sin_gt = batch["sin_gt"]
    w_gt = batch["w_gt"]
    h_gt = batch["h_gt"]

    loss_q = bce_dice_loss(pred["q_logits"], (q_gt > 0.25).to(q_gt.dtype), pos_weight=8.0) + \
             F.smooth_l1_loss(torch.sigmoid(pred["q_logits"]), q_gt)

    weight_mask = q_gt
    denom = weight_mask.sum().clamp(min=1.0)
    loss_cos = (F.smooth_l1_loss(pred["cos"], cos_gt, reduction="none") * weight_mask).sum() / denom
    loss_sin = (F.smooth_l1_loss(pred["sin"], sin_gt, reduction="none") * weight_mask).sum() / denom
    loss_w = (F.smooth_l1_loss(pred["w"], w_gt, reduction="none") * weight_mask).sum() / denom
    loss_h = (F.smooth_l1_loss(pred["h"], h_gt, reduction="none") * weight_mask).sum() / denom

    total = loss_q + 2.5 * (loss_cos + loss_sin) + 2.5 * (loss_w + loss_h)

    loss_mask_val = 0.0
    if "mask_logits" in pred and "mask_gt" in batch:
        loss_m = bce_dice_loss(pred["mask_logits"], batch["mask_gt"], pos_weight=5.0)
        total = total + 0.8 * loss_m
        loss_mask_val = float(loss_m.item())

    return total, {
        "loss_q": float(loss_q.item()),
        "loss_ang": float((loss_cos + loss_sin).item()),
        "loss_wh": float((loss_w + loss_h).item()),
        "loss_mask": loss_mask_val,
    }


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device, img_size: int = 288):
    model.eval()
    total = 0
    success_25 = 0
    success_30 = 0
    ious = []

    for batch in loader:
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(pixel_values, input_ids, attention_mask)

        q_probs = torch.sigmoid(out["q_logits"]).float().cpu().numpy()
        # Subtle affordance prior boost when part head is active
        if "mask_logits" in out:
            m_probs = torch.sigmoid(out["mask_logits"]).float().cpu().numpy()
            q_probs = q_probs * (0.75 + 0.25 * m_probs)

        cos_np = out["cos"].float().cpu().numpy()
        sin_np = out["sin"].float().cpu().numpy()
        w_np = out["w"].float().cpu().numpy()
        h_np = out["h"].float().cpu().numpy()

        for i in range(len(batch["id"])):
            pred_rect = decode_grasp_from_maps(
                q_probs[i, 0], cos_np[i, 0], sin_np[i, 0], w_np[i, 0], h_np[i, 0], img_size
            )
            gt_list = json.loads(batch["grasps_json"][i])
            ok25, best_iou = is_grasp_success(pred_rect, gt_list, iou_thresh=0.25, angle_thresh_deg=30.0)
            ok30 = ok25 and (best_iou >= 0.30)
            success_25 += int(ok25)
            success_30 += int(ok30)
            ious.append(best_iou)
            total += 1

    return {
        "success_rate_25": success_25 / max(total, 1),
        "success_rate_30": success_30 / max(total, 1),
        "mean_best_iou": float(np.mean(ious)) if ious else 0.0,
        "num_samples": total,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument(
        "--variant",
        type=str,
        default="full",
        choices=["vision_only", "baseline", "film_ms", "dcmc", "full"],
    )
    parser.add_argument("--img_size", type=int, default=288)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=96)
    parser.add_argument("--lr", type=float, default=3.5e-4)
    parser.add_argument("--backbone_lr", type=float, default=3e-5)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = GraspAnythingPPDataset(args.data_root, split="train", img_size=args.img_size, augment=True)
    val_ds = GraspAnythingPPDataset(args.data_root, split="val", img_size=args.img_size, augment=False)
    test_ds = GraspAnythingPPDataset(args.data_root, split="test", img_size=args.img_size, augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    model = LGGraspNet(variant=args.variant).to(device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[{args.variant}] Trainable params: {trainable_params/1e6:.2f}M / Total: {total_params/1e6:.2f}M", flush=True)

    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("clip.")]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("clip.")]

    optimizer = torch.optim.AdamW(
        [
            {"params": head_params, "lr": args.lr, "weight_decay": 1e-4},
            {"params": backbone_params, "lr": args.backbone_lr, "weight_decay": 1e-4},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    history = []
    best_val_sr = -1.0
    best_ckpt = os.path.join(args.out_dir, "best.pt")
    target_keys = ("q_gt", "cos_gt", "sin_gt", "w_gt", "h_gt", "mask_gt")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        steps = 0

        for batch in train_loader:
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            targets = {k: batch[k].to(device, non_blocking=True) for k in target_keys}

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(pixel_values, input_ids, attention_mask)
                loss, _ = compute_grasp_loss(out, targets)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running_loss += float(loss.item())
            steps += 1

        scheduler.step()
        val_metrics = evaluate_loader(model, val_loader, device, img_size=args.img_size)
        elapsed = time.time() - t0
        avg_loss = running_loss / max(steps, 1)

        rec = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 4),
            "val_sr25": round(val_metrics["success_rate_25"] * 100, 2),
            "val_sr30": round(val_metrics["success_rate_30"] * 100, 2),
            "val_iou": round(val_metrics["mean_best_iou"] * 100, 2),
            "time_s": round(elapsed, 1),
        }
        history.append(rec)
        print(
            f"[{args.variant}] Epoch {epoch:02d}/{args.epochs} | "
            f"loss={rec['train_loss']:.4f} | val_SR@0.25={rec['val_sr25']:.2f}% | "
            f"val_SR@0.30={rec['val_sr30']:.2f}% | mIoU={rec['val_iou']:.2f}% | {rec['time_s']}s",
            flush=True,
        )

        if val_metrics["success_rate_25"] > best_val_sr:
            best_val_sr = val_metrics["success_rate_25"]
            torch.save(
                {"model": model.state_dict(), "variant": args.variant, "epoch": epoch, "val": val_metrics},
                best_ckpt,
            )

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test_metrics = evaluate_loader(model, test_loader, device, img_size=args.img_size)
    summary = {
        "variant": args.variant,
        "trainable_params_m": round(trainable_params / 1e6, 2),
        "total_params_m": round(total_params / 1e6, 2),
        "best_epoch": ckpt["epoch"],
        "val_sr25": round(ckpt["val"]["success_rate_25"] * 100, 2),
        "test_sr25": round(test_metrics["success_rate_25"] * 100, 2),
        "test_sr30": round(test_metrics["success_rate_30"] * 100, 2),
        "test_miou": round(test_metrics["mean_best_iou"] * 100, 2),
        "history": history,
    }
    with open(os.path.join(args.out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"=== [{args.variant}] TEST RESULTS: SR@0.25={summary['test_sr25']:.2f}% | "
        f"SR@0.30={summary['test_sr30']:.2f}% | mIoU={summary['test_miou']:.2f}% ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
