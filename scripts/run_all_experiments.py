"""
End-to-end experiment runner on RTX 4090:
  1. Prepares the scene-disjoint Grasp-Anything++ subset (if not already built)
  2. Pre-caches CLIP ViT-B/16 weights
  3. Trains and evaluates all 4 ablation variants:
       - vision_only (Traditional grasp detection without language)
       - baseline    (Single-scale ViT + Concat language fusion)
       - film_ms     (Multi-scale ViT + Global FiLM modulation)
       - full        (LG-GraspNet: Multi-scale ViT + Global FiLM + Token-Level Spatial Cross-Attention)
  4. Generates qualitative comparison and training convergence figures
"""

import json
import os
import subprocess
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/home/ai007/lg_grasp_detection"
PY = "/home/ai007/miniconda3/envs/dynamicvla/bin/python"
SUBSET_DIR = os.path.join(ROOT, "data/subset")
OUT_ROOT = os.path.join(ROOT, "outputs")


def run_cmd(cmd, env):
    print("\n>>> RUNNING:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def plot_training_curves():
    variants = [
        ("vision_only", "Vision-Only (No Text)", "#888888", "--"),
        ("baseline", "Concat Baseline", "#e07b39", "-."),
        ("film_ms", "Multi-Scale + FiLM", "#2b8cbe", "-"),
        ("full", "LG-GraspNet (Ours)", "#d92b2b", "-"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6), dpi=220)
    for key, label, color, ls in variants:
        rpath = os.path.join(OUT_ROOT, key, "results.json")
        if not os.path.exists(rpath):
            continue
        with open(rpath, "r") as f:
            data = json.load(f)
        epochs = [h["epoch"] for h in data["history"]]
        losses = [h["train_loss"] for h in data["history"]]
        srs = [h["val_sr25"] for h in data["history"]]
        lw = 2.2 if key == "full" else 1.6
        ax1.plot(epochs, losses, label=label, color=color, linestyle=ls, linewidth=lw)
        ax2.plot(epochs, srs, label=label, color=color, linestyle=ls, linewidth=lw, marker="o", markersize=3)

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training Loss")
    ax1.set_title("Training Loss Convergence")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation SR@0.25 (%)")
    ax2.set_title("Validation Grasp Success Rate")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8, loc="lower right")

    plt.tight_layout()
    out_fig = os.path.join(OUT_ROOT, "training_curves.png")
    plt.savefig(out_fig, bbox_inches="tight", dpi=220)
    plt.close(fig)
    print("Saved training curves to", out_fig, flush=True)


def main():
    env = os.environ.copy()
    env["http_proxy"] = "http://127.0.0.1:7897"
    env["https_proxy"] = "http://127.0.0.1:7897"
    env["PYTHONPATH"] = ROOT
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

    os.makedirs(OUT_ROOT, exist_ok=True)

    # 1. Prepare subset if needed
    stats_file = os.path.join(SUBSET_DIR, "subset_stats.json")
    if not os.path.exists(stats_file):
        run_cmd(
            [PY, "-u", "scripts/prepare_subset.py", "--num_scenes", "4200", "--max_samples", "15000"],
            env=env,
        )
    else:
        print("Subset already prepared:", stats_file, flush=True)

    # 2. Pre-cache CLIP weights once
    run_cmd(
        [
            PY,
            "-c",
            "from transformers import CLIPModel, CLIPTokenizer; "
            "CLIPTokenizer.from_pretrained('openai/clip-vit-base-patch16'); "
            "CLIPModel.from_pretrained('openai/clip-vit-base-patch16'); "
            "print('CLIP cached successfully')",
        ],
        env=env,
    )

    # 3. Train & evaluate all 4 variants
    for variant in ["vision_only", "baseline", "film_ms", "full"]:
        res_path = os.path.join(OUT_ROOT, variant, "results.json")
        if os.path.exists(res_path):
            print(f"Skipping {variant}, results already exist at {res_path}", flush=True)
            continue
        run_cmd(
            [
                PY,
                "-m",
                "src.train",
                "--data_root",
                SUBSET_DIR,
                "--out_dir",
                os.path.join(OUT_ROOT, variant),
                "--variant",
                variant,
                "--epochs",
                "15",
                "--batch_size",
                "96",
                "--lr",
                "3e-4",
                "--backbone_lr",
                "3e-5",
            ],
            env=env,
        )

    # 4. Generate figures
    run_cmd(
        [
            PY,
            "-m",
            "src.visualize",
            "--data_root",
            SUBSET_DIR,
            "--baseline_ckpt",
            os.path.join(OUT_ROOT, "baseline", "best.pt"),
            "--full_ckpt",
            os.path.join(OUT_ROOT, "full", "best.pt"),
            "--out_path",
            os.path.join(OUT_ROOT, "qualitative_comparison.png"),
            "--num_examples",
            "5",
        ],
        env=env,
    )
    plot_training_curves()

    # 5. Summary table
    summary_all = {}
    print("\n================ FINAL BENCHMARK SUMMARY ================")
    for variant in ["vision_only", "baseline", "film_ms", "full"]:
        with open(os.path.join(OUT_ROOT, variant, "results.json"), "r") as f:
            r = json.load(f)
        summary_all[variant] = {k: v for k, v in r.items() if k != "history"}
        print(
            f"{variant:12s} | Params(Train): {r['trainable_params_m']:5.2f}M | "
            f"SR@0.25: {r['test_sr25']:5.2f}% | SR@0.30: {r['test_sr30']:5.2f}% | mIoU: {r['test_miou']:5.2f}%"
        )
    with open(os.path.join(OUT_ROOT, "all_summary.json"), "w") as f:
        json.dump(summary_all, f, indent=2)
    print("=========================================================", flush=True)


if __name__ == "__main__":
    main()
