"""
End-to-end LG-GraspNet v2 experiment pipeline on RTX 4090:
  0. Downloads part_mask.zip via 16-stream parallel HTTP Range if not already complete
  1. Builds expanded 45,000-sample scene-disjoint subset_v2 with binary part masks
  2. Trains & evaluates all 5 controlled ablation variants at 288x288 resolution:
       - vision_only : Single-scale ViT + ResDecoder (No Text)
       - baseline    : Single-scale ViT + Global Text Concatenation
       - film_ms     : Multi-scale ViT {4,8,12} + ConvEdge Skip + Global FiLM
       - dcmc        : + Gated Token-Level Spatial Cross-Attention & Top-2 Text Tuning
       - full        : + Auxiliary Part-Mask Supervision & Part-Affordance Refinement (LG-GraspNet v2)
  3. Generates 4-row qualitative comparison (with Part Affordance heatmaps) & training curves
"""

import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import requests

ROOT = "/home/ai007/lg_grasp_detection"
PY = "/home/ai007/miniconda3/envs/dynamicvla/bin/python"
SUBSET_DIR = os.path.join(ROOT, "data/subset_v2")
OUT_ROOT = os.path.join(ROOT, "outputs_v2")
MASK_ZIP = os.path.join(ROOT, "data/part_mask.zip")
MASK_SIZE = 4793595253


def ensure_part_mask_zip(proxy_url: str = "http://127.0.0.1:7897"):
    if os.path.exists(MASK_ZIP) and os.path.getsize(MASK_ZIP) == MASK_SIZE:
        # Verify EOCD signature at tail
        with open(MASK_ZIP, "rb") as f:
            f.seek(MASK_SIZE - 64)
            tail = f.read(64)
        if b"PK\x05\x06" in tail:
            print("part_mask.zip already verified complete!", flush=True)
            return

    print("Downloading part_mask.zip via 16-worker parallel HTTP Range...", flush=True)
    url = "https://huggingface.co/datasets/airvlab/Grasp-Anything-pp/resolve/main/part_mask.zip"
    proxies = {"http": proxy_url, "https": proxy_url}
    r0 = requests.get(url, headers={"Range": "bytes=0-15"}, proxies=proxies, allow_redirects=True, timeout=30)
    cdn_url = r0.url

    with open(MASK_ZIP, "wb") as f:
        f.truncate(MASK_SIZE)

    chunk = 32 * 1024 * 1024
    ranges = [(s, min(s + chunk - 1, MASK_SIZE - 1)) for s in range(0, MASK_SIZE, chunk)]

    def fetch_part(se):
        s, e = se
        expected = e - s + 1
        for attempt in range(8):
            try:
                with requests.get(cdn_url, headers={"Range": f"bytes={s}-{e}"}, proxies=proxies, stream=True, timeout=60) as r:
                    r.raise_for_status()
                    buf = bytearray()
                    for blk in r.iter_content(chunk_size=1024 * 1024):
                        if blk:
                            buf.extend(blk)
                    if len(buf) == expected:
                        with open(MASK_ZIP, "r+b") as f:
                            f.seek(s)
                            f.write(buf)
                        return expected
            except Exception:
                time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"Failed range {s}-{e}")

    t0 = time.time()
    done_bytes = 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(fetch_part, rg) for rg in ranges]
        for i, fut in enumerate(as_completed(futs), 1):
            done_bytes += fut.result()
            if i % 15 == 0 or i == len(ranges):
                dt = time.time() - t0
                print(
                    f"  part_mask.zip: {i}/{len(ranges)} ({done_bytes/1e9:.2f}/{MASK_SIZE/1e9:.2f} GB) "
                    f"@ {(done_bytes/1e6)/max(dt,0.1):.1f} MB/s",
                    flush=True,
                )
    print(f"Downloaded part_mask.zip in {time.time()-t0:.1f}s", flush=True)


def run_cmd(cmd, env):
    print("\n>>> RUNNING:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def plot_training_curves():
    variants = [
        ("vision_only", "Vision-Only (No Text)", "#888888", "--"),
        ("baseline", "Concat Baseline", "#e07b39", "-."),
        ("film_ms", "+ Multi-Scale, Skip & FiLM", "#2b8cbe", "-"),
        ("dcmc", "+ Token Cross-Attn (DCMC)", "#7b3294", "-"),
        ("full", "LG-GraspNet v2 (Ours)", "#d92b2b", "-"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.7), dpi=220)
    for key, label, color, ls in variants:
        rpath = os.path.join(OUT_ROOT, key, "results.json")
        if not os.path.exists(rpath):
            continue
        with open(rpath, "r") as f:
            data = json.load(f)
        epochs = [h["epoch"] for h in data["history"]]
        losses = [h["train_loss"] for h in data["history"]]
        srs = [h["val_sr25"] for h in data["history"]]
        lw = 2.3 if key == "full" else 1.5
        ax1.plot(epochs, losses, label=label, color=color, linestyle=ls, linewidth=lw)
        ax2.plot(epochs, srs, label=label, color=color, linestyle=ls, linewidth=lw, marker="o", markersize=3)

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training Loss")
    ax1.set_title("Training Loss Convergence")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.8)

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation SR@0.25 (%)")
    ax2.set_title("Validation Grasp Success Rate")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7.8, loc="lower right")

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

    # 0. Ensure part_mask.zip
    ensure_part_mask_zip()

    # 1. Prepare subset_v2
    stats_file = os.path.join(SUBSET_DIR, "subset_stats.json")
    if not os.path.exists(stats_file):
        run_cmd(
            [PY, "-u", "scripts/prepare_subset.py", "--out_dir", SUBSET_DIR, "--num_scenes", "9500", "--max_samples", "45000"],
            env=env,
        )
    else:
        print("Subset v2 already prepared:", stats_file, flush=True)

    # 2. Train & evaluate all 5 variants (CLIP is already cached locally -> offline mode avoids HF HEAD latency!)
    train_env = env.copy()
    train_env["HF_HUB_OFFLINE"] = "1"
    all_variants = ["vision_only", "baseline", "film_ms", "dcmc", "full"]
    for variant in all_variants:
        res_path = os.path.join(OUT_ROOT, variant, "results.json")
        if os.path.exists(res_path):
            print(f"Skipping {variant}, results already exist at {res_path}", flush=True)
            continue
        run_cmd(
            [
                PY, "-m", "src.train",
                "--data_root", SUBSET_DIR,
                "--out_dir", os.path.join(OUT_ROOT, variant),
                "--variant", variant,
                "--img_size", "288",
                "--epochs", "12",
                "--batch_size", "96",
                "--lr", "3.5e-4",
                "--backbone_lr", "3e-5",
            ],
            env=train_env,
        )

    # 3. Generate figures
    run_cmd(
        [
            PY, "-m", "src.visualize",
            "--data_root", SUBSET_DIR,
            "--baseline_ckpt", os.path.join(OUT_ROOT, "baseline", "best.pt"),
            "--full_ckpt", os.path.join(OUT_ROOT, "full", "best.pt"),
            "--out_path", os.path.join(OUT_ROOT, "qualitative_comparison.png"),
            "--img_size", "288",
            "--num_examples", "4",
        ],
        env=train_env,
    )
    plot_training_curves()

    # 4. Summary table
    summary_all = {}
    print("\n================ FINAL V2 BENCHMARK SUMMARY ================")
    for variant in all_variants:
        with open(os.path.join(OUT_ROOT, variant, "results.json"), "r") as f:
            r = json.load(f)
        summary_all[variant] = {k: v for k, v in r.items() if k != "history"}
        print(
            f"{variant:12s} | Params: {r['trainable_params_m']:5.2f}M | "
            f"Val SR: {r['val_sr25']:5.2f}% | Test SR@0.25: {r['test_sr25']:5.2f}% | "
            f"Test SR@0.30: {r['test_sr30']:5.2f}% | mIoU: {r['test_miou']:5.2f}%"
        )
    with open(os.path.join(OUT_ROOT, "all_summary.json"), "w") as f:
        json.dump(summary_all, f, indent=2)
    print("============================================================", flush=True)


if __name__ == "__main__":
    main()
