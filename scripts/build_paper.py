"""
Regenerate architecture.pdf and 4-scene qualitative figure, compile 2-page CVPR paper
with Tectonic, and render PDF pages to PNGs for strict visual & page-count verification.
"""

import glob
import os
import shutil
import subprocess
from plot_arch import main as plot_arch_main

ROOT = "/home/ai007/lg_grasp_detection"
PY = "/home/ai007/miniconda3/envs/dynamicvla/bin/python"
TEC = os.path.join(ROOT, "bin/tectonic")
PAPER_DIR = os.path.join(ROOT, "paper")
FIG_DIR = os.path.join(PAPER_DIR, "figures")


def main():
    env = os.environ.copy()
    env["http_proxy"] = "http://127.0.0.1:7897"
    env["https_proxy"] = "http://127.0.0.1:7897"
    env["PYTHONPATH"] = ROOT
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

    os.makedirs(FIG_DIR, exist_ok=True)
    plot_arch_main(FIG_DIR)

    qual_path = os.path.join(FIG_DIR, "qualitative_comparison.png")
    if not os.path.exists(qual_path):
        print("1. Generating 4-scene deduplicated qualitative figure...")
        subprocess.run(
            [
                PY, "-m", "src.visualize",
                "--data_root", os.path.join(ROOT, "data/subset"),
                "--baseline_ckpt", os.path.join(ROOT, "outputs/baseline/best.pt"),
                "--full_ckpt", os.path.join(ROOT, "outputs/full/best.pt"),
                "--out_path", qual_path,
                "--num_examples", "4",
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )
        shutil.copy2(qual_path, os.path.join(ROOT, "outputs/qualitative_comparison.png"))

    print("2. Compiling paper/main.tex with Tectonic...")
    for old_png in glob.glob(os.path.join(PAPER_DIR, "page-*.png")):
        os.remove(old_png)
    subprocess.run([TEC, "main.tex"], cwd=PAPER_DIR, env=env, check=True)

    print("3. Rendering PDF pages via pdftoppm...")
    subprocess.run(["pdftoppm", "-png", "-r", "180", "main.pdf", "page"], cwd=PAPER_DIR, check=True)
    pages = sorted(glob.glob(os.path.join(PAPER_DIR, "page-*.png")))
    print(f"TOTAL RENDERED PAGES: {len(pages)} -> {[os.path.basename(p) for p in pages]}")


if __name__ == "__main__":
    main()
