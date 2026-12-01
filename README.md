# LG-GraspNet: Dual-Path Language Conditioning for Part-Aware Grasp Detection

Official PyTorch implementation of **LG-GraspNet** (*Language-Guided Multi-Scale Grasp Network with Dual-Path Cross-Modal Conditioning*) for **Language-driven Grasp Detection** on **Grasp-Anything++**.

![Architecture](paper/figures/architecture.png)

## Highlights
- **Multi-Scale Vision-Language Representation**: Extracts intermediate and deep spatial patch grids (`{4, 8, 12}`) from CLIP ViT-B/16 alongside both sentence-level (`t_cls`) and word-level (`T_tok`) text embeddings, fine-tuning only the top two visual transformer blocks.
- **Dual-Path Cross-Modal Conditioning (DCMC)**:
  1. **Global FiLM Modulation**: Suppresses irrelevant object channels using sentence-level context.
  2. **Gated Token-Level Spatial Cross-Attention**: Grounds visual patches directly onto individual prompt words (e.g., *"cap"*, *"handle"*, *"paper"*) via learnable gating.
- **Fast Single-GPU Training**: Trains in ~7 minutes per model (15 epochs, BF16, batch size 96) on a single RTX 4090 using weighted BCE+Dice quality supervision and positive-masked Smooth-L1 regression.

## Quantitative Results (Grasp-Anything++ Scene-Disjoint Benchmark)
Evaluated on **15,002** prompt-grasp pairs across **2,580** multi-instruction scenes (`12,021` train / `1,507` val / `1,474` test, partitioned strictly by scene hash with zero scene overlap):

| Method / Variant | Trainable Params | Val SR@0.25 (%) | Test SR@0.25 (%) | Test SR@0.30 (%) |
| :--- | :---: | :---: | :---: | :---: |
| Vision-Only (No Text) | 17.31M | 44.06 | 44.57 | 34.94 |
| Concat-Fusion Baseline | 17.05M | 54.15 | 55.63 | 46.20 |
| + Multi-Scale & Global FiLM | 17.25M | **55.87** | 55.83 | 47.42 |
| **LG-GraspNet (Full DCMC)** | **18.17M** | 55.34 | **56.78** | **48.30** |

## Qualitative Results & Training Curves
![Qualitative Comparison](outputs/qualitative_comparison.png)

![Training Curves](outputs/training_curves.png)

## Repository Structure
```text
lg_grasp_detection/
├── paper/
│   ├── main.tex                  # 2-page CVPR short paper source
│   ├── cvpr.sty                  # Two-column CVPR style package
│   ├── references.bib            # BibTeX references
│   └── figures/                  # Vector architecture & qualitative figures
├── scripts/
│   ├── prepare_subset.py         # Builds scene-disjoint Grasp-Anything++ benchmark via HTTP Range
│   ├── plot_arch.py              # Generates architecture.pdf / .png
│   ├── run_all_experiments.py    # Trains & evaluates all 4 ablation variants end-to-end
│   └── build_paper.py            # Compiles 2-page CVPR PDF via Tectonic
├── src/
│   ├── dataset.py                # Dataset loader & dense target generator (Q, cos2θ, sin2θ, w, h)
│   ├── model.py                  # LG-GraspNet (vision_only, baseline, film_ms, full)
│   ├── metrics.py                # Exact rotated-rectangle IoU & SR@0.25/0.30 evaluation
│   ├── train.py                  # BF16 mixed-precision training & evaluation loop
│   └── visualize.py              # Qualitative comparison renderer
└── requirements.txt
```

## Quick Start
```bash
pip install -r requirements.txt

# 1. Build scene-disjoint subset from Grasp-Anything++ archives
python scripts/prepare_subset.py --data_dir data --out_dir data/subset --num_scenes 4200 --max_samples 15000

# 2. Train LG-GraspNet (or run `python scripts/run_all_experiments.py` for full ablation suite)
python -m src.train --data_root data/subset --out_dir outputs/full --variant full --epochs 15 --batch_size 96

# 3. Generate qualitative comparison figure
python -m src.visualize --data_root data/subset \
  --baseline_ckpt outputs/baseline/best.pt \
  --full_ckpt outputs/full/best.pt \
  --out_path outputs/qualitative_comparison.png --num_examples 4
```
