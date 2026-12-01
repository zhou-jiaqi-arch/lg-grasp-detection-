# LG-GraspNet: Part-Affordance Guided Dual-Path Conditioning for Language-Driven Grasp Detection

Official PyTorch implementation of **LG-GraspNet** for **Language-driven Grasp Detection** on **Grasp-Anything++**.

![Architecture](paper/figures/architecture.png)

## Key Contributions
- **Multi-Scale Vision-Language Backbone + High-Res Boundary Skips**: Interpolates CLIP ViT-B/16 to `288×288` (`18×18` spatial tokens from layers `{4, 8, 12}`) and pairs it with a shallow `ConvEdge` stem (`72×72` & `144×144` skip connections) for sharp gripper geometry alignment.
- **Dual-Path Cross-Modal Conditioning (DCMC)**: Combines sentence-level **Global FiLM** channel modulation with gated **Token-Level Spatial Cross-Attention** over adapted CLIP text tokens.
- **Part-Affordance Guidance (Zero Extra Test-Time Input)**: Supervises an auxiliary part-affordance head with ground-truth part masks during training only (`+0.03M` params), anchoring cross-modal attention onto exact referred parts (e.g., *"mug rim"*, *"key notches"*) and boosting test `SR@0.25` by **+4.41%** to **63.73%**.
- **Confidence-Ordered Gaussian Target Rendering & Continuous Rotation Augmentation**: Prevents lower-confidence antipodal boxes from overwriting top-scoring grasps and enforces `±25°` equivariance.

## Quantitative Results (Grasp-Anything++ Scene-Disjoint Benchmark)
Evaluated on **45,002** prompt-grasp-mask tuples across **7,744** multi-instruction scenes (`36,030` train / `4,415` val / `4,557` test, partitioned strictly by scene hash with zero scene overlap):

| Method / Ablation Variant | Trainable Params | Val SR@0.25 (%) | Test SR@0.25 (%) | Test SR@0.30 (%) | Test mIoU (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Vision-Only (No Text) | 24.40M | 49.04 | 46.83 | 41.34 | 22.71 |
| Concat-Fusion Baseline | 24.14M | 58.12 | 59.07 | 51.63 | 28.14 |
| + Multi-Scale, Edge-Skip & FiLM | 24.51M | 60.57 | 59.73 | 53.24 | 29.14 |
| + Token Cross-Attention (DCMC) | 31.73M | 60.16 | 59.32 | 52.42 | 28.78 |
| **LG-GraspNet (+ Part-Affordance)** | **31.76M** | **63.53** | **63.73** | **56.77** | **30.46** |

## Qualitative Results & Training Curves
Row 3 visualizes the predicted **Part Affordance ($\hat{M}$)** inferred purely from RGB + text at test time, isolating referred parts (mug rim, key notches, pen tip) to guide accurate oriented jaw placement:

![Qualitative Comparison](outputs/qualitative_comparison.png)

![Training Curves](outputs/training_curves.png)

## Repository Structure
```text
lg_grasp_detection/
├── paper/
│   ├── main.tex                  # 2-page CVPR short paper source
│   ├── main.pdf                  # Compiled 2-page CVPR paper
│   ├── cvpr.sty                  # Two-column CVPR style package
│   ├── references.bib            # BibTeX references
│   └── figures/                  # Vector architecture & qualitative figures
├── scripts/
│   ├── prepare_subset.py         # Builds 45k scene-disjoint Grasp-Anything++ subset
│   ├── plot_arch.py              # Generates architecture.pdf / .png
│   ├── run_all_experiments.py    # Trains & evaluates all 5 ablation variants end-to-end
│   └── build_paper.py            # Compiles 2-page CVPR PDF via Tectonic
├── src/
│   ├── dataset.py                # 288px loader, confidence-ordered target maps & rotation aug
│   ├── model.py                  # LG-GraspNet (vision_only, baseline, film_ms, dcmc, full)
│   ├── metrics.py                # Exact rotated-rectangle IoU & SR@0.25/0.30 evaluation
│   ├── train.py                  # BF16 mixed-precision multi-task training & evaluation
│   └── visualize.py              # 4-row qualitative & part-affordance heatmap renderer
└── requirements.txt
```

## Quick Start
```bash
pip install -r requirements.txt

# 1. Build 45k scene-disjoint subset from Grasp-Anything++ archives
python scripts/prepare_subset.py --data_dir data --out_dir data/subset_v2 --num_scenes 9500 --max_samples 45000

# 2. Train LG-GraspNet (or run `python scripts/run_all_experiments.py` for full 5-variant ablation suite)
python -m src.train --data_root data/subset_v2 --out_dir outputs/full --variant full --img_size 288 --epochs 12 --batch_size 96

# 3. Generate qualitative + part-affordance comparison figure
python -m src.visualize --data_root data/subset_v2 \
  --baseline_ckpt outputs/baseline/best.pt \
  --full_ckpt outputs/full/best.pt \
  --out_path outputs/qualitative_comparison.png --img_size 288 --num_examples 4
```
