"""
Generate a clean, vector CVPR-style architecture diagram (architecture.pdf & architecture.png)
for LG-GraspNet with Dual-Path Cross-Modal Conditioning (DCMC).
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw_box(ax, x, y, w, h, text, facecolor="#eef4fb", edgecolor="#2b5c8f", fontsize=8.5, bold=False, subtext=None):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=1.3
    )
    ax.add_patch(box)
    weight = "bold" if bold else "normal"
    if subtext:
        ax.text(x + w / 2, y + h * 0.63, text, ha="center", va="center", fontsize=fontsize, fontweight=weight, color="#1a1a1a")
        ax.text(x + w / 2, y + h * 0.28, subtext, ha="center", va="center", fontsize=fontsize - 1.3, color="#444444")
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, fontweight=weight, color="#1a1a1a")


def draw_arrow(ax, x1, y1, x2, y2, color="#333333", lw=1.2, rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw
    )
    ax.add_patch(arr)


def main(out_dir: str = None):
    if out_dir is None:
        out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "paper", "figures")
    os.makedirs(out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.2, 3.35), dpi=300)
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 3.35)
    ax.axis("off")

    # Dashed DCMC container
    dcmc_bg = FancyBboxPatch(
        (4.05, 0.25), 3.15, 2.85,
        boxstyle="round,pad=0.03,rounding_size=0.10",
        facecolor="#fff9f2", edgecolor="#d97724", linewidth=1.3, linestyle="--"
    )
    ax.add_patch(dcmc_bg)
    ax.text(5.62, 2.95, "Dual-Path Cross-Modal Conditioning (DCMC)", ha="center", va="center",
            fontsize=8.5, fontweight="bold", color="#b35409")

    # Inputs
    draw_box(ax, 0.15, 2.05, 1.35, 0.90, "RGB Image", facecolor="#e8f5e9", edgecolor="#2e7d32", bold=True, subtext="I ∈ R^{224×224×3}")
    draw_box(ax, 0.15, 0.45, 1.35, 0.90, "Grasp Prompt", facecolor="#fff3e0", edgecolor="#ef6c00", bold=True, subtext='"Grasp cup at handle"')

    # CLIP Encoders
    draw_box(ax, 1.85, 2.05, 1.80, 0.90, "CLIP Vision ViT-B/16", facecolor="#e3f2fd", edgecolor="#1565c0", bold=True, subtext="Layers {4, 8, 12} (Top-2 Tuned)")
    draw_box(ax, 1.85, 0.45, 1.80, 0.90, "CLIP Text Encoder", facecolor="#fce4ec", edgecolor="#ad1457", bold=True, subtext="Frozen Transformer")

    # Arrows Input -> Encoders
    draw_arrow(ax, 1.50, 2.50, 1.85, 2.50)
    draw_arrow(ax, 1.50, 0.90, 1.85, 0.90)

    # Inside DCMC
    draw_box(ax, 4.22, 2.05, 1.35, 0.72, "Multi-Scale Proj", facecolor="#e3f2fd", edgecolor="#1565c0", fontsize=8.0, subtext="Concat + Conv 1×1/3×3")
    draw_box(ax, 5.75, 2.05, 1.30, 0.72, "Global FiLM", facecolor="#ffe0b2", edgecolor="#e65100", fontsize=8.2, bold=True, subtext="(1 + γ)·F_ms + β")
    draw_box(ax, 4.35, 0.50, 2.55, 0.85, "Token-Level Spatial Cross-Attn", facecolor="#ffe0b2", edgecolor="#e65100", fontsize=8.2, bold=True, subtext="Q: Visual Patches   K,V: Word Tokens")

    # Arrows into DCMC
    draw_arrow(ax, 3.65, 2.50, 4.22, 2.42)
    draw_arrow(ax, 5.57, 2.42, 5.75, 2.42)

    # Sentence vector t_cls -> Global FiLM
    draw_arrow(ax, 3.65, 1.08, 6.40, 2.05, color="#ad1457", rad=-0.18)
    ax.text(4.85, 1.67, "t_cls (Global)", fontsize=7.3, color="#ad1457", fontweight="bold")

    # Word tokens T_tok -> Cross-Attn
    draw_arrow(ax, 3.65, 0.78, 4.35, 0.78, color="#ad1457")
    ax.text(3.84, 0.93, "T_tok", fontsize=7.2, color="#ad1457", fontweight="bold")

    # FiLM -> Cross-Attn (Q)
    draw_arrow(ax, 6.15, 2.05, 5.85, 1.35, color="#e65100")

    # Gated fusion node
    gate = FancyBboxPatch((7.42, 1.35), 0.52, 0.52, boxstyle="circle,pad=0.02", facecolor="#fff3e0", edgecolor="#d97724", linewidth=1.3)
    ax.add_patch(gate)
    ax.text(7.68, 1.61, "⊕", ha="center", va="center", fontsize=12, fontweight="bold", color="#b35409")
    ax.text(7.72, 1.02, "Gate σ(α)", ha="center", va="center", fontsize=7.2, color="#b35409")

    draw_arrow(ax, 7.05, 2.41, 7.68, 1.88, color="#333333", rad=-0.15)
    draw_arrow(ax, 6.90, 0.92, 7.68, 1.35, color="#e65100", rad=0.15)

    # Decoder & Output Heads
    draw_box(ax, 8.15, 1.85, 1.85, 0.95, "Multi-Scale ResDecoder", facecolor="#ede7f6", edgecolor="#4527a0", bold=True, subtext="4× Bilinear ResUp (14²→224²)")
    draw_box(ax, 8.15, 0.45, 1.85, 0.95, "5-Param Grasp Maps", facecolor="#e8f5e9", edgecolor="#2e7d32", bold=True, subtext="{Q, cos2θ, sin2θ, w, h} → Rect")

    draw_arrow(ax, 7.95, 1.61, 8.15, 2.25)
    draw_arrow(ax, 9.07, 1.85, 9.07, 1.40)

    plt.tight_layout(pad=0.05)
    pdf_path = os.path.join(out_dir, "architecture.pdf")
    png_path = os.path.join(out_dir, "architecture.png")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.savefig(png_path, bbox_inches="tight", dpi=260)
    plt.close(fig)
    print("Saved:", pdf_path, png_path)


if __name__ == "__main__":
    main()
