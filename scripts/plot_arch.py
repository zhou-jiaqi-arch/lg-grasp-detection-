"""
Generate a crisp, vector CVPR-style architecture diagram (architecture.pdf & architecture.png)
for LG-GraspNet v2 (High-Res Edge Skips + DCMC + Part-Affordance Guided Grasp Decoding).
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw_box(ax, x, y, w, h, text, facecolor="#eef4fb", edgecolor="#2b5c8f", fontsize=8.2, bold=False, subtext=None):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=1.25
    )
    ax.add_patch(box)
    weight = "bold" if bold else "normal"
    if subtext:
        ax.text(x + w / 2, y + h * 0.64, text, ha="center", va="center", fontsize=fontsize, fontweight=weight, color="#1a1a1a")
        ax.text(x + w / 2, y + h * 0.27, subtext, ha="center", va="center", fontsize=fontsize - 1.3, color="#444444")
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, fontweight=weight, color="#1a1a1a")


def draw_arrow(ax, x1, y1, x2, y2, color="#333333", lw=1.2, rad=0.0, ls="-"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls
    )
    ax.add_patch(arr)


def main(out_dir: str = None):
    if out_dir is None:
        out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "paper", "figures")
    os.makedirs(out_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10.6, 3.65), dpi=300)
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 3.65)
    ax.axis("off")

    # Dashed DCMC container
    dcmc_bg = FancyBboxPatch(
        (3.85, 0.20), 3.05, 2.55,
        boxstyle="round,pad=0.03,rounding_size=0.10",
        facecolor="#fff9f2", edgecolor="#d97724", linewidth=1.25, linestyle="--"
    )
    ax.add_patch(dcmc_bg)
    ax.text(5.37, 2.61, "Dual-Path Cross-Modal Conditioning (DCMC)", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#b35409")

    # Inputs
    draw_box(ax, 0.12, 2.05, 1.30, 0.85, "RGB Image", facecolor="#e8f5e9", edgecolor="#2e7d32", bold=True, subtext="I ∈ R^{288×288×3}")
    draw_box(ax, 0.12, 0.40, 1.30, 0.85, "Grasp Prompt", facecolor="#fff3e0", edgecolor="#ef6c00", bold=True, subtext='"Hold pen on its cap"')

    # ConvEdge Stem (top strip) + CLIP Vision + CLIP Text
    draw_box(ax, 1.72, 2.95, 1.80, 0.56, "ConvEdge Stem", facecolor="#e0f7fa", edgecolor="#00838f", bold=True, fontsize=8.0, subtext="High-Res Skips (72², 144²)")
    draw_box(ax, 1.72, 1.85, 1.80, 0.82, "CLIP ViT-B/16", facecolor="#e3f2fd", edgecolor="#1565c0", bold=True, subtext="Layers {4,8,12} (18² Grid)")
    draw_box(ax, 1.72, 0.40, 1.80, 0.85, "CLIP Text Encoder", facecolor="#fce4ec", edgecolor="#ad1457", bold=True, subtext="Top-2 Blocks Adapted")

    # Arrows Input -> Encoders
    draw_arrow(ax, 1.42, 2.65, 1.72, 3.20, color="#00838f", rad=0.12)
    draw_arrow(ax, 1.42, 2.38, 1.72, 2.28)
    draw_arrow(ax, 1.42, 0.82, 1.72, 0.82)

    # Inside DCMC
    draw_box(ax, 4.00, 1.72, 1.28, 0.68, "Multi-Scale Proj", facecolor="#e3f2fd", edgecolor="#1565c0", fontsize=7.8, subtext="Concat + Conv 1×1/3×3")
    draw_box(ax, 5.45, 1.72, 1.30, 0.68, "Global FiLM", facecolor="#ffe0b2", edgecolor="#e65100", fontsize=8.0, bold=True, subtext="(1 + γ)·F_ms + β")
    draw_box(ax, 4.10, 0.38, 2.55, 0.78, "Token-Level Spatial Cross-Attn", facecolor="#ffe0b2", edgecolor="#e65100", fontsize=8.0, bold=True, subtext="Q: Visual Patches   K,V: Word Tokens")

    draw_arrow(ax, 3.52, 2.22, 4.00, 2.08)
    draw_arrow(ax, 5.28, 2.06, 5.45, 2.06)

    # Text -> FiLM and Cross-Attn
    draw_arrow(ax, 3.52, 0.98, 6.10, 1.72, color="#ad1457", rad=-0.16)
    ax.text(4.65, 1.38, "t_cls", fontsize=7.2, color="#ad1457", fontweight="bold")
    draw_arrow(ax, 3.52, 0.68, 4.10, 0.68, color="#ad1457")
    ax.text(3.68, 0.82, "T_tok", fontsize=7.0, color="#ad1457", fontweight="bold")
    draw_arrow(ax, 5.85, 1.72, 5.60, 1.16, color="#e65100")

    # Gated fusion node
    gate = FancyBboxPatch((7.10, 1.18), 0.46, 0.46, boxstyle="circle,pad=0.02", facecolor="#fff3e0", edgecolor="#d97724", linewidth=1.25)
    ax.add_patch(gate)
    ax.text(7.33, 1.41, "⊕", ha="center", va="center", fontsize=11.5, fontweight="bold", color="#b35409")
    ax.text(7.33, 0.94, "Gate σ(α)", ha="center", va="center", fontsize=6.9, color="#b35409")

    draw_arrow(ax, 6.75, 2.06, 7.33, 1.65, color="#333333", rad=-0.15)
    draw_arrow(ax, 6.65, 0.77, 7.33, 1.18, color="#e65100", rad=0.15)

    # Skip-Connected ResDecoder + Part-Affordance Head + Grasp Heads
    draw_box(ax, 7.78, 2.40, 2.65, 0.82, "Skip-Connected ResDecoder", facecolor="#ede7f6", edgecolor="#4527a0", bold=True, subtext="4× ResUp (18²→288²) + Edge Skips")
    draw_box(ax, 7.78, 1.30, 2.65, 0.80, "Part-Affordance Guidance", facecolor="#fff8e1", edgecolor="#f57f17", bold=True, subtext="Aux Mask M̂ Supervision & Spatial Gate")
    draw_box(ax, 7.78, 0.25, 2.65, 0.78, "5-Param Grasp Maps", facecolor="#e8f5e9", edgecolor="#2e7d32", bold=True, subtext="{Q, cos2θ, sin2θ, w, h} → Oriented Rect")

    # Long skip connection arrow from ConvEdge Stem -> ResDecoder
    draw_arrow(ax, 3.52, 3.25, 7.78, 2.95, color="#00838f", lw=1.25, ls="--", rad=-0.04)
    ax.text(5.65, 3.33, "Boundary Skip Connections (72×72, 144×144)", ha="center", va="center", fontsize=7.3, color="#006064", fontweight="bold")

    draw_arrow(ax, 7.57, 1.41, 7.78, 2.68, rad=-0.12)
    draw_arrow(ax, 9.10, 2.40, 9.10, 2.10)
    draw_arrow(ax, 9.10, 1.30, 9.10, 1.03)

    plt.tight_layout(pad=0.04)
    pdf_path = os.path.join(out_dir, "architecture.pdf")
    png_path = os.path.join(out_dir, "architecture.png")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.savefig(png_path, bbox_inches="tight", dpi=260)
    plt.close(fig)
    print("Saved v2 architecture:", pdf_path, png_path)


if __name__ == "__main__":
    main()
