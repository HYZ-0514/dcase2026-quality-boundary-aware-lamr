from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch


ROOT = Path("/home/dcase_task6/houyingzhao/dcase2026_task6_baseline_longcm_UVCOM")
OUT_PNG = ROOT / "image_modified_paper_cn.png"
OUT_SVG = ROOT / "image_modified_paper_cn.svg"

FONT_REGULAR = FontProperties(
    fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
)
FONT_BOLD = FontProperties(
    fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
)


def add_text(ax, x, y, text, size=11, bold=False, color="#222222", ha="center", va="center", z=10):
    ax.text(
        x,
        y,
        text,
        ha=ha,
        va=va,
        fontsize=size,
        color=color,
        fontproperties=FONT_BOLD if bold else FONT_REGULAR,
        zorder=z,
    )


def add_box(ax, x, y, w, h, text="", fc="#FFFFFF", ec="#222222", lw=1.8, radius=0.18, size=11,
            bold=False, color="#222222", z=2):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=z,
    )
    ax.add_patch(patch)
    if text:
        add_text(ax, x + w / 2, y + h / 2, text, size=size, bold=bold, color=color, z=z + 1)
    return patch


def add_arrow(ax, x1, y1, x2, y2, lw=1.7, color="#222222", ms=14, z=6):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=ms,
            linewidth=lw,
            color=color,
            zorder=z,
        )
    )


def main():
    fig, ax = plt.subplots(figsize=(15.5, 7.6), dpi=180)
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 7.6)
    ax.axis("off")

    palette = {
        "audio": "#4F87C8",
        "text": "#F4A340",
        "fusion": "#DCE8F7",
        "refine": "#E6F2EA",
        "detr": "#EFEFEF",
        "output": "#FFF1CF",
        "aux": "#FCE7E7",
        "line": "#2A2A2A",
        "muted": "#6A6A6A",
        "white": "#FFFFFF",
    }

    ax.add_patch(Rectangle((0, 0), 15.5, 7.6, facecolor=palette["white"], edgecolor="none"))

    add_text(ax, 7.75, 7.08, "长音频时刻定位的改进模型结构", size=20, bold=True)

    # Left inputs
    add_box(ax, 0.45, 4.95, 1.95, 1.05, "输入音频\n（滑动窗口）", fc=palette["white"], ec=palette["line"], size=12)
    add_box(ax, 0.45, 2.55, 1.95, 1.05, "文本查询", fc=palette["white"], ec=palette["line"], size=12)
    add_text(ax, 1.42, 1.95, "\"Spectators watch\nsports and cheer.\"", size=11, color=palette["muted"])

    # Feature extraction
    add_box(ax, 3.0, 1.4, 2.35, 4.85, "", fc=palette["white"], ec=palette["line"], radius=0.16)
    add_text(ax, 4.18, 5.7, "特征提取", size=16, bold=True)
    add_box(ax, 3.4, 4.2, 1.55, 0.95, "音频编码器", fc=palette["audio"], ec=palette["line"], size=12.5, bold=True, color="#FFFFFF")
    add_box(ax, 3.4, 2.65, 1.55, 0.95, "文本编码器", fc=palette["text"], ec=palette["line"], size=12.5, bold=True, color="#FFFFFF")
    add_text(ax, 4.18, 1.85, "得到音频 / 文本 token 特征", size=11.5, color=palette["muted"])

    # Section headers
    add_text(ax, 7.95, 6.1, "跨模态语义增强", size=16, bold=True)
    add_text(ax, 12.45, 6.1, "DETR 检测头", size=16, bold=True)

    # Semantic refinement blocks
    add_box(ax, 6.0, 4.75, 2.05, 1.15, "双向跨模态编码\nT2V + V2T", fc=palette["fusion"], ec=palette["line"], size=12.5, bold=True)
    add_box(ax, 8.6, 4.75, 2.05, 1.15, "语义原型聚合\nEM-RBF", fc=palette["fusion"], ec=palette["line"], size=12.5, bold=True)
    add_box(ax, 8.6, 2.95, 2.05, 1.15, "长音频细化\n局部卷积 + BMRW", fc=palette["refine"], ec=palette["line"], size=12.5, bold=True)
    add_box(ax, 11.15, 3.85, 2.05, 1.15, "全局记忆更新", fc=palette["refine"], ec=palette["line"], size=13, bold=True)

    add_text(ax, 7.02, 4.4, "语义交互", size=10.8, color=palette["muted"])
    add_text(ax, 9.62, 4.4, "全局抽象", size=10.8, color=palette["muted"])
    add_text(ax, 9.62, 2.6, "长序列增强", size=10.8, color=palette["muted"])

    # DETR head
    add_box(ax, 11.15, 1.95, 2.05, 1.15, "查询初始化\n文本语义 + SlotAttention", fc=palette["detr"], ec=palette["line"], size=12.2, bold=True)
    add_box(ax, 13.7, 3.75, 1.1, 1.15, "Transformer\nEncoder", fc=palette["detr"], ec=palette["line"], size=11.5, bold=True)
    add_box(ax, 13.7, 1.95, 1.1, 1.15, "Transformer\nDecoder", fc=palette["detr"], ec=palette["line"], size=11.5, bold=True)
    add_box(ax, 13.7, 5.45, 1.1, 0.8, "时刻预测", fc=palette["output"], ec=palette["line"], size=12.5, bold=True)

    add_text(ax, 12.18, 1.65, "文本感知事件查询", size=10.8, color=palette["muted"])

    # Auxiliary supervision
    add_box(
        ax,
        6.4,
        0.38,
        4.9,
        0.8,
        "辅助监督：显著性监督 + 音频文本相似度学习 + 难负样本挖掘",
        fc=palette["aux"],
        ec="#C76262",
        lw=1.6,
        radius=0.16,
        size=11.8,
        color="#8B3B3B",
    )
    add_text(ax, 13.0, 0.72, "损失 = 边界回归 + 分类 + 显著性 + 相似度", size=11.8, color=palette["muted"])

    # Arrows
    add_arrow(ax, 2.4, 5.47, 3.0, 5.47)
    add_arrow(ax, 2.4, 3.07, 3.0, 3.07)

    add_arrow(ax, 5.35, 4.68, 6.0, 5.3)
    add_arrow(ax, 5.35, 3.2, 6.0, 5.0)

    add_arrow(ax, 8.05, 5.32, 8.6, 5.32)
    add_arrow(ax, 9.62, 4.75, 9.62, 4.1)
    add_arrow(ax, 10.65, 3.53, 11.15, 4.42)

    add_arrow(ax, 13.2, 4.42, 13.7, 4.42)
    add_arrow(ax, 12.17, 3.85, 12.17, 3.1)
    add_arrow(ax, 13.2, 2.52, 13.7, 2.52)
    add_arrow(ax, 14.25, 4.9, 14.25, 5.45)
    add_arrow(ax, 14.25, 3.75, 14.25, 3.1)

    plt.tight_layout(pad=0.4)
    fig.savefig(OUT_PNG, bbox_inches="tight", facecolor=palette["white"])
    fig.savefig(OUT_SVG, bbox_inches="tight", facecolor=palette["white"])
    print(OUT_PNG)
    print(OUT_SVG)


if __name__ == "__main__":
    main()
