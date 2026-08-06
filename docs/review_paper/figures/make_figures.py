"""Generate print-ready figures for the IEEE review paper.

Design constraints (IEEE conference proceedings, printed, often in greyscale):
  * every palette is either a single series or a MONOTONIC single-hue ramp, so
    the figure survives desaturation;
  * hatching carries any distinction that colour alone would otherwise carry;
  * grid and axes are hairline and recessive; no top/right spines;
  * no pie/donut (part-to-whole and magnitude both go to horizontal bars);
  * Times New Roman at 7-8pt to match the manuscript body text;
  * 300 dpi, sized to the IEEE column (3.4 in) or full text width (7.16 in).

Run:  python make_figures.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------------------- design tokens
INK = "#1a1a19"        # text primary
INK2 = "#52514e"       # text secondary
GRID = "#dcdbd6"       # recessive hairline
SURFACE = "#ffffff"
ACCENT = "#eb6834"     # validated slot 2 - reserved for CAVEAT marks only
BAR = "#5b7fa6"        # single-series default
BAR_LIGHT = "#c3d0dd"  # "absence" tint of the same hue

# monotonic light -> dark ramps (verified below)
RAMP_TONE = ["#e8ded1", "#c0a181", "#8a6446", "#4a3324"]   # ordinal skin tone
RAMP_COND = ["#cfe0f5", "#8fb8e8", "#4f8fd6", "#1f5fa8"]   # ordinal severity

COL_W, FULL_W = 3.4, 7.16

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 7.5,
    "axes.edgecolor": GRID,
    "axes.linewidth": 0.6,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def relative_luminance(hex_color):
    c = hex_color.lstrip("#")
    rgb = [int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def assert_monotonic(name, ramp):
    lums = [relative_luminance(c) for c in ramp]
    ok = all(lums[i] > lums[i + 1] for i in range(len(lums) - 1))
    spread = lums[0] - lums[-1]
    print(f"  ramp {name}: monotonic={ok}  luminance spread={spread:.3f}  "
          f"{'OK' if ok and spread > 0.45 else 'CHECK'}")
    return ok


def tidy(ax, xgrid=True, ygrid=False):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.set_axisbelow(True)
    if xgrid:
        ax.xaxis.grid(True, color=GRID, linewidth=0.5, linestyle="-")
    if ygrid:
        ax.yaxis.grid(True, color=GRID, linewidth=0.5, linestyle="-")
    ax.tick_params(length=2, width=0.5)


def save(fig, name):
    path = os.path.join(HERE, name)
    fig.savefig(path)
    plt.close(fig)
    print("  wrote", name)


# ============================================================ Fig. 1 pipeline
def fig_pipeline():
    stages = [
        ("Image Acquisition", "digital / dermoscopic / smartphone image"),
        ("Preprocessing", "resize, contrast, hair & noise removal, colour constancy"),
        ("Segmentation", "thresholding, k-means, Grabcut, U-Net"),
        ("Feature Extraction", "handcrafted (GLCM, LBP) or learned by CNN"),
        ("Classification", "SVM / KNN / RF  •  CNN or ViT softmax"),
        ("Output", "disease label, risk score, explanation"),
    ]
    fig, ax = plt.subplots(figsize=(COL_W, 3.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, len(stages) * 1.6)
    ax.axis("off")
    for i, (title, sub) in enumerate(stages):
        y = (len(stages) - 1 - i) * 1.6 + 0.25
        box = FancyBboxPatch((0.4, y), 9.2, 1.05,
                             boxstyle="round,pad=0.02,rounding_size=0.12",
                             linewidth=0.7, edgecolor="#93a7bd",
                             facecolor="#eef2f7")
        ax.add_patch(box)
        ax.text(5.0, y + 0.68, title, ha="center", va="center",
                fontsize=7.8, color=INK, fontweight="bold")
        ax.text(5.0, y + 0.30, sub, ha="center", va="center",
                fontsize=5.9, color=INK2, style="italic")
        if i < len(stages) - 1:
            ax.add_patch(FancyArrowPatch((5.0, y), (5.0, y - 0.52),
                                         arrowstyle="-|>", mutation_scale=7,
                                         linewidth=0.7, color="#7d90a6"))
    save(fig, "fig1_pipeline.png")


# ==================================================== Fig. 2 dataset frequency
def fig_dataset_usage():
    data = [
        ("HAM10000 / ISIC 2018 T3", 7),
        ("DermNet", 3),
        ("Self-collected", 3),
        ("Kaggle collections", 2),
        ("Xiangya-Derm", 2),
        ("Other (PH2, MSID, DermQuest)", 3),
        ("ISIC 2019 / 2024", 2),
    ]
    data.sort(key=lambda r: r[1])
    labels = [d[0] for d in data]
    vals = [d[1] for d in data]

    fig, ax = plt.subplots(figsize=(COL_W, 1.85))
    y = np.arange(len(vals))
    ax.barh(y, vals, height=0.62, color=BAR, edgecolor=SURFACE, linewidth=1.0)
    for yi, v in zip(y, vals):
        ax.text(v + 0.12, yi, str(v), va="center", ha="left",
                fontsize=7, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.8)
    ax.set_xlabel("Number of reviewed studies", fontsize=7, color=INK2)
    ax.set_xlim(0, 8)
    ax.set_xticks(range(0, 9, 2))
    tidy(ax)
    save(fig, "fig2_dataset_usage.png")


# ======================================================== Fig. 3 taxonomy tree
def fig_taxonomy():
    fig, ax = plt.subplots(figsize=(COL_W, 2.55))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    def node(x, y, w, h, text, fc, ec, fs=6.4, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.02,rounding_size=0.10",
                                    linewidth=0.7, edgecolor=ec, facecolor=fc))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, color=INK,
                fontweight="bold" if bold else "normal", linespacing=1.15)

    node(2.4, 8.7, 5.2, 0.95, "Skin Disease Detection Methods",
         "#dde5ef", "#8ea3ba", fs=7.0, bold=True)
    node(0.10, 6.9, 4.35, 0.85, "Classical\nMachine Learning",
         "#eef2f7", "#93a7bd", fs=6.4, bold=True)
    node(5.55, 6.9, 4.35, 0.85, "Deep Learning",
         "#eef2f7", "#93a7bd", fs=6.4, bold=True)

    left = ["SVM", "KNN", "Decision tree /\nrandom forest",
            "Bagged / boosted\nensemble"]
    right = ["Custom CNN",
             "Transfer learning\n(AlexNet, VGG, ResNet,\nMobileNet)",
             "Hybrid CNN +\nclassifier",
             "Ensemble + GAN",
             "Vision transformer\n+ explainable AI"]

    for i, t in enumerate(left):
        node(0.10, 5.55 - i * 1.32, 4.35, 1.0, t, "#f7f9fb", "#b9c6d5")
    for i, t in enumerate(right):
        node(5.55, 5.55 - i * 1.32, 4.35, 1.0, t, "#f7f9fb", "#b9c6d5")

    ax.plot([5.0, 5.0], [8.7, 8.35], color="#7d90a6", linewidth=0.7)
    ax.plot([2.3, 7.7], [8.35, 8.35], color="#7d90a6", linewidth=0.7)
    for x in (2.3, 7.7):
        ax.add_patch(FancyArrowPatch((x, 8.35), (x, 7.78), arrowstyle="-|>",
                                     mutation_scale=6, linewidth=0.7,
                                     color="#7d90a6"))
    for x, items in ((2.275, left), (7.725, right)):
        for i in range(len(items)):
            y0 = 6.9 if i == 0 else 5.55 - (i - 1) * 1.32
            y1 = 5.55 - i * 1.32 + 1.0
            ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>",
                                         mutation_scale=6, linewidth=0.7,
                                         color="#7d90a6"))
    save(fig, "fig3_taxonomy.png")


# ================================================ Fig. 4 skin-tone composition
def fig_skin_tone():
    """The paper's central evidence figure."""
    annotated = [
        ("Fitzpatrick17k [23]", [7755, 6089, 2168, 565], 16577),
        ("DDI [24]", [208, 241, 207, 0], 656),
    ]
    unannotated = [
        ("HAM10000 / ISIC 2018 T3", 10015),
        ("ISIC 2019", 25331),
        ("PH2", 200),
        ("DermNet", None),
        ("Xiangya-Derm", None),
    ]
    seg_labels = ["Light (I–II)", "Medium (III–IV)",
                  "Dark (V–VI)", "Unassignable"]

    rows = [r[0] for r in annotated] + [r[0] for r in unannotated]
    n = len(rows)
    fig, ax = plt.subplots(figsize=(FULL_W, 2.35))
    y = np.arange(n)[::-1]

    for idx, (_, counts, total) in enumerate(annotated):
        left = 0.0
        for si, c in enumerate(counts):
            if c == 0:
                continue
            frac = 100.0 * c / total
            ax.barh(y[idx], frac, left=left, height=0.58,
                    color=RAMP_TONE[si], edgecolor=SURFACE, linewidth=1.2,
                    zorder=3)
            if frac > 7:
                ax.text(left + frac / 2, y[idx],
                        f"{frac:.1f}%", ha="center", va="center", fontsize=6.4,
                        color=INK if si < 2 else "#ffffff", zorder=4)
            left += frac
        ax.text(101.5, y[idx], f"n = {total:,}", va="center", ha="left",
                fontsize=6.6, color=INK2)

    for k, (_, total) in enumerate(unannotated):
        idx = len(annotated) + k
        ax.barh(y[idx], 100, height=0.58, color="#f2f1ee", edgecolor="#c8c6c0",
                linewidth=0.7, hatch="////", zorder=3)
        ax.text(50, y[idx], "no skin-tone attribute recorded",
                ha="center", va="center", fontsize=6.6, color="#6d6b66",
                style="italic", zorder=4)
        ax.text(101.5, y[idx],
                f"n = {total:,}" if total else "subset-dependent",
                va="center", ha="left", fontsize=6.6, color=INK2)

    ax.set_yticks(y)
    ax.set_yticklabels(rows, fontsize=7)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0", "25", "50", "75", "100%"])
    ax.set_xlabel("Share of images in the dataset", fontsize=7, color=INK2)
    tidy(ax)
    ax.axhline(y[len(annotated)] + 0.5, color="#b9b7b1", linewidth=0.7,
               linestyle="-")

    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=RAMP_TONE[i],
                             edgecolor=SURFACE, linewidth=0.8)
               for i in range(4)]
    handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="#f2f1ee",
                                 edgecolor="#c8c6c0", hatch="////",
                                 linewidth=0.7))
    ax.legend(handles, seg_labels + ["Not recorded"], fontsize=6.4,
              ncol=5, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.30), handlelength=1.4,
              handleheight=0.9, columnspacing=1.4)
    save(fig, "fig4_skin_tone_composition.png")


# ================================================== Fig. 5 reported accuracies
def fig_accuracy():
    data = [
        ("[1] AlexNet+SVM", 100.0, "caveat_small"),
        ("[2] CNN", 88.0, "ok"),
        ("[4] Derm-NN", 73.0, "ok"),
        ("[5] CNN", 93.35, "ok"),
        ("[6] MobileNet-v2", 97.5, "ok"),
        ("[7] FFNN", 97.91, "ok"),
        ("[8] Bagged tree", 92.99, "ok"),
        ("[9] CNN", 88.83, "ok"),
        ("[10] SVM+Grabcut", 97.0, "ok"),
        ("[11] CNN (per-class avg)", 92.9, "caveat_metric"),
        ("[12] CNN", 87.42, "ok"),
        ("[13] DCNN+seg.", 98.25, "ok"),
        ("[15] CNN+GAN", 97.0, "ok"),
        ("[17] Optimised CNN", 97.78, "ok"),
        ("[18] EffNet+ResNet", 99.14, "ok"),
        ("[19] EViT-Dens169", 97.1, "ok"),
        ("[20] VGG16+XAI", 93.29, "ok"),
        ("[21] ViT ensemble", 95.05, "ok"),
        ("[22] SkinFormer", 96.8, "ok"),
    ]
    labels = [d[0] for d in data][::-1]
    vals = [d[1] for d in data][::-1]
    kinds = [d[2] for d in data][::-1]

    # A DOT PLOT, not bars. The values occupy a narrow high range (73-99%); a
    # zero-baseline bar chart would render them indistinguishable, and a
    # truncated bar baseline would exaggerate the differences. Position-encoded
    # dots carry no length semantics, so no baseline is implied.
    fig, ax = plt.subplots(figsize=(COL_W, 3.5))
    y = np.arange(len(vals))
    for yi, v, k in zip(y, vals, kinds):
        ax.plot([70, v], [yi, yi], color=GRID, linewidth=0.6, zorder=2)
        if k == "caveat_small":
            ax.plot(v, yi, "o", markersize=5.0, color=ACCENT,
                    markeredgecolor=SURFACE, markeredgewidth=0.8, zorder=4)
        elif k == "caveat_metric":
            ax.plot(v, yi, "o", markersize=5.0, markerfacecolor=SURFACE,
                    markeredgecolor=BAR, markeredgewidth=1.2, zorder=4)
        else:
            ax.plot(v, yi, "o", markersize=4.6, color=BAR,
                    markeredgecolor=SURFACE, markeredgewidth=0.8, zorder=4)
        ax.text(v + 1.0, yi, f"{v:.4g}", va="center", ha="left",
                fontsize=6.3, color=INK2, zorder=4)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.5)
    ax.set_ylim(-0.9, len(vals) - 0.1)
    ax.set_xlim(70, 107)
    ax.set_xticks([70, 80, 90, 100])
    ax.set_xlabel("Best reported accuracy (%)", fontsize=7, color=INK2)
    tidy(ax)

    handles = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=5,
                   color=ACCENT, markeredgecolor=SURFACE),
        plt.Line2D([], [], marker="o", linestyle="", markersize=5,
                   markerfacecolor=SURFACE, markeredgecolor=BAR,
                   markeredgewidth=1.2),
    ]
    ax.legend(handles, ["very small test set", "per-class avg., not overall"],
              fontsize=6.2, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.115), ncol=2,
              handlelength=1.0, handleheight=0.9, columnspacing=1.2)
    save(fig, "fig5_reported_accuracy.png")


# ============================================ Fig. 6 external-validation drop
def fig_ddi_drop():
    """Daneshjou et al. 2022, Science Advances 8(31):eabq6147, Fig. 1 + text."""
    models = ["ModelDerm", "DeepDerm", "HAM10000 model"]
    original = [0.935, 0.88, 0.92]     # ModelDerm reported as 0.93-0.94
    ddi_all = [0.65, 0.56, 0.67]
    ddi_light = [0.64, 0.61, 0.72]
    ddi_dark = [0.55, 0.50, 0.57]
    series = [
        ("Original benchmark", original, RAMP_COND[0], None),
        ("DDI, all tones", ddi_all, RAMP_COND[1], None),
        ("DDI, FST I–II", ddi_light, RAMP_COND[2], None),
        ("DDI, FST V–VI", ddi_dark, RAMP_COND[3], "////"),
    ]

    fig, ax = plt.subplots(figsize=(COL_W, 2.15))
    x = np.arange(len(models))
    w = 0.2
    for i, (lab, vals, col, hatch) in enumerate(series):
        off = (i - 1.5) * w
        ax.bar(x + off, vals, width=w * 0.9, color=col, edgecolor=SURFACE,
               linewidth=0.8, label=lab, hatch=hatch, zorder=3)
        for xi, v in zip(x + off, vals):
            ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=5.6, color=INK2, rotation=90, zorder=4)

    ax.axhline(0.5, color=ACCENT, linewidth=0.8, zorder=2)
    ax.text(-0.62, 0.5, "chance", fontsize=5.8, color=ACCENT, ha="left",
            va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=7)
    ax.set_ylabel("ROC-AUC", fontsize=7, color=INK2)
    ax.set_ylim(0, 1.12)          # bars are magnitude marks: baseline at zero
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    tidy(ax, xgrid=False, ygrid=True)
    ax.legend(fontsize=6.2, frameon=False, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, 1.30), handlelength=1.3, handleheight=0.9,
              columnspacing=1.2)
    save(fig, "fig6_external_validation_drop.png")


# ==================================================== Fig. 7 deployment modes
def fig_deployment():
    data = [("None (research prototype only)", 17, BAR_LIGHT),
            ("Web", 2, BAR), ("Mobile", 2, BAR), ("Cloud", 1, BAR)]
    labels = [d[0] for d in data][::-1]
    vals = [d[1] for d in data][::-1]
    cols = [d[2] for d in data][::-1]

    fig, ax = plt.subplots(figsize=(COL_W, 1.25))
    y = np.arange(len(vals))
    ax.barh(y, vals, height=0.6, color=cols, edgecolor=SURFACE, linewidth=1.0,
            zorder=3)
    for yi, v in zip(y, vals):
        ax.text(v + 0.25, yi, f"{v}  ({100*v/22:.0f}%)", va="center", ha="left",
                fontsize=6.6, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.8)
    ax.set_xlim(0, 21)
    ax.set_xticks(range(0, 21, 5))
    ax.set_xlabel("Number of reviewed studies (n = 22)", fontsize=7, color=INK2)
    tidy(ax)
    save(fig, "fig7_deployment.png")


if __name__ == "__main__":
    print("Verifying sequential ramps are monotonic in luminance:")
    assert_monotonic("tone", RAMP_TONE)
    assert_monotonic("condition", RAMP_COND)
    print("Rendering figures:")
    fig_pipeline()
    fig_dataset_usage()
    fig_taxonomy()
    fig_skin_tone()
    fig_accuracy()
    fig_ddi_drop()
    fig_deployment()
    print("Done.")
