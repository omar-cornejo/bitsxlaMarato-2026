"""Overlay rendering, returned as PNG bytes in memory (never written here).

Callers decide where bytes go: the viewer serves them as base64, the public
demo script saves them under synthetic/ (synthetic data only).
"""
from __future__ import annotations

import io
import textwrap

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

from muscledecode import labels as L  # noqa: E402

GRADE_COLORS = ["#2e9e44", "#b5d334", "#f2c12e", "#f07c22", "#d62728"]  # Mercuri 0-4
UNABLE_COLOR = "#8c8c8c"
# short code under the '?' of each unable-to-assess muscle: (reason keyword, code, legend text)
REASON_CODES = [
    ("disagree", "2M", "segmentation models disagree"),
    ("too thin", "PV", "contour too thin (partial volume)"),
    ("fragmented", "FR", "contour fragmented"),
    ("field of view", "FOV", "out of field of view"),
    ("too small", "SM", "too small"),
    ("confidence", "LC", "low confidence"),
    ("contrast", "CT", "fat/muscle contrast too low"),
    ("fat", "FS", "fat-suppressed series"),
]


def reason_code(reason: str | None) -> str:
    r = (reason or "").lower()
    return next((code for key, code, _ in REASON_CODES if key in r), "")


def label_point(mask: np.ndarray) -> tuple[float, float]:
    """(x, y) of the deepest point inside the mask: unlike the centre of mass it is always on the muscle
    (C-shaped VI around the femur, fragmented contours) and keeps neighbouring labels apart."""
    d = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(d)), d.shape)
    return float(x), float(y)


def overlay_png(image: np.ndarray, result, title: str = "", highlight: str | None = None,
                image_label: str = "T1 axial (synthetic)") -> bytes:
    """Slice | contours coloured by grade with muscle codes | report text."""
    rep = result.report
    # off-screen figure: never touches the interactive backend used by viewers
    fig = Figure(figsize=(20, 8.5))
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.95], height_ratios=[1, 0.62])
    ax0, ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[:, 2])
    ax3 = fig.add_subplot(gs[1, :2])
    labels = result.labels
    # zoom on the muscles (small children occupy a small part of the field of view)
    if (labels > 0).any():
        ys, xs = np.where(labels > 0)
        my, mx = max(10, int(0.15 * (ys.ptp() + 1))), max(10, int(0.15 * (xs.ptp() + 1)))
        y0, y1 = max(ys.min() - my, 0), min(ys.max() + my + 1, image.shape[0])
        x0, x1 = max(xs.min() - mx, 0), min(xs.max() + mx + 1, image.shape[1])
        image, labels = image[y0:y1, x0:x1], labels[y0:y1, x0:x1]
    vmax = np.percentile(image, 99.5)
    for ax in (ax0, ax1):
        ax.imshow(image, cmap="gray", vmin=0, vmax=vmax)
        ax.axis("off")
    ax0.set_title(image_label)
    ax1.set_title("Muscles coloured by Mercuri grade")

    for f in rep.findings:
        mask = labels == L.label_of(f.muscle, f.side)
        if not mask.any():
            continue
        color = GRADE_COLORS[f.grade] if f.grade is not None else UNABLE_COLOR
        edge = mask & ~ndi.binary_erosion(mask)
        rgba = np.zeros((*mask.shape, 4))
        rgba[mask] = (*matplotlib.colors.to_rgb(color), 0.28)
        rgba[edge] = (*matplotlib.colors.to_rgb(color), 1.0)
        if highlight == f.id:
            rgba[mask] = (*matplotlib.colors.to_rgb("#00e5ff"), 0.55)
        ax1.imshow(rgba, interpolation="nearest")
        cx, cy = label_point(mask)
        mark = f.grade if f.grade is not None else f"?{reason_code(f.reason)}"
        ax1.text(cx, cy, f"{f.muscle}\n{mark}", color="white",
                 fontsize=6.5, ha="center", va="center", fontweight="bold")
    ax1.text(0.02, 0.02, "R", color="white", transform=ax1.transAxes, fontsize=12)
    ax1.text(0.96, 0.02, "L", color="white", transform=ax1.transAxes, fontsize=12)
    handles = [Rectangle((0, 0), 1, 1, color=c) for c in GRADE_COLORS + [UNABLE_COLOR]]
    ax1.legend(handles, [f"Mercuri {g}" for g in range(5)] + ["unable to assess"],
               loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=6, fontsize=7, frameon=False)
    used = {reason_code(f.reason) for f in rep.findings if f.grade is None and (labels == L.label_of(f.muscle, f.side)).any()}
    key = "   ".join(f"?{c} = {t}" for _, c, t in REASON_CODES if c in used)
    if key:
        ax1.text(0.5, -0.09, key, transform=ax1.transAxes, ha="center", va="top", fontsize=6.5, color="#444444")

    ax2.axis("off")
    lines = []
    for s in rep.sentences:
        lines += textwrap.wrap(f"• {s.text} [{', '.join(s.refs)}]", 78)
    for w in rep.warnings:
        lines.insert(0, f"⚠ {w}")
    ax2.text(0, 1, "\n".join(lines[:70]), va="top", ha="left", fontsize=7.2, family="monospace",
             transform=ax2.transAxes)
    ax2.set_title("Structured report (each sentence → finding ids)")
    _suggestions_panel(ax3, rep)
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    return buf.getvalue()


def _suggestions_panel(ax, rep) -> None:
    ax.axis("off")
    ax.set_title("Pattern matching against the literature — suggestion for the specialist, NOT a diagnosis",
                 fontsize=10, loc="left")
    if not rep.suggestions:
        ax.text(0, 0.8, rep.suggestion_note or "No suggestion.", fontsize=9, transform=ax.transAxes)
        return
    for i, sg in enumerate(rep.suggestions):
        x = i / len(rep.suggestions)
        lines = [f"{i + 1}. {sg.name}", f"match {sg.score:+.2f} · {sg.coverage:.0%} of checks evaluable", "For:"]
        lines += [f"  + {t.text} [{', '.join(t.refs[:4])}{'…' if len(t.refs) > 4 else ''}]" for t in sg.supporting[:6]]
        if sg.against:
            lines.append("Against:")
            lines += [f"  - {t.text}" for t in sg.against[:3]]
        lines.append("Ref: " + (sg.refs[0] if sg.refs else "-"))
        wrapped = []
        for ln in lines:
            wrapped += textwrap.wrap(ln, 62, subsequent_indent="    ")
        ax.text(x, 0.95, "\n".join(wrapped), va="top", ha="left", fontsize=7.3, family="monospace",
                transform=ax.transAxes, fontweight="normal")
