"""On-screen viewer for case data: nothing is written to disk.

For each series of each study below a folder, opens a window with a coronal
reconstruction (axial slices stacked along z) and 8 axial slices, to see
what anatomy the series covers (hip, thigh, knee, leg). Close the window to
go to the next series.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _coronal(vol) -> tuple[np.ndarray, float]:
    """Stack a thin band of central rows (antero-posterior middle) of each slice."""
    imgs = [s.image for s in vol.slices]
    h = min(i.shape[0] for i in imgs)
    w = min(i.shape[1] for i in imgs)
    rows = [i[:h, :w][int(h * 0.48):int(h * 0.52) + 1].mean(0) for i in imgs]  # thin central coronal slab
    cor = np.stack(rows[::-1])  # head at the top if z increases towards the head
    zs = [s.position_z for s in vol.slices if s.position_z is not None]
    dz = (max(zs) - min(zs)) / max(len(zs) - 1, 1) if len(zs) > 1 else 1.0
    return cor, dz / vol.slices[0].spacing[1]


def figures(root: str | Path):
    """Yield (title, matplotlib figure) for every series below root."""
    import matplotlib.pyplot as plt

    from muscledecode.dicomio.series import load_series, scan

    for k, (_, series) in enumerate(sorted(scan(root).items()), 1):
        for j, info in enumerate(sorted(series.values(), key=lambda s: -s.score()), 1):
            try:
                vol = load_series(info)
            except Exception as e:
                print(f"case {k} series {j}: cannot load ({type(e).__name__})")
                continue
            if len(vol.slices) < 2:
                continue
            cor, aspect = _coronal(vol)
            n = len(vol.slices)
            idx = np.unique(np.linspace(0, n - 1, 8).round().astype(int))
            fig = plt.figure(figsize=(16, 8))
            gs = fig.add_gridspec(2, 5)
            ax = fig.add_subplot(gs[:, 0])
            ax.imshow(cor, cmap="gray", aspect=aspect, vmax=np.percentile(cor, 99.5))
            ax.set_title("coronal reconstruction\n(top = higher z)")
            ax.set_xticks([])
            ax.set_yticks(np.arange(0, n, max(n // 8, 1)))
            ax.set_yticklabels([f"{100 - int(100 * t / max(n - 1, 1))}%" for t in np.arange(0, n, max(n // 8, 1))])
            for a, i in zip([fig.add_subplot(gs[r, c]) for r in range(2) for c in range(1, 5)], idx):
                im = vol.slices[i].image
                a.imshow(im, cmap="gray", vmax=np.percentile(im, 99.5))
                a.set_title(f"slice {i + 1}/{n} ({int(100 * i / max(n - 1, 1))}%)", fontsize=9)
                a.axis("off")
            title = f"case {k} · series {j}: '{info.description[:30]}' · {n} slices · not to be saved or shared"
            fig.suptitle(title)
            fig.tight_layout()
            yield title, fig


def show(root: str | Path) -> None:
    import matplotlib.pyplot as plt

    for _, fig in figures(root):
        plt.show()  # blocks until the window is closed
        plt.close(fig)
