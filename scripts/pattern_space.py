"""2D 'pattern space' (PCA) where literature patterns, public patients and new cases can be compared.

Fitted on expert Mercuri grades of 976 public patients (Myo-Guide, Verdu-Diaz et al. Neurology 2020,
Zenodo 4104578, CC0). Each disease of the knowledge base (Table B) is turned into a prototype
(early 4, involved 3, unlisted 1.5, spared 0) and projected in the same space.

    .venv/bin/python scripts/pattern_space.py --myoguide "Dryad data.xlsx" [--lin CMJ-131-1472.txt] \
        --out-model muscledecode/knowledge/pattern_space.json --out-fig docs_public/pattern_space.png

The model JSON holds only aggregates (mean, components, prototype and disease-centroid coordinates):
it lets `diagnose --pca` place a case in the same space without the public data.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from muscledecode import labels as L  # noqa: E402
from muscledecode.knowledge.patterns import load_patterns  # noqa: E402

CODES = L.CODES
COLS = {"Iliacus": "IL", "Glutei Maximum": "GMX", "Glutei Medius": "GMD", "Glutei Minor": "GMN",
        "Tensor fasciae latae": "TFL", "Adductor brevis": "AB", "Adductor longus": "AL", "Adductor major": "AM",
        "Rectus femoris": "RF", "Vastus lateralis": "VL", "Vastus intermedius": "VI", "Vastus medialis": "VM",
        "Sartorius": "SA", "Gracillis": "GR", "Semimembranosus": "SM", "Semitendinosus": "ST",
        "Biceps  long head": "BL", "Biceps short head": "BB", "Tibialis anterior": "TA",
        "Extensor digitorum": "EDL", "Peroneus longus": "PER", "Gastrocnemius medialis": "MG",
        "Gastrocnemius lateralis": "LG", "Gastrocnemius laterallis": "LG", "Soleus": "SOL",
        "Flexor digitorum": "FDL", "Tibialis Posterior": "TP", "FHL": "FHL"}
NAMES = {"Lamina": "LMNA", "Dyst": "DMD (dystrophinopathy)", "FSH": "FSHD", "Dysf": "dysferlin", "OPMD": "OPMD",
         "CAPN": "calpain", "Pompe": "Pompe", "Sarco": "sarcoglycan", "FKRP": "FKRP", "Ano": "anoctamin"}


def vector(grades: dict[str, float]) -> np.ndarray:
    """Bilateral grades per code -> RELATIVE pattern: centred and scaled within the patient, so the
    space shows which muscles are more/less affected than the rest (pattern), not overall severity.
    Missing muscles get the patient's median (0 after centring)."""
    vals = [grades[c] for c in CODES if c in grades]
    fill = float(np.median(vals)) if vals else 0.0
    v = np.array([grades.get(c, fill) for c in CODES], float)
    return (v - v.mean()) / (v.std() + 0.5)  # +0.5: near-uniform (healthy/mild) patients stay near 0


def load_myoguide(path):
    import openpyxl

    rows = list(openpyxl.load_workbook(path, read_only=True, data_only=True).worksheets[0].iter_rows(values_only=True))
    hdr = rows[0]
    idx = [(j, COLS[str(h).strip()[:-1].strip()]) for j, h in enumerate(hdr[1:], 1)
           if str(h).strip()[:-1].strip() in COLS]
    out = []
    for r in rows[1:]:
        acc: dict[str, list] = {}
        for j, c in idx:
            if r[j] is not None:
                acc.setdefault(c, []).append(float(r[j]))
        if len(acc) >= 10:
            out.append((re.sub(r"\d+$", "", str(r[0])).strip(), vector({c: np.mean(v) for c, v in acc.items()})))
    return out


def load_lin(path):
    cols = ["GMX", "RF", "VL", "VI", "VM", "SA", "AL", "AM", "GR", "SM", "ST", "BL", "BB"]
    out = []
    for line in open(path, errors="ignore"):
        m = re.match(r"\s*\d+/[\d.]+ years\s+(EDMD|LGMD|CMD)\s+((?:\d\s+){13})", line)
        if m:
            v = [float(x) for x in m.group(2).split()]
            out.append(("LMNA (Lin 2018)", vector(dict(zip(cols, v)))))
    return out


def prototypes():
    out = {}
    for k, p in load_patterns().items():
        g = {c: 1.5 for c in CODES}
        g.update({c: 3.0 for c in p["involved"]})
        g.update({c: 4.0 for c in p["early"]})
        g.update({c: 0.0 for c in p["spared"]})
        out[k] = vector(g)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--myoguide", required=True)
    ap.add_argument("--lin")
    ap.add_argument("--out-model", required=True)
    ap.add_argument("--out-fig", required=True)
    a = ap.parse_args()
    mg = load_myoguide(a.myoguide)
    X = np.stack([v for _, v in mg])
    mean = X.mean(0)
    _, sv, vt = np.linalg.svd(X - mean, full_matrices=False)
    comps = vt[:2]
    expl = (sv[:2] ** 2) / (sv ** 2).sum()
    proj = lambda v: (np.asarray(v) - mean) @ comps.T  # noqa: E731
    protos = {k: proj(v).tolist() for k, v in prototypes().items()}
    cents = {}
    for d in sorted({d for d, _ in mg}):
        cents[NAMES.get(d, d)] = proj(np.stack([v for dd, v in mg if dd == d]).mean(0)).tolist()
    model = {"codes": CODES, "mean": mean.tolist(), "components": comps.tolist(),
             "explained_variance": expl.tolist(), "prototypes": protos, "public_centroids": cents,
             "source": "Myo-Guide expert grades (976 patients, Zenodo 4104578, CC0); prototypes from patterns.yaml"}
    Path(a.out_model).write_text(json.dumps(model, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 8))
    cmap = plt.get_cmap("tab10")
    for i, d in enumerate(sorted({d for d, _ in mg})):
        P = np.stack([proj(v) for dd, v in mg if dd == d])
        ax.scatter(P[:, 0], P[:, 1], s=8, alpha=0.35, color=cmap(i % 10), label=f"{NAMES.get(d, d)} (public, n={len(P)})")
    if a.lin:
        P = np.stack([proj(v) for _, v in load_lin(a.lin)])
        ax.scatter(P[:, 0], P[:, 1], s=40, marker="^", edgecolor="k", color="gold", label=f"LMNA, Lin 2018 (n={len(P)})")
    for k, (x, y) in protos.items():
        ax.scatter([x], [y], s=180, marker="*", color="black")
        ax.annotate(k, (x, y), xytext=(5, 5), textcoords="offset points", fontsize=11, fontweight="bold")
    ax.set_xlabel(f"PC1 ({expl[0]:.0%} of variance)")
    ax.set_ylabel(f"PC2 ({expl[1]:.0%} of variance)")
    ax.set_title("Muscle-involvement PATTERN space (PCA of expert Mercuri grades, normalised within patient)\n"
                 "stars = literature prototypes of the 10 hackathon diseases (Table B)")
    ax.legend(fontsize=7, loc="best", markerscale=2)
    fig.tight_layout()
    Path(a.out_fig).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out_fig, dpi=110)
    print(f"explained variance PC1 {expl[0]:.0%}, PC2 {expl[1]:.0%}; model -> {a.out_model}; figure -> {a.out_fig}")


if __name__ == "__main__":
    main()
