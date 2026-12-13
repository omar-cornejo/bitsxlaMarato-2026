"""Mine and inspect muscle-involvement signs on PUBLIC data (Myo-Guide expert grades).

Two complementary views to fix the "too generic" profiles (LAMA2, LMNA, TK2):

  pairs   rank same-region muscle contrasts (A more affected than B) by how well they
          separate one diagnosis from all the others, on each half of the data
          (mining on half 1, validation on half 2 - the split is deterministic)

  why     for the patients where one of our 10 patterns ranks in the top-3 WITHOUT
          them having that disease, show which checks of the pattern were satisfied,
          per patient's true diagnosis: this pinpoints the generic checks to sharpen

  weights write sign_prevalence.json: empirical rarity (public patients) of every
          sign the engine can score - the classifier weights signs by it

    .venv/bin/python scripts/mine_signs.py pairs   --xlsx PATH --target LMNA [--min-gap 0.25]
    .venv/bin/python scripts/mine_signs.py why     --xlsx PATH --disease LAMA2
    .venv/bin/python scripts/mine_signs.py weights --xlsx PATH --out muscledecode/knowledge/sign_prevalence.json
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from muscledecode import labels as L  # noqa: E402
from muscledecode.knowledge.classifier import rank  # noqa: E402
from muscledecode.knowledge.patterns import load_patterns  # noqa: E402
from predictor_eval import load_myoguide  # noqa: E402

MIN_DIFF = 1.0  # engine's discrete "more affected" threshold on Mercuri grades


def bilateral(grades: dict[str, dict[str, float]]) -> dict[str, float]:
    return {c: float(np.mean(list(v.values()))) for c, v in grades.items()}


def patient_grades(xlsx: str) -> list[tuple[str, str, dict[str, float]]]:
    """(id, diagnosis-stem, {code: bilateral mean grade}) for every Myo-Guide patient."""
    import openpyxl

    rows = list(openpyxl.load_workbook(xlsx, read_only=True, data_only=True).worksheets[0].iter_rows(values_only=True))
    hdr = [str(h).strip() for h in rows[0]]
    from predictor_eval import MG_COLS

    idx = [(j, MG_COLS[h[:-1].strip()], h[-1].strip()) for j, h in enumerate(hdr[1:], 1)
           if h[:-1].strip() in MG_COLS and h[-1].strip() in ("R", "L")]
    out = []
    for r in rows[1:]:
        g: dict[str, dict[str, float]] = {}
        for j, c, s in idx:
            if r[j] is not None:
                g.setdefault(c, {})[s] = float(r[j])
        if len(g) < 10:
            continue
        out.append((str(r[0]).strip(), re.sub(r"\d+$", "", str(r[0])).strip(), bilateral(g)))
    return out


def same_region_pairs() -> list[tuple[str, str]]:
    codes = [c for c in L.CODES if L.REGION.get(c)]
    return [(a, b) for a in codes for b in codes if a != b and L.REGION[a] == L.REGION[b]]


def pairs(xlsx: str, target: str, min_gap: float) -> None:
    pts = [t for t in patient_grades(xlsx) if len(t[2]) >= 6]
    pts.sort(key=lambda t: t[0])
    half = [i % 2 for i in range(len(pts))]
    n_t = {0: 0, 1: 0}
    n_o = {0: 0, 1: 0}
    hits = {0: Counter(), 1: Counter()}
    for (pid, dx, g), h in zip(pts, half):
        tag = "T" if dx == target else "O"
        (n_t if tag == "T" else n_o)[h] += 1
        for a, b in same_region_pairs():
            if a in g and b in g and g[a] - g[b] >= MIN_DIFF:
                hits[h][(tag, a, b)] += 1
    rows = []
    for p in same_region_pairs():
        cells = []
        for h in (0, 1):
            t = hits[h].get(("T",) + p, 0) / max(n_t[h], 1)
            o = hits[h].get(("O",) + p, 0) / max(n_o[h], 1)
            cells += [t, o]
        gap = (cells[0] - cells[1], cells[2] - cells[3])
        if min(gap) >= min_gap:  # robust: must hold in BOTH halves
            rows.append((gap[0], gap[1], p, *cells))
    rows.sort(key=lambda r: -r[0])
    print(f"contrast (A >= B + {MIN_DIFF:.0f}) separating {target} from all others, must hold in both halves")
    print(f"n {target} {n_t[0]}/{n_t[1]} per half, n others {n_o[0]}/{n_o[1]}")
    print(f"{'gap1':>6} {'gap2':>6} | {'P1(T)':>7} {'P1(O)':>7} | {'P2(T)':>7} {'P2(O)':>7} | sign")
    for r in rows[:40]:
        print(f"{r[0]:6.2f} {r[1]:6.2f} | {r[3]:7.1%} {r[4]:7.1%} | {r[5]:7.1%} {r[6]:7.1%} | {r[2][0]} > {r[2][1]}")


def weights(xlsx: str, out: str) -> None:
    """Empirical rarity of every sign the engine can score.

    For each muscle contrast (A more affected than B) used by any profile
    (affected x spared, key signs, paediatric key signs): fraction of the
    public patients in which it holds. Written as a JSON aggregate - no
    per-patient data - that knowledge/classifier.py uses to weight signs
    (rare sign -> high weight) instead of the profile-count heuristic.
    """
    import json

    pts = patient_grades(xlsx)
    pats = load_patterns()
    pairs: set[tuple[str, str]] = set()
    for prof in pats.values():
        affected = list(dict.fromkeys(prof["early"] + prof["involved"]))
        pairs |= {(a, b) for a in affected for b in prof["spared"]}
        pairs |= {tuple(x) for x in prof.get("key_contrasts", [])}
        pairs |= {tuple(x) for x in prof.get("pediatric_key_contrasts", [])}
    pairs = {p for p in pairs if L.REGION.get(p[0]) and L.REGION.get(p[0]) == L.REGION.get(p[1])}
    hits: Counter = Counter()
    seen: Counter = Counter()
    for (_pid, _dx, g) in pts:
        for (a, b) in pairs:
            if a in g and b in g:
                seen[(a, b)] += 1
                if g[a] - g[b] >= MIN_DIFF:
                    hits[(a, b)] += 1
    prev = {f"{a}>{b}": round(hits[(a, b)] / seen[(a, b)], 4)
            for a, b in sorted(pairs) if seen[(a, b)]}
    doc = {"source": "Myo-Guide expert Mercuri grades (Verdu-Diaz et al. Neurology 2020; Zenodo 4104578, CC0)",
           "n_patients": len(pts),
           "min_diff": MIN_DIFF,
           "definition": "fraction of patients with bilateral-mean grade(A) - grade(B) >= min_diff",
           "prevalence": prev}
    Path(out).write_text(json.dumps(doc, indent=1))
    print(f"wrote {out}: {len(prev)} signs over {len(pts)} patients")
    print("least common (highest weight):")
    for k, v in sorted(prev.items(), key=lambda kv: kv[1])[:10]:
        print(f"  {v:6.1%}  {k}")
    print("most common (lowest weight):")
    for k, v in sorted(prev.items(), key=lambda kv: -kv[1])[:10]:
        print(f"  {v:6.1%}  {k}")


def why(xlsx: str, disease: str, top: int = 3) -> None:
    """Which checks of `disease` fire for patients WITHOUT it, by their true diagnosis."""
    recs = load_myoguide(xlsx)
    prof = load_patterns()[disease]
    fired: dict[str, Counter] = defaultdict(Counter)  # true dx -> check text -> n
    where: Counter = Counter()  # true dx -> n patients in top-N
    for r in recs:
        if r["true"] == disease:
            continue
        cands, note = rank(r["measures"], r["qc"])
        topn = [c.disease for c in cands[:top]]
        if disease not in topn:
            continue
        pos = topn.index(disease)
        dx = r["id"].rstrip("0123456789").strip()  # original Myo-Guide diagnosis stem
        where[dx] += 1
        for chk in cands[pos].checks:
            if chk.result >= 0.5:
                fired[dx][chk.text] += 1
    print(f"'{disease}' in top-3 for patients WITHOUT it, by their true diagnosis:")
    for dx, n in where.most_common():
        print(f"\n  {dx}: {n} patients")
        for text, c in fired[dx].most_common(12):
            print(f"    {c:3d}  + {text}")
    print(f"\nprofile as encoded: involved {prof['involved']}  spared {prof['spared']}  early {prof['early']}")
    print(f"key_contrasts: {prof.get('key_contrasts', [])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pairs")
    p.add_argument("--xlsx", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--min-gap", type=float, default=0.25)
    w = sub.add_parser("why")
    w.add_argument("--xlsx", required=True)
    w.add_argument("--disease", required=True)
    s = sub.add_parser("weights")
    s.add_argument("--xlsx", required=True)
    s.add_argument("--out", default="muscledecode/knowledge/sign_prevalence.json")
    a = ap.parse_args()
    {"pairs": lambda: pairs(a.xlsx, a.target, a.min_gap),
     "why": lambda: why(a.xlsx, a.disease),
     "weights": lambda: weights(a.xlsx, a.out)}[a.cmd]()
