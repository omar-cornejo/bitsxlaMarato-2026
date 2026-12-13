"""Heatmap, PCA y matriz de distancias. Solo visualización en memoria."""

import warnings
import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances

from config import CLASS_NAMES
from normality import feature_matrix, MUSCLES


def _prepare_public_local(public_cases, local_cases):
    Xp = feature_matrix(public_cases)
    Xl = feature_matrix(local_cases)

    with np.errstate(all="ignore"):
        mean = np.nanmean(Xp, axis=0)
    mean = np.nan_to_num(mean, nan=0.0, posinf=0.0, neginf=0.0)

    Xp = np.where(np.isnan(Xp), mean, Xp)
    Xl = np.where(np.isnan(Xl), mean, Xl)
    Xp = np.nan_to_num(Xp, nan=0.0, posinf=0.0, neginf=0.0)
    Xl = np.nan_to_num(Xl, nan=0.0, posinf=0.0, neginf=0.0)

    scaler = StandardScaler()
    Xp_s = scaler.fit_transform(Xp)
    Xl_s = scaler.transform(Xl)

    return Xp_s, Xl_s, scaler


def plot_heatmap(local_cases):
    """Heatmap casos x músculos con grado de grasa."""
    mat = np.full((len(local_cases), len(MUSCLES)), np.nan)
    for i, case in enumerate(local_cases):
        for j, m in enumerate(MUSCLES):
            rows = [r for r in case["rows"] if r["muscle"] == m]
            grades = [r["grade"] for r in rows if r["grade"] is not None]
            ff = [r["ff"] for r in rows if r["ff"] is not None]
            if grades:
                mat[i, j] = float(np.mean(grades))
            elif ff:
                mat[i, j] = float(np.mean(ff))

    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("lightgray")

    fig, ax = plt.subplots(figsize=(12, max(4, 0.5 * len(local_cases) + 2)))
    im = ax.imshow(np.ma.masked_invalid(mat), aspect="auto", cmap=cmap, vmin=0, vmax=4)
    ax.set_xticks(range(len(MUSCLES)))
    ax.set_xticklabels(MUSCLES, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(local_cases)))
    labels = []
    for c in local_cases:
        lab = c["case_id"]
        if c.get("group") == "normal":
            lab += " [N]"
        if c.get("sequence") == "TIRM":
            lab += " [TIRM]"
        labels.append(lab)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_title("Grado de grasa por músculo (gris = no evaluable)")
    fig.colorbar(im, ax=ax, label="grado 0-4")
    fig.tight_layout()
    plt.show()


def plot_pca(public_cases, local_cases, output_note=True):
    """PCA ajustada en públicos; locales proyectados."""
    Xp, Xl, _ = _prepare_public_local(public_cases, local_cases)

    pca = PCA(n_components=2, random_state=0)
    Zp = pca.fit_transform(Xp)
    Zl = pca.transform(Xl)

    phenotypes = sorted({c.get("phenotype", "Unknown") for c in public_cases})
    cmap = plt.get_cmap("tab10")
    colors = {p: cmap(i % 10) for i, p in enumerate(phenotypes)}

    fig, ax = plt.subplots(figsize=(9, 7))
    for pheno in phenotypes:
        idx = [i for i, c in enumerate(public_cases) if c.get("phenotype", "Unknown") == pheno]
        if not idx:
            continue
        ax.scatter(
            Zp[idx, 0], Zp[idx, 1],
            s=35, alpha=0.75, label=pheno, color=colors[pheno],
        )

    ax.scatter(Zl[:, 0], Zl[:, 1], s=90, c="black", marker="X", label="local")
    for i, case in enumerate(local_cases):
        ax.annotate(case["case_id"], (Zl[i, 0], Zl[i, 1]), fontsize=8, xytext=(3, 3), textcoords="offset points")

    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f} %)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f} %)")
    ax.set_title("PCA de features: públicos (ground truth) + locales (modelo)")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    plt.show()

    if output_note:
        print("PCA ajustada en públicos; locales proyectados. n=9: exploratorio, no validación.")


def plot_distance_matrix(local_cases):
    X = feature_matrix(local_cases)
    with np.errstate(all="ignore"):
        mean = np.nanmean(X, axis=0)
    mean = np.nan_to_num(mean, nan=0.0, posinf=0.0, neginf=0.0)
    X = np.where(np.isnan(X), mean, X)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X = StandardScaler().fit_transform(X)

    D = pairwise_distances(X, metric="euclidean")
    labels = [c["case_id"] for c in local_cases]

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(D, cmap="viridis")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_title("Distancia entre casos locales (features estandarizadas)")
    fig.colorbar(im, ax=ax, label="distancia euclídea")
    fig.tight_layout()
    plt.show()


def _local_feature_matrix(local_cases, include_tirm=False):
    """Matriz local con imputación por mediana + fracción de missing."""
    cases = [
        c for c in local_cases
        if include_tirm or c.get("sequence") == "T1"
    ]
    if not cases:
        raise RuntimeError("No hay casos T1 para PCA local.")

    X = feature_matrix(cases)
    missing_frac = np.isnan(X).mean(axis=1, keepdims=True)

    with np.errstate(all="ignore"):
        med = np.nanmedian(X, axis=0)
    med = np.nan_to_num(med, nan=0.0, posinf=0.0, neginf=0.0)

    X_imp = np.where(np.isnan(X), med, X)
    X_imp = np.nan_to_num(X_imp, nan=0.0, posinf=0.0, neginf=0.0)

    feature_names = []
    for m in MUSCLES:
        feature_names.extend([f"{m}_ff", f"{m}_asym", f"{m}_csa"])
    feature_names.append("missing_fraction")

    X_aug = np.hstack([X_imp, missing_frac])
    return cases, X_aug, missing_frac, feature_names


def plot_pca_local(local_cases, color_by_disease=False, disease_map=None):
    """PCA solo con casos locales, sin ground truth público.

    - Solo T1; DMD/TIRM se excluye del PCA de grasa.
    - Imputación por mediana local.
    - Un punto por caso.
    - La enfermedad no se usa para calcular el PCA; solo para colorear después.
    """
    cases, X, missing_frac, feature_names = _local_feature_matrix(local_cases)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    pca = PCA(n_components=2, random_state=0)
    Z = pca.fit_transform(Xs)

    is_normal = np.array([c.get("group") == "normal" for c in cases])

    if color_by_disease:
        if disease_map is None:
            disease_map = {c["case_key"]: c["case_key"] for c in cases}
        labels = [disease_map.get(c["case_key"], c["case_key"]) for c in cases]
        uniq = sorted(set(labels))
        cmap = plt.get_cmap("tab10")
        colors = {u: cmap(i % 10) for i, u in enumerate(uniq)}
    else:
        labels = [c["case_id"] for c in cases]
        uniq = []
        colors = {}

    fig, ax = plt.subplots(figsize=(8, 6))

    if color_by_disease:
        for u in uniq:
            idx = np.array([
                (labels[i] == u) and (not is_normal[i])
                for i in range(len(cases))
            ])
            if idx.any():
                ax.scatter(
                    Z[idx, 0], Z[idx, 1],
                    s=110, c=[colors[u]], marker="o",
                    edgecolor="white", label=u,
                )
    else:
        ax.scatter(
            Z[~is_normal, 0], Z[~is_normal, 1],
            s=110, c="black", marker="o", edgecolor="white", label="casos",
        )

    if is_normal.any():
        ax.scatter(
            Z[is_normal, 0], Z[is_normal, 1],
            s=150, c="green", marker="^",
            edgecolor="black", label="normal",
        )

    for i, case in enumerate(cases):
        txt = case["case_id"]
        if is_normal[i]:
            txt += " [N]"
        if missing_frac[i, 0] > 0.0:
            txt += f" (miss {missing_frac[i, 0]*100:.0f}%)"
        ax.annotate(txt, (Z[i, 0], Z[i, 1]), fontsize=8, xytext=(4, 4), textcoords="offset points")

    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f} %)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f} %)")
    title = "PCA local exploratorio (sin ground truth público)"
    if color_by_disease:
        title += " — color por enfermedad (solo visual)"
    title += " — normales en verde"
    ax.set_title(title)
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    plt.show()

    print("Casos incluidos:", ", ".join(c["case_id"] for c in cases))
    print(f"Varianza explicada: PC1={pca.explained_variance_ratio_[0]*100:.1f}% | PC2={pca.explained_variance_ratio_[1]*100:.1f}%")
    print("n =", len(cases), "| exploratorio, no validación")

    # Top loadings por PC
    for pc in range(2):
        idx = np.argsort(np.abs(pca.components_[pc]))[::-1][:8]
        print(f"\nPC{pc+1} top loadings:")
        for j in idx:
            print(f"  {feature_names[j]:35s} {pca.components_[pc, j]:+.3f}")

    return cases, Z, pca, feature_names


def plot_distance_matrix_local(local_cases):
    """Matriz 8x8 (T1) con imputación local; DMD/TIRM fuera."""
    cases, X, _, _ = _local_feature_matrix(local_cases, include_tirm=False)
    Xs = StandardScaler().fit_transform(X)
    D = pairwise_distances(Xs, metric="euclidean")
    labels = [
        c["case_id"] + (" [N]" if c.get("group") == "normal" else "")
        for c in cases
    ]

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(D, cmap="viridis")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_title("Distancia local T1 (imputación mediana; sin GT público)")
    fig.colorbar(im, ax=ax, label="distancia euclídea")
    fig.tight_layout()
    plt.show()
