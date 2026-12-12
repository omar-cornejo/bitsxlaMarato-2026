"""Pipeline de features locales, Tabla A, normalidad y visualización.

Uso:
    python run_tableA.py --case tk2 --no-tta --stride 4
    python run_tableA.py --all --overlay
    python run_tableA.py --all --public --plots

No escribe Tabla A, máscaras ni informes de pacientes en disco.
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from config import (
    CASES_ROOT,
    CKPT_PATH,
    CASE_CONFIG,
    CASE_ALIASES,
    IMAGE_SIZE,
    NUM_CLASSES,
)
from model import UNet2D
from dicom_io import (
    list_series,
    select_series,
    load_series,
    body_crop,
    body_leg_stats,
    preprocess_crop_square,
    undo_fit_square,
    undo_fit_square_float,
    mask_to_full,
    map_to_full,
)
from tta import predict_slice_tta, DEFAULT_VARIANTS
from features import (
    compute_slice_records,
    aggregate_records,
    build_table_a,
    add_volume_labels,
    volume_ranges_from_cases,
)
from plots import plot_heatmap, plot_pca, plot_distance_matrix
from public_features import public_features_all, control_features
from normality import compute_normality, evaluate_case_normality, save_normality


def load_model(device):
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model = UNet2D(out_ch=NUM_CLASSES).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"modelo cargado: {CKPT_PATH} | epoch {ckpt.get('epoch')} | val {ckpt.get('best_dice'):.4f}")
    return model


def process_case(case_key, model, device, variants, stride=1, overlay=False, volume_ranges=None,
                 cfg=None, case_dir=None, keep_masks=False):
    """cfg/case_dir: para casos que no están en CASE_CONFIG (p. ej. desde la interfaz).
    keep_masks: guarda en memoria la máscara de cada corte (result['masks']), para visores."""
    cfg = cfg or CASE_CONFIG[case_key]
    case_dir = Path(case_dir) if case_dir else CASES_ROOT / case_key

    if not case_dir.exists():
        print(f"  SKIP {case_key}: no existe {case_dir}")
        return None

    series_list = list_series(case_dir)
    if not series_list:
        print(f"  SKIP {case_key}: no hay DICOM")
        return None

    print(f"\n=== {case_key} | {cfg['case_id']} ===")
    print("series disponibles:")
    for s in series_list:
        print(f"  - {s.description} | n={len(s.files)} | z=[{s.z.min():.0f},{s.z.max():.0f}]")

    info = select_series(series_list, cfg["series"], cfg.get("z_max"))
    print(f"serie seleccionada: {info.description}")

    vol, spacing, info = load_series(info)
    print(f"volumen: {vol.shape} | spacing={spacing}")

    return process_volume(case_key, cfg, vol, spacing, info.description, info.z, model, device, variants,
                          stride=stride, overlay=overlay, volume_ranges=volume_ranges, keep_masks=keep_masks)


def process_volume(case_key, cfg, vol, spacing, series, z_positions, model, device, variants, stride=1,
                   overlay=False, volume_ranges=None, keep_masks=False):
    """Segmenta con v1 un volumen [rows, cols, cortes] en orientación DICOM y construye la Tabla A.
    Sirve para series DICOM (process_case) y para volúmenes de otra fuente (NIfTI de MareNostrum)."""
    records = []
    best_slice = None
    best_mask = None
    best_total = -1.0
    used = 0
    masks = {}

    # Selecciona cortes que parecen muslo: dos componentes grandes (piernas).
    stats = [body_leg_stats(vol[:, :, z]) for z in range(vol.shape[2])]
    candidates = [z for z, s in enumerate(stats) if s["two_legs"]]

    if candidates:
        max_area = max(stats[z]["area"] for z in candidates)
        thigh_slices = [z for z in candidates if stats[z]["area"] >= 0.50 * max_area]
    else:
        print("  AVISO: no detecto dos piernas; proceso todos los cortes")
        thigh_slices = list(range(vol.shape[2]))

    z_indices = thigh_slices[::stride]
    if not z_indices:
        z_indices = [thigh_slices[len(thigh_slices) // 2]]

    print(f"cortes muslo seleccionados: {len(z_indices)}/{vol.shape[2]} | z={z_indices[0]}..{z_indices[-1]}")

    for z in z_indices:
        img_orig = vol[:, :, z]

        # El modelo v1 se entrenó con los muslos apilados en el eje 0
        # (orientación de los NIfTI públicos). Los DICOM locales tienen
        # los muslos lado a lado, así que se transpone para inferencia.
        _, _, midline_orig, _ = body_crop(img_orig)
        img_t = img_orig.T
        crop_t, box_t, _, _ = body_crop(img_t)

        if crop_t.shape[0] < 32 or crop_t.shape[1] < 32:
            continue

        x, fit_info = preprocess_crop_square(crop_t, IMAGE_SIZE, fill=0.96)
        mask_small, conf_small, disagreement = predict_slice_tta(
            model, x, device, variants=variants
        )

        mask_crop_t = undo_fit_square(mask_small, fit_info, crop_t.shape)
        mask_t = mask_to_full(mask_crop_t, box_t, img_t.shape)
        mask = mask_t.T

        conf_crop_t = undo_fit_square_float(conf_small, fit_info, crop_t.shape)
        conf_t = map_to_full(conf_crop_t, box_t, img_t.shape)
        conf = conf_t.T

        records.extend(
            compute_slice_records(
                case_id=cfg["case_id"],
                series=series,
                slice_index=z,
                z=float(z_positions[z]) if z < len(z_positions) else float(z),
                img=img_orig,
                mask=mask,
                conf_map=conf,
                spacing=spacing,
                midline=midline_orig,
                sequence=cfg["sequence"],
                assess_fat=cfg["assess_fat"],
                disagreement=disagreement,
            )
        )
        used += 1
        if keep_masks:
            masks[int(z)] = mask

        total = int((mask > 0).sum())
        if total > best_total:
            best_total = total
            best_slice = z
            best_mask = mask.copy()

    coverage = {
        "series": series,
        "slices_used": used,
        "z_min": float(np.min(z_positions)) if len(z_positions) else None,
        "z_max": float(np.max(z_positions)) if len(z_positions) else None,
        "sequence": cfg["sequence"],
        "spacing_mm": [float(spacing[0]), float(spacing[1])],
    }

    rows = aggregate_records(
        records,
        case_id=cfg["case_id"],
        series=series,
        sequence=cfg["sequence"],
        assess_fat=cfg["assess_fat"],
        coverage=coverage,
        group=cfg.get("group", "disease"),
    )
    table = build_table_a(rows)
    if volume_ranges:
        add_volume_labels(table, volume_ranges)

    detected = int(coverage.get("detected_muscles", 0))
    quality = "ok" if (detected >= 8 and used >= 3 and cfg["assess_fat"]) else "low_coverage"

    result = {
        "case_key": case_key,
        "case_id": cfg["case_id"],
        "group": cfg.get("group", "disease"),
        "series": series,
        "sequence": cfg["sequence"],
        "rows": table,
        "coverage": coverage,
        "quality": quality,
        "vol": vol,
        "best_slice": best_slice,
        "best_mask": best_mask,
        "spacing": spacing,
        "masks": masks,
        "slices_used": [int(z) for z in z_indices],
        "z_positions": [float(v) for v in z_positions],
    }

    print(
        f"grupo: {result['group']} | calidad: {quality} | "
        f"músculos detectados: {detected}/11 | cortes usados: {used}"
    )

    if overlay and best_slice is not None:
        show_overlay(result)

    return result


def show_overlay(result):
    z = result["best_slice"]
    vol = result["vol"]
    mask = result["best_mask"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(vol[:, :, z], cmap="gray")
    axes[0].set_title(f"{result['case_id']} | {result['series']} | z={z}")
    axes[0].axis("off")
    axes[1].imshow(vol[:, :, z], cmap="gray")
    axes[1].imshow(mask, alpha=0.45, cmap="tab20", vmin=0, vmax=11)
    axes[1].set_title("máscara TTA")
    axes[1].axis("off")
    fig.tight_layout()
    plt.show()


def print_table(result):
    if not result:
        return
    df = pd.DataFrame(result["rows"])
    if df.empty:
        print("Tabla A vacía")
        return

    cols = [
        "case_id", "group", "code", "region", "side",
        "ff", "grade", "distribution", "volume", "gradient",
        "csa_mm2", "asymmetry", "status", "confidence",
    ]
    cols = [c for c in cols if c in df.columns]
    print(df[cols].to_string(index=False))


def print_normality(local_results, public_features, save_ranges=True):
    controls = control_features(public_features)
    print(f"\ncontroles Huashan con 11 músculos: {len(controls)}")

    ranges = compute_normality(controls, seed=42)
    print(f"calibración: {len(ranges['calibration_ids'])} | validación: {len(ranges['validation_ids'])}")
    print(f"Mahalanobis p95 calibración: {ranges['mahalanobis_threshold_p95']:.3f}")
    print(f"validación fuera: {ranges['validation_outside']}/{len(ranges['validation_ids'])}")

    if save_ranges:
        path = Path(__file__).resolve().parent / "artifacts" / "normal_ranges.json"
        save_normality(ranges, path)
        print(f"rangos agregados guardados: {path}")

    for case in local_results:
        if not case:
            continue
        ev = evaluate_case_normality(case, ranges)
        print(f"\n{case['case_id']} ({case['series']}): {ev['status']} | flags={ev['n_flags']}")
        for flag in ev["flags"][:6]:
            print(f"  - {flag['muscle']} {flag['feature']}={flag['value']:.3f} (thr={flag['threshold']})")

    return ranges


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", nargs="*", default=None, help="col6, dmd, lama2, ...")
    parser.add_argument("--all", action="store_true", help="procesar todos los casos")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--no-tta", action="store_true")
    parser.add_argument("--overlay", action="store_true")
    parser.add_argument("--public", action="store_true", help="features públicas + normalidad/PCA")
    parser.add_argument("--public-limit", type=int, default=None, help="limitar casos públicos (debug)")
    parser.add_argument("--public-cache", default="artifacts/public_features.pkl")
    parser.add_argument("--refresh-public", action="store_true")
    parser.add_argument("--plots", action="store_true", help="heatmap/PCA/distancias")
    parser.add_argument("--save-normal-ranges", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    if args.case:
        case_keys = [CASE_ALIASES.get(k, k) for k in args.case]
    else:
        case_keys = list(CASE_CONFIG.keys())

    variants = ("identity",) if args.no_tta else DEFAULT_VARIANTS
    model = load_model(device)

    # Rangos de volumen (CSA normalizada) desde controles públicos cacheados.
    volume_ranges = None
    cache_for_volume = Path(args.public_cache) if args.public_cache else None
    if cache_for_volume is not None and cache_for_volume.exists():
        try:
            with open(cache_for_volume, "rb") as f:
                public_for_volume = pickle.load(f)
            controls_for_volume = control_features(public_for_volume)
            volume_ranges = volume_ranges_from_cases(controls_for_volume)
            print(f"rangos de volumen: {len(controls_for_volume)} controles")
        except Exception as exc:
            print(f"AVISO: no se pudieron cargar rangos de volumen: {exc}")

    local_results = []
    for key in case_keys:
        result = process_case(
            key, model, device, variants,
            stride=args.stride, overlay=args.overlay,
            volume_ranges=volume_ranges,
        )
        if result is None:
            continue
        local_results.append(result)
        print_table(result)

    if args.public:
        print("\n=== Features públicas ground-truth ===")
        cache_path = Path(args.public_cache) if args.public_cache else None

        if (
            cache_path is not None
            and cache_path.exists()
            and not args.refresh_public
            and args.public_limit is None
        ):
            print(f"cargando cache público: {cache_path}")
            with open(cache_path, "rb") as f:
                public = pickle.load(f)
        else:
            public = public_features_all(limit=args.public_limit)
            if cache_path is not None and args.public_limit is None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(cache_path, "wb") as f:
                    pickle.dump(public, f)
                print(f"cache público guardado: {cache_path}")

        print_normality(
            local_results, public,
            save_ranges=args.save_normal_ranges,
        )

        if args.plots:
            plot_heatmap(local_results)
            plot_pca(public, local_results)
            plot_distance_matrix(local_results)
    elif args.plots:
        plot_heatmap(local_results)
        plot_distance_matrix(local_results)

    print("\nHecho. Tabla A y plots no se han guardado.")


if __name__ == "__main__":
    main()
