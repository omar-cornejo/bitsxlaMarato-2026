"""Command line entry point. Every command seals the process first.

    python -m muscledecode.cli inspect --dir CASES_FOLDER [--check-pixels]
    python -m muscledecode.cli template > grades.csv
    python -m muscledecode.cli classify --csv grades.csv
    python -m muscledecode.cli diagnose --dir CASES_ROOT --blind --table          (Table A, DICOM segmented here)
    python -m muscledecode.cli diagnose --nifti NIFTI --dseg DSEG --blind --table (Table A, mm_segment results)
    python -m muscledecode.cli diagnose-dseg --nifti NIFTI --dseg DSEG             (deprecated alias)
    python -m muscledecode.cli evaluate --dir CASES_ROOT --summary-only           (same two sources)
        evaluate/diagnose: --out docs/<file>.txt also saves what is printed (only inside docs/)
    python -m muscledecode.cli weights                                            (which model weights are found)
    python -m muscledecode.cli view --dir FOLDER     (windows only, nothing saved)
    python -m muscledecode.cli run --dicom SLICE.dcm --synthetic-seed 3

Seals the process first (no disk writes, no network), reads the DICOM
read-only, and prints the JSON report to stdout. Nothing is written to disk.

Until the F1 segmentation model exists, labels come from the synthetic
phantom with the given seed (only valid for synthetic DICOMs).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"  # ignored by git: the only place case results may be saved


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="muscledecode")
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="analyse one DICOM slice (sealed)")
    run.add_argument("--dicom", required=True)
    run.add_argument("--synthetic-seed", type=int, required=True)
    run.add_argument("--synthetic-pattern", default="random")
    run.add_argument("--synthetic-truncate", type=int, default=0)
    run.add_argument("--text", action="store_true", help="print text report instead of JSON")
    ins = sub.add_parser("inspect", help="aggregate description of a cases folder (no identifiers)")
    ins.add_argument("--dir", required=True)
    ins.add_argument("--check-pixels", action="store_true", help="also look for burned-in text (slower)")
    ins.add_argument("--list-flagged", action="store_true", help="print paths of flagged files (local use only)")
    sub.add_parser("template", help="print an empty grades CSV header")
    stc = sub.add_parser("structure", help="how cases are organised: counts only")
    stc.add_argument("--dir", required=True)
    cls = sub.add_parser("classify", help="pattern suggestions from expert Mercuri grades (CSV)")
    cls.add_argument("--csv", required=True)
    cls.add_argument("--summary-only", action="store_true", help="only aggregate agreement, no per-case lines")
    cls.add_argument("--explain", choices=["ca", "es", "en"], help="radiology-style narrative per case")
    def add_source(p):  # where the cases come from, and the shared options of evaluate and diagnose
        p.add_argument("--dir", help="cases as DICOM, DIR/<disease>/<case>/...: segmented here with MuscleMap")
        p.add_argument("--nifti", help="cases as the NIfTI images given to mm_segment, NIFTI/<disease>/<case>/...")
        p.add_argument("--dseg", help="mm_segment results for --nifti, same layout (<image name>_dseg.nii.gz)")
        p.add_argument("--models", default=None, help="folder with the MuscleMap weights (default models/musclemap)")
        p.add_argument("--device", default="cpu", help="cpu (default) or cuda (GPU, e.g. MareNostrum 5 ACC)")
        p.add_argument("--only", help="only these disease folders, comma separated, e.g. dmd,lmna")
        p.add_argument("--no-second", action="store_true", help="do not use the team UNet2D as second opinion")
        p.add_argument("--out", help="also save what is printed to this file; only inside docs/ (not in git)")

    ev = sub.add_parser("evaluate", help="segment + grade + classify every case; aggregate results")
    add_source(ev)
    ev.add_argument("--summary-only", action="store_true", help="only the aggregate block (shareable)")
    ev.add_argument("--explain", choices=["ca", "es", "en"], help="print the narrative report of each case (screen only)")
    dg = sub.add_parser("diagnose", help="Table A and technical description of each case")
    add_source(dg)
    dg.add_argument("--show", action="store_true", help="show the segmentation in a window (nothing saved)")
    dg.add_argument("--table", action="store_true", help="print Table A of each case (TABLA_A.md)")
    dg.add_argument("--scale", type=float, default=None,
                    help="force one image enlargement for segmentation (e.g. 1.6) instead of the automatic retry")
    dg.add_argument("--json", action="store_true", help="print each case's features as JSON (team schema, blind)")
    dg.add_argument("--tta", action="store_true", help="test-time augmentation: stability of each feature (3x slower)")
    dg.add_argument("--pca", action="store_true", help="position of each case in the public PCA pattern space")
    dg.add_argument("--blind", action="store_true", help="hide the diagnosis: anonymous ids, random order, key at the end")
    dd = sub.add_parser("diagnose-dseg", help="[deprecated] alias of diagnose --nifti ... --dseg ...")
    dd.add_argument("--nifti", required=True, help="the NIfTI images given to mm_segment")
    dd.add_argument("--dseg", required=True, help="mm_segment output folder (same layout as --nifti)")
    dd.add_argument("--json", action="store_true", help="also print each case's features as JSON (team schema)")
    dd.add_argument("--no-table", action="store_true", help="do not print Table A")
    dd.add_argument("--blind", action="store_true", help="hide the diagnosis: anonymous ids, random order, key at the end")
    dd.add_argument("--only", help="only these disease folders, comma separated, e.g. dmd,lmna")
    dd.add_argument("--tta", action="store_true", help="TTA is not available: the segmentation is read from disk")
    dd.add_argument("--pca", action="store_true", help="position of each case in the public PCA pattern space")
    wt = sub.add_parser("weights", help="which model weights are found (see models/README.md)")
    wt.add_argument("--models", default=None, help="folder with the MuscleMap weights (default models/musclemap)")
    vw = sub.add_parser("view", help="look at each series (coronal reconstruction + axial slices), nothing saved")
    vw.add_argument("--dir", required=True)
    args = ap.parse_args(argv)
    if args.cmd in ("evaluate", "diagnose") and bool(args.dir) == bool(args.nifti and args.dseg):
        ap.error("give the cases either as DICOM (--dir) or as mm_segment results (--nifti and --dseg)")

    if args.cmd == "view":
        import matplotlib

        matplotlib.use("TkAgg")
        import matplotlib.pyplot  # noqa: F401  (load fonts before sealing)
    if args.cmd == "diagnose-dseg":
        # Read-only path: no torch/monai needed, and importing the monai package would
        # make torch write a temporary module even though nothing is segmented here.
        sys.modules["matplotlib"] = None
    elif args.cmd == "diagnose" and args.show:
        import matplotlib

        matplotlib.use("TkAgg")
        import matplotlib.pyplot  # noqa: F401  (load fonts before sealing)
        import torch  # noqa: F401
        from monai.inferers import sliding_window_inference  # noqa: F401
        from monai.networks.layers import Norm  # noqa: F401
        from monai.networks.nets import UNet  # noqa: F401
    elif args.cmd in ("evaluate", "diagnose"):
        # MONAI imports matplotlib, which writes a config dir and a font cache
        # in HOME. Plotting is not needed here, so make matplotlib unavailable.
        # Import only the submodules used by the segmenter: `import monai` pulls in
        # torch.utils.data -> torch.distributed, which writes a temporary file.
        sys.modules["matplotlib"] = None
        import torch  # noqa: F401  (import before sealing: torch probes the system at import time)
        from monai.inferers import sliding_window_inference  # noqa: F401
        from monai.networks.layers import Norm  # noqa: F401
        from monai.networks.nets import UNet  # noqa: F401

    if getattr(args, "nifti", None):
        import nibabel  # noqa: F401  (import before sealing)
        import nibabel.processing  # noqa: F401

    out_file = None
    if getattr(args, "out", None):
        # Table A is patient data: saved only under docs/ (ignored by git). The file is opened
        # here, before sealing; after guard.install() no other file can be opened for writing.
        out = Path(args.out).resolve()
        if DOCS_DIR not in out.parents:
            sys.stderr.write(f"--out must be inside {DOCS_DIR} (not uploaded to git)\n")
            return 2
        out.parent.mkdir(parents=True, exist_ok=True)
        out_file = open(out, "w", encoding="utf-8")

    def log(t: str) -> None:
        sys.stdout.write(t + "\n")
        sys.stdout.flush()
        if out_file:
            out_file.write(t + "\n")
            out_file.flush()

    from muscledecode.security import guard

    guard.install()

    if args.cmd == "diagnose-dseg":
        from muscledecode.dseg import diagnose_dseg

        n = diagnose_dseg(args.nifti, args.dseg, table=not args.no_table, as_json=args.json,
                          blind=args.blind, only=args.only, tta=args.tta, pca=args.pca, log=log)
        return 0 if n else 1
    if args.cmd == "weights":
        if args.models:
            os.environ["MUSCLEDECODE_MODELS"] = args.models
        from muscledecode.segment.musclemap import available_models, model_dir, model_problems
        from muscledecode.segment.scratch_unet import find_weights

        mm, unet = available_models(), find_weights()
        sys.stdout.write(f"MuscleMap in {model_dir()}: {', '.join(mm) if mm else 'NOT FOUND (needed for --dir)'}\n")
        for msg in model_problems():
            sys.stdout.write(f"  WARNING: {msg}\n")
        sys.stdout.write(f"team UNet2D (second opinion): {unet or 'not found (second opinion off)'}\n")
        return 0 if mm else 1
    if args.cmd == "view":
        from muscledecode.app.viewer import show

        show(args.dir)
        return 0
    if args.cmd == "inspect":
        from muscledecode.inspect_cases import inspect

        sys.stdout.write(inspect(args.dir, args.check_pixels, args.list_flagged) + "\n")
        return 0
    if args.cmd == "structure":
        from muscledecode.structure import describe

        sys.stdout.write(describe(args.dir) + "\n")
        return 0
    if args.cmd == "template":
        from muscledecode.knowledge.from_grades import columns

        sys.stdout.write(",".join(["case", "diagnosis"] + columns()) + "\n")
        return 0
    if args.cmd in ("evaluate", "diagnose"):
        import torch

        from muscledecode.case import diagnose_folder, dicom_cases, evaluate_folder
        from muscledecode.segment.scratch_unet import ScratchThighSegmenter, find_weights

        if args.device == "cpu":
            # use every core given to the job (SLURM) or the machine
            torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
        elif not torch.cuda.is_available():
            sys.stderr.write("CUDA requested but not available (CPU-only torch or no GPU).\n")
            return 2
        second = None
        if not args.no_second and find_weights():
            second = ScratchThighSegmenter()
            log("second opinion on the thigh: team UNet2D (public data); muscles where the two "
                "models disagree are not graded")
        if args.dir:  # DICOM: segmented here, in memory
            if args.models:
                os.environ["MUSCLEDECODE_MODELS"] = args.models
            from muscledecode.segment.musclemap import (MuscleMapSegmenter, model_dir, model_problems,
                                                        weights_available)

            for msg in model_problems():
                sys.stderr.write(f"WARNING: {msg}\n")
            if not weights_available():
                sys.stderr.write(f"MuscleMap weights not found in {model_dir()}.\n"
                                 "Download contrast_agnostic_wholebody_model.pth and .json from "
                                 "https://zenodo.org/records/21929873 (whole body, preferred) or "
                                 "contrast_agnostic_thigh_model.* from https://zenodo.org/records/19633000 "
                                 "into that folder.\n")
                return 2
            seg = MuscleMapSegmenter(device=args.device)
            seg.second = second
            if getattr(args, "scale", None):
                from muscledecode import case as _case

                _case.RETRY_SCALES = (args.scale,)  # diagnostic: one fixed enlargement, no retry
            log(f"segmentation model: {seg.name} on {args.device} ({torch.get_num_threads()} CPU threads)")
            source = dicom_cases(args.dir, seg, args.only)
        else:  # mm_segment results: the segmentation is read, not computed
            from muscledecode.dseg import dseg_cases

            seg = None
            log("segmentation: mm_segment results (_dseg.nii.gz) read from --dseg")
            source = dseg_cases(args.nifti, args.dseg, second, args.only)
        if args.cmd == "diagnose":
            pipeline = "musclemap_mm_segment_dseg" if args.nifti else "musclemap_wholebody_in_memory"
            diagnose_folder(None, seg, show=args.show, table=args.table, as_json=args.json, tta=args.tta,
                            pca=args.pca, blind=args.blind, source=source, log=log, pipeline=pipeline)
        else:
            evaluate_folder(None, seg, show_cases=not args.summary_only, explain=args.explain, source=source, log=log)
        if out_file:
            sys.stderr.write(f"saved to {args.out}\n")
        return 0 if source[1] else 1
    if args.cmd == "classify":
        from muscledecode.knowledge.from_grades import classify_csv

        sys.stdout.write(classify_csv(args.csv, show_cases=not args.summary_only, explain=args.explain) + "\n")
        return 0

    from muscledecode.dicomio.reader import read_slice
    from muscledecode.pipeline import analyse
    from muscledecode.segment.base import GivenLabels
    from muscledecode.synthetic.phantom import make_phantom

    sl = read_slice(args.dicom)
    ph = make_phantom(args.synthetic_seed, args.synthetic_pattern, truncate_px=args.synthetic_truncate)
    res = analyse(sl.image, sl.spacing, GivenLabels(ph.muscle_labels), burned_in_tag=sl.burned_in_annotation)
    out = res.report.text() if args.text else json.dumps(res.report.to_dict(), indent=1)
    sys.stdout.write(out + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
