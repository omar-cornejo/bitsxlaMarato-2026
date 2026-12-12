import json

from muscledecode import labels as L
from muscledecode.eval.metrics import audit_report, grade_agreement
from muscledecode.pipeline import analyse
from muscledecode.qc import rules
from muscledecode.segment.base import GivenLabels
from muscledecode.synthetic.phantom import make_phantom


def _run(**kw):
    ph = make_phantom(**kw)
    return ph, analyse(ph.image, ph.spacing, GivenLabels(ph.muscle_labels))


def test_grading_agrees_with_ground_truth():
    ref, pred = [], []
    for seed in range(10):
        ph, res = _run(seed=seed, pattern="random")
        for m, me in res.measures.items():
            ref.append(ph.grades[m]); pred.append(me.grade)
    ag = grade_agreement(ref, pred)
    assert ag["kappa_quadratic"] > 0.95 and ag["within_1"] > 0.98


def test_report_is_fully_traceable():
    ph, res = _run(seed=2, pattern="disease:LMNA")
    a = audit_report(res.report, ph.grades)
    assert a == {"omitted": 0, "unsupported": 0, "sentences": len(res.report.sentences)}
    ids = {f.id for f in res.report.findings}
    for s in res.report.sentences:
        assert s.refs and set(s.refs) <= ids
    # every muscle is reported: graded or unable to assess, with its label
    assert len(res.report.findings) == len(L.ALL_MUSCLES)
    json.dumps(res.report.to_dict())


def test_preserved_muscles_listed():
    _, res = _run(seed=4, pattern="disease:LMNA")
    assert any(s.text.startswith("Relatively preserved") for s in res.report.sentences)


def test_cropped_fov_gives_unable_to_assess():
    ph, res = _run(seed=21, pattern="disease:LMNA", truncate_px=70)
    unable = [f for f in res.report.findings if f.status == "unable to assess" and f.muscle in L.THIGH_CODES]
    assert unable, "cropped muscles must be 'unable to assess'"
    assert all(f.side == "L" for f in unable)  # crop is on the patient's left
    assert any("unable to assess" in s.text for s in res.report.sentences)


def test_uncropped_has_no_unable():
    _, res = _run(seed=21, pattern="disease:LMNA")
    assert all(q.assessable for m, q in res.qc.items() if m.code in L.THIGH_CODES)
    # pelvis and leg are not in a thigh slice: reported once per region
    assert any(s.text.startswith("Leg: unable to assess") for s in res.report.sentences)


def test_burned_in_text_flag():
    ph = make_phantom(1)
    assert not rules.burned_in_text_suspect(ph.image)
    img = ph.image.copy()
    img[5:25:3, 5:60] = img.max()  # fake text lines in the top-left corner
    assert rules.burned_in_text_suspect(img)
    assert rules.burned_in_text_suspect(ph.image, "YES")


def test_fat_suppressed_series_is_flagged_not_graded():
    """STIR/TIRM-like image (fat dark): the region must be flagged, never graded as T1."""
    import numpy as np

    from muscledecode.case import _region_pass, _SegCache
    from muscledecode.dicomio.reader import Slice
    from muscledecode.dicomio.series import Volume

    ph = make_phantom(seed=3, pattern="random")

    class Fixed:
        def predict(self, image, spacing, iop=None):
            return ph.muscle_labels, {}

    def run(img):
        vol = Volume([Slice(img, ph.spacing, float(k), None, "x") for k in range(4)], (1, 0, 0, 0, 1, 0), "x")
        warnings = []
        return _region_pass(vol, _SegCache(Fixed()), L.THIGH_CODES, warnings), warnings

    p_t1, w_t1 = run(ph.image)
    assert not p_t1["fat_suppressed"] and not any("fat-suppressed" in w for w in w_t1)
    stir = np.where(ph.labels > 0, 1500 - ph.image, 0).astype(np.float32)  # fat dark, muscle bright
    stir[ph.labels == 0] = ph.image[ph.labels == 0]
    p_fs, w_fs = run(stir)
    assert p_fs["fat_suppressed"] and any("fat-suppressed" in w for w in w_fs)


def test_low_fat_muscle_contrast_is_detected():
    """Infant-like T1 (fat barely brighter than muscle): the region contrast falls below the grading
    minimum, so the region is reported 'unable to assess' instead of producing inflated fat fractions."""
    import numpy as np

    from muscledecode.case import MIN_GRADING_CONTRAST, _region_pass, _SegCache
    from muscledecode.dicomio.reader import Slice
    from muscledecode.dicomio.series import Volume

    ph = make_phantom(seed=3, pattern="normal")

    class Fixed:
        def predict(self, image, spacing, iop=None):
            return ph.muscle_labels, {}

    def contrast(img):
        vol = Volume([Slice(img, ph.spacing, float(k), None, "x") for k in range(4)], (1, 0, 0, 0, 1, 0), "x")
        p = _region_pass(vol, _SegCache(Fixed()), L.THIGH_CODES, [])
        return float(np.median(p["contrasts"]))

    assert contrast(ph.image) >= MIN_GRADING_CONTRAST
    lean = float(np.median(ph.image[ph.muscle_labels > 0]))
    flat = np.where(ph.labels > 0, lean + (ph.image - lean) * 0.15, ph.image).astype(np.float32)
    assert 1.0 < contrast(flat) < MIN_GRADING_CONTRAST


def test_second_opinion_drops_disagreeing_muscles():
    """Where the second model segments a muscle differently, that muscle is not graded in that slice."""
    import numpy as np

    from muscledecode.case import _region_pass, _SegCache
    from muscledecode.dicomio.reader import Slice
    from muscledecode.dicomio.series import Volume
    from muscledecode.segment import scratch_unet as S

    ph = make_phantom(seed=3, pattern="normal")
    vl = next(m for m in L.ALL_MUSCLES if m.code == "VL" and (ph.muscle_labels == m.label).any())

    class Fixed:
        def predict(self, image, spacing, iop=None):
            return ph.muscle_labels, {}

    class Second:  # agrees everywhere except VL, which it misses
        def predict_codes(self, image):
            out = np.zeros(ph.muscle_labels.shape, np.int16)
            for m in L.ALL_MUSCLES:
                if m.code in S.CLASS_CODES and m.code != "VL":
                    out[ph.muscle_labels == m.label] = S.CLASS_CODES.index(m.code)
            return out

    def run(second):
        seg = Fixed(); seg.second = second
        vol = Volume([Slice(ph.image, ph.spacing, float(k), None, "x") for k in range(4)], (1, 0, 0, 0, 1, 0), "x")
        return _region_pass(vol, _SegCache(seg), L.THIGH_CODES, [])

    alone, both = run(None), run(Second())
    assert vl in alone["ffs"] and vl not in both["ffs"]
    assert set(both["ffs"]) == set(alone["ffs"]) - {m for m in alone["ffs"] if m.code == "VL"}
    assert both["reasons"]["the two segmentation models disagree"] > 0
