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
    # STIR-like: fat and marrow suppressed (dark), muscle intermediate (fatty muscle darker), cortex dark
    stir = ph.image.copy().astype(np.float32)
    mus = ph.muscle_labels > 0
    stir[mus] = 1500 - ph.image[mus]
    lean = float(np.median(stir[mus]))
    for t in (L.SUBCUT_FAT, L.INTERMUSC_FAT, L.BONE_MARROW):
        stir[ph.labels == t] = 0.3 * lean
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
        def predict_codes(self, image, scale=1.0):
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


def test_enlargement_retried_when_only_the_thigh_fails(monkeypatch):
    """Pelvis and leg add up to enough muscles but the thigh failed: the enlargement must still be tried."""
    from types import SimpleNamespace

    from muscledecode import case

    class Seg:
        scale = 1.0

    def fake_once(series, seg, attempt=None, age=None):
        thigh = 1 if seg.scale == 1.0 else 11  # small child: thigh only found once enlarged
        n = thigh + 17
        res = SimpleNamespace(qc={k: SimpleNamespace(assessable=k < n) for k in range(54)}, report=SimpleNamespace(method={}))
        return res, {"thigh": {"assessed": thigh}, "pelvis": {"assessed": 8}, "leg": {"assessed": 9}}

    monkeypatch.setattr(case, "_analyse_case_once", fake_once)
    res, info = case.analyse_case({}, Seg())
    assert res.scale == 1.6 and info["thigh"]["assessed"] == 11

    def fake_missing(series, seg, attempt=None, age=None):  # thigh not found at all at x1.0
        thigh = 0 if seg.scale == 1.0 else 11
        res = SimpleNamespace(qc={k: SimpleNamespace(assessable=k < thigh + 21) for k in range(54)},
                              report=SimpleNamespace(method={}))
        return res, {"thigh": {"assessed": thigh} if thigh else None, "pelvis": {"assessed": 7}, "leg": {"assessed": 14}}

    monkeypatch.setattr(case, "_analyse_case_once", fake_missing)
    res, info = case.analyse_case({}, Seg())
    assert res.scale == 1.6 and info["thigh"]["assessed"] == 11


def test_abstention_keeps_a_tentative_ranking(monkeypatch):
    """An abstaining case still goes through the predictor: its ranking is kept apart, as tentative."""
    from muscledecode import case
    from muscledecode.knowledge import from_grades
    from muscledecode.knowledge.classifier import rank, score_all

    row = {c: "0" for c in from_grades.columns()} | {"VL_R": "1", "VL_L": "1"}
    measures, qc = from_grades._parse(row)
    cands, note = rank(measures, qc)
    assert cands == [] and note  # low involvement: no suggestion
    assert len(score_all(measures, qc)) == len(case.load_patterns())

    few = {m: (q if m.code in {"VL", "RF", "AM"} else type(q)(False, "not covered")) for m, q in qc.items()}
    for me in measures.values():  # as measured by the pipeline (expert grades carry no fat fraction)
        me.fat_fraction = 0.05 * me.grade + 0.03
    monkeypatch.setattr(case, "build_report", lambda *a, **k: None)  # the report is tested elsewhere
    res = case._finalize(1, [], {}, [0], measures, few, [], {}, [], None)
    assert res.candidates == [] and res.note.startswith("Only ")
    assert res.tentative and res.tentative[0].disease in case.load_patterns()


def test_age_from_headers_and_paediatric_default():
    from types import SimpleNamespace as NS

    from muscledecode.case import study_age_years
    from muscledecode.knowledge.classifier import effective_profile

    assert study_age_years({"a": NS(patient_age="012Y")}) == 12
    assert abs(study_age_years({"a": NS(patient_age="420D")}) - 420 / 365.25) < 1e-9
    assert study_age_years({"a": NS(patient_age=""), "b": NS(patient_age="18M")}) == 1.5
    assert study_age_years({"a": NS(patient_age="")}) is None
    prof = {"key_contrasts": [["VL", "AL"]], "pediatric_key_contrasts": [["SM", "RF"]]}
    assert effective_profile(prof, 8)["key_contrasts"] == [["SM", "RF"]]
    assert effective_profile(prof, 40)["key_contrasts"] == [["VL", "AL"]]
    assert effective_profile(prof, None)["key_contrasts"] == [["VL", "AL"]]  # public adult tools
    assert effective_profile(prof, None, pediatric_if_unknown=True)["key_contrasts"] == [["SM", "RF"]]
    assert effective_profile({"key_contrasts": [["A", "B"]]}, 8)["key_contrasts"] == [["A", "B"]]


def test_one_limb_level_per_slice(monkeypatch):
    """A leg slice (tibia + fibula) loses its thigh labels, a thigh slice (femur) its leg labels; no bone: unchanged."""
    from types import SimpleNamespace as NS

    import numpy as np

    from muscledecode import case

    monkeypatch.setattr(case, "ONE_LIMB_LEVEL", True)  # off by default until validated

    thigh = next(m for m in L.ALL_MUSCLES if m.code == "VL")
    leg = next(m for m in L.ALL_MUSCLES if m.code == "SOL")
    lab = np.zeros((20, 20), np.int16)
    lab[:5] = thigh.label
    lab[10:15] = leg.label

    class Seg:
        def __init__(self, fem, legb):
            self.last_femur_px, self.last_leg_bone_px = fem, legb

        def predict(self, image, spacing, iop=None):
            return lab.copy(), {thigh: 0.9, leg: 0.9}

    vol = NS(slices=[NS(image=np.zeros((20, 20)), spacing=(1, 1))], iop=(1, 0, 0, 0, 1, 0))
    for fem, legb, keep, gone in ((0, 300, leg, thigh), (300, 0, thigh, leg)):
        cache = case._SegCache(Seg(fem, legb))
        out, conf, _ = cache.get(vol, 0)
        assert (out == keep.label).any() and not (out == gone.label).any() and set(conf) == {keep}
        assert sum(cache.level_fixes.values()) == 1
    out, conf, _ = case._SegCache(Seg(0, 0)).get(vol, 0)
    assert (out == thigh.label).any() and (out == leg.label).any()

def test_second_opinion_window_follows_the_enlargement():
    """A small child (anatomy at half size, same field of view) enlarged x2 fills the window like the adult."""
    import numpy as np

    from muscledecode.segment.scratch_unet import _window

    img = np.zeros((200, 300), np.float32)
    img[80:120, 110:190] = 1.0  # body, off-centre rows
    (y0, y1), (x0, x1) = _window(img, 2.0)
    assert (y1 - y0, x1 - x0) == (100, 150)  # same proportions as the field of view
    assert y0 <= 80 and y1 >= 120 and x0 <= 110 and x1 >= 190  # body inside
    (y0, y1), (x0, x1) = _window(img, 1.0)
    assert (y0, y1, x0, x1) == (0, 200, 0, 300)


def test_enlargement_retried_when_the_thigh_is_missing_between_pelvis_and_leg(monkeypatch):
    """One series shows pelvis and leg but no thigh in between: the thigh was missed, not absent."""
    from types import SimpleNamespace

    from muscledecode import case

    class Seg:
        scale = 1.0

    def fake_once(series, seg, attempt=None, age=None):
        thigh = None if seg.scale == 1.0 else {"assessed": 12}
        n = (thigh or {"assessed": 0})["assessed"] + 19
        res = SimpleNamespace(qc={k: SimpleNamespace(assessable=k < n) for k in range(54)}, report=SimpleNamespace(method={}))
        return res, {"thigh": thigh, "pelvis": {"assessed": 7}, "leg": {"assessed": 12}}

    monkeypatch.setattr(case, "_analyse_case_once", fake_once)
    res, info = case.analyse_case({}, Seg())
    assert res.scale == 1.6 and info["thigh"]["assessed"] == 12


def _square(shape, y0, x0, h, w):
    import numpy as np

    m = np.zeros(shape, bool)
    m[y0:y0 + h, x0:x0 + w] = True
    return m


def test_thin_contour_is_unable_to_assess():
    """A sliver (e.g. a muscle the model only half found) is mostly border pixels mixed with fat."""
    import numpy as np

    ph = make_phantom(seed=1, pattern="normal")
    m = next(m for m in L.ALL_MUSCLES if m.code == "SA" and m.side == "R")
    lab = np.zeros_like(ph.muscle_labels)
    lab[_square(lab.shape, 100, 100, 3, 60)] = m.label  # 3 px thick: 1/3 interior, area well above the minimum
    q = rules.check_muscle(m, ph.image, lab, (1.0, 1.0))
    assert not q.assessable and "too thin" in q.reason
    lab[:] = 0
    lab[_square(lab.shape, 100, 100, 12, 15)] = m.label
    assert rules.check_muscle(m, ph.image, lab, (1.0, 1.0)).assessable


def test_fragmented_contour_is_unable_to_assess():
    import numpy as np

    ph = make_phantom(seed=1, pattern="normal")
    m = next(m for m in L.ALL_MUSCLES if m.code == "GMX" and m.side == "R")
    lab = np.zeros_like(ph.muscle_labels)
    for x in (60, 100, 140):  # three similar pieces
        lab[_square(lab.shape, 100, x, 12, 12)] = m.label
    q = rules.check_muscle(m, ph.image, lab, (1.0, 1.0))
    assert not q.assessable and "fragmented" in q.reason
    lab[_square(lab.shape, 100, 60, 20, 40)] = m.label  # one dominant piece + small islands: fine
    assert rules.check_muscle(m, ph.image, lab, (1.0, 1.0)).assessable


def test_unable_reason_kept_and_shown():
    """The specific reason reaches the report and the overlay code; Table A keeps its status codes."""
    from muscledecode.app.render import reason_code
    from muscledecode.case import _status_code

    for reason, code, status in [
        ("the two segmentation models disagree", "2M", "low_conf"),
        ("contour too thin to grade, mostly partial volume with fat", "PV", "low_conf"),
        ("contour fragmented, possible segmentation error", "FR", "low_conf"),
        ("muscle extends beyond the field of view", "FOV", "out_of_fov"),
        ("visible area too small", "SM", "too_small"),
    ]:
        assert reason_code(reason) == code and _status_code(reason) == status
