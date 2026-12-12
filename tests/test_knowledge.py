import pytest

from muscledecode import labels as L
from muscledecode.eval.metrics import audit_report
from muscledecode.knowledge.classifier import rank
from muscledecode.knowledge.patterns import load_patterns
from muscledecode.pipeline import analyse
from muscledecode.segment.base import GivenLabels
from muscledecode.synthetic.phantom import make_phantom

PATTERNS = load_patterns()


@pytest.mark.parametrize("disease", list(PATTERNS))
def test_profile_is_consistent(disease):
    p = PATTERNS[disease]
    known = set(L.CODES)
    for fld in ("involved", "spared", "early"):
        assert set(p[fld]) <= known, (fld, set(p[fld]) - known)
    assert not set(p["involved"]) & set(p["spared"])
    assert not set(p["early"]) & set(p["spared"])
    for a, b in p["key_contrasts"]:
        assert {a, b} <= known and a != b
    assert set((p.get("distribution") or {}).values()) <= {"rim", "core"}
    assert set((p.get("volume") or {}).values()) <= {"atrophy", "hypertrophy"}
    assert set(p.get("volume") or {}) <= set(L.THIGH_CODES)
    assert p["refs"], "every pattern needs literature references"


@pytest.mark.parametrize("disease", list(PATTERNS))
def test_disease_phantom_ranks_its_pattern_in_top3(disease):
    hits = 0
    for seed in range(5):
        ph = make_phantom(500 + seed, "disease:" + disease)
        res = analyse(ph.image, ph.spacing, GivenLabels(ph.muscle_labels))
        hits += disease in [s.disease for s in res.report.suggestions]
    assert hits >= 4


def test_suggestions_are_traceable_and_flagged_as_suggestions():
    ph = make_phantom(7, "disease:COL6")
    res = analyse(ph.image, ph.spacing, GivenLabels(ph.muscle_labels))
    assert res.report.suggestions
    assert audit_report(res.report, ph.grades)["unsupported"] == 0
    ids = {f.id for f in res.report.findings}
    for sg in res.report.suggestions:
        for s in sg.supporting:
            assert s.refs and set(s.refs) <= ids
    assert any("not a diagnosis" in s.text for s in res.report.sentences)


def test_normal_slice_gives_no_suggestion():
    ph = make_phantom(3, "normal")
    res = analyse(ph.image, ph.spacing, GivenLabels(ph.muscle_labels))
    assert res.report.suggestions == []
    assert "no selective pattern" in res.report.suggestion_note


def test_rim_pattern_detected_in_col6_vastus_lateralis():
    ph = make_phantom(11, "disease:COL6")
    res = analyse(ph.image, ph.spacing, GivenLabels(ph.muscle_labels))
    vl = [me for m, me in res.measures.items() if m.code == "VL"]
    assert all(me.distribution == "rim" for me in vl)
