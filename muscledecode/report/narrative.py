"""Explainability layer: a radiology-style narrative built only from the findings.

Same structure as an expert report: findings by region (affected muscles by
severity, relatively preserved muscles, not assessable), the overall pattern,
and a conclusion that names the most consistent pattern(s) WITH the signs
that support them, and the less likely ones WITH the sign that argues
against each. Every sentence keeps the finding ids it is built from.

Deterministic templates (no language model): the same measurements always
give the same text. Languages: "ca", "es", "en".
"""
from __future__ import annotations

from dataclasses import dataclass

from muscledecode import labels as L

NAMES = {
    "ca": {"RF": "recte femoral", "VL": "vast lateral", "VI": "vast intermedi", "VM": "vast medial",
           "SA": "sartori", "GR": "gràcil", "AL": "adductor llarg", "AB": "adductor curt", "AM": "adductor major",
           "SM": "semimembranós", "ST": "semitendinós", "BL": "cap llarg del bíceps femoral",
           "BB": "cap curt del bíceps femoral", "GMX": "gluti major", "GMD": "gluti mitjà", "GMN": "gluti menor",
           "TFL": "tensor de la fàscia lata", "IL": "ilíac", "TA": "tibial anterior",
           "EDL": "extensor llarg dels dits/del dit gros", "PER": "peroneal llarg", "SOL": "soli",
           "MG": "gastrocnemi medial", "LG": "gastrocnemi lateral", "TP": "tibial posterior",
           "FDL": "flexor llarg dels dits", "FHL": "flexor llarg del dit gros"},
    "es": {"RF": "recto femoral", "VL": "vasto lateral", "VI": "vasto intermedio", "VM": "vasto medial",
           "SA": "sartorio", "GR": "grácil", "AL": "aductor largo", "AB": "aductor corto", "AM": "aductor mayor",
           "SM": "semimembranoso", "ST": "semitendinoso", "BL": "cabeza larga del bíceps femoral",
           "BB": "cabeza corta del bíceps femoral", "GMX": "glúteo mayor", "GMD": "glúteo medio",
           "GMN": "glúteo menor", "TFL": "tensor de la fascia lata", "IL": "ilíaco", "TA": "tibial anterior",
           "EDL": "extensor largo de los dedos/del dedo gordo", "PER": "peroneo largo", "SOL": "sóleo",
           "MG": "gastrocnemio medial", "LG": "gastrocnemio lateral", "TP": "tibial posterior",
           "FDL": "flexor largo de los dedos", "FHL": "flexor largo del dedo gordo"},
    "en": {c: L.NAMES[c] for c in L.CODES},
}

T = {
    "ca": {
        "title": "Informe estructurat (generat automàticament; requereix validació per un especialista)",
        "findings": "Troballes", "regions": {"pelvis": "Pelvis", "thigh": "Cuixes", "leg": "Cames"},
        "sev": {1: "canvis lleus", 2: "substitució adiposa moderada", 3: "substitució adiposa greu",
                4: "substitució adiposa gairebé completa"},
        "of": "de", "preserved": "Preservació relativa", "unable": "No valorable",
        "not_covered": "no inclosa a les sèries analitzades o no valorable",
        "pattern": "Patró", "proximal": "predominantment proximal", "distal": "predominantment distal",
        "diffuse": "sense clar predomini proximal o distal", "sym": "simètric", "asym": "asimètric",
        "comp": "amb predomini al compartiment",
        "conclusion": "Conclusió", "suggests": "Patró suggestiu de",
        "because": "pels signes", "unlikely": "Poc probable",
        "against": "perquè", "expected": "s'esperaria", "more": "més afectat que", "but": "i és al revés",
        "no_pattern": "Sense afectació selectiva suficient per proposar un patró.",
        "rim": "afectació perifèrica (de fora cap a dins)", "core": "afectació central",
        "atrophy": "Atròfia relativa", "hypertrophy": "Augment relatiu de volum",
        "limits": "Limitacions",
        "lim_text": "Graduació basada en T1 (no Dixon); el volum es valora només a la cuixa i en relació amb controls adults públics (a la cama, la pseudohipertròfia no es pot valorar); suggeriment orientatiu, no és un diagnòstic.",
    },
    "es": {
        "title": "Informe estructurado (generado automáticamente; requiere validación por un especialista)",
        "findings": "Hallazgos", "regions": {"pelvis": "Pelvis", "thigh": "Muslos", "leg": "Piernas"},
        "sev": {1: "cambios leves", 2: "sustitución grasa moderada", 3: "sustitución grasa grave",
                4: "sustitución grasa casi completa"},
        "of": "de", "preserved": "Preservación relativa", "unable": "No valorable",
        "not_covered": "no incluida en las series analizadas o no valorable",
        "pattern": "Patrón", "proximal": "predominantemente proximal", "distal": "predominantemente distal",
        "diffuse": "sin claro predominio proximal o distal", "sym": "simétrico", "asym": "asimétrico",
        "comp": "con predominio en el compartimento",
        "conclusion": "Conclusión", "suggests": "Patrón sugestivo de",
        "because": "por los signos", "unlikely": "Poco probable",
        "against": "porque", "expected": "se esperaría", "more": "más afectado que", "but": "y es al revés",
        "no_pattern": "Sin afectación selectiva suficiente para proponer un patrón.",
        "rim": "afectación periférica (de fuera hacia dentro)", "core": "afectación central",
        "atrophy": "Atrofia relativa", "hypertrophy": "Aumento relativo de volumen",
        "limits": "Limitaciones",
        "lim_text": "Graduación basada en T1 (no Dixon); el volumen se valora solo en el muslo y respecto a controles adultos "
                    "públicos (en la pierna, la pseudohipertrofia no se puede valorar); "
                    "sugerencia orientativa, no es un diagnóstico.",
    },
    "en": {
        "title": "Structured report (automatically generated; requires validation by a specialist)",
        "findings": "Findings", "regions": {"pelvis": "Pelvis", "thigh": "Thighs", "leg": "Legs"},
        "sev": {1: "mild changes", 2: "moderate fatty replacement", 3: "severe fatty replacement",
                4: "near-complete fatty replacement"},
        "of": "of", "preserved": "Relative sparing", "unable": "Not assessable",
        "not_covered": "not covered by the analysed series or not assessable",
        "pattern": "Pattern", "proximal": "predominantly proximal", "distal": "predominantly distal",
        "diffuse": "without clear proximal or distal predominance", "sym": "symmetric", "asym": "asymmetric",
        "comp": "predominating in the",
        "conclusion": "Conclusion", "suggests": "Pattern suggestive of",
        "because": "given", "unlikely": "Less likely",
        "against": "because", "expected": "one would expect", "more": "more affected than", "but": "and it is the opposite",
        "no_pattern": "No selective involvement sufficient to propose a pattern.",
        "rim": "peripheral (outside-in) involvement", "core": "central involvement",
        "atrophy": "Relative atrophy", "hypertrophy": "Relative enlargement",
        "limits": "Limitations",
        "lim_text": "T1-based grading (not Dixon); volume is assessed only in the thigh, relative to public adult "
                    "controls (calf pseudohypertrophy cannot be assessed); "
                    "indicative suggestion, not a diagnosis.",
    },
}

DISEASE_SHORT = {"DMD": "distrofinopatia (DMD)", "COL6": "col·lagenopatia VI", "LAMA2": "LAMA2",
                 "LMNA": "laminopatia (LMNA)", "SEPN1": "miopatia SEPN1", "RYR1": "miopatia RYR1",
                 "TPM3": "miopatia TPM3", "TTN": "titinopatia (TTN)", "SMA": "atròfia muscular espinal",
                 "TK2": "dèficit de TK2"}
DISEASE_SHORT_ES = {"DMD": "distrofinopatía (DMD)", "COL6": "colagenopatía VI", "LAMA2": "LAMA2",
                    "LMNA": "laminopatía (LMNA)", "SEPN1": "miopatía SEPN1", "RYR1": "miopatía RYR1",
                    "TPM3": "miopatía TPM3", "TTN": "titinopatía (TTN)", "SMA": "atrofia muscular espinal",
                    "TK2": "déficit de TK2"}


@dataclass
class Line:
    text: str
    refs: list[str]


def _join(items: list[str], lang: str) -> str:
    if len(items) <= 1:
        return "".join(items)
    last = {"ca": " i ", "es": " y ", "en": " and "}[lang]
    return ", ".join(items[:-1]) + last + items[-1]


def _dname(code: str, cand_names: dict, lang: str) -> str:
    if lang == "ca":
        return DISEASE_SHORT.get(code, code)
    if lang == "es":
        return DISEASE_SHORT_ES.get(code, code)
    return cand_names.get(code, code)


def narrative(report, lang: str = "ca", n_suggest: int = 2, n_unlikely: int = 3) -> list[Line]:
    t, nm = T[lang], NAMES[lang]
    out: list[Line] = [Line(t["title"], [])]
    f_by = {}
    for f in report.findings:
        f_by.setdefault(f.muscle, []).append(f)

    # 1. findings by region (bilateral grade = max of assessed sides)
    out.append(Line(f"{t['findings']}:", []))
    region_mean = {}
    for region in ("pelvis", "thigh", "leg"):
        codes = L.REGIONS[region]
        assessed = {c: [f for f in f_by.get(c, []) if f.status == "assessed"] for c in codes}
        assessed = {c: fs for c, fs in assessed.items() if fs}
        if not assessed:
            out.append(Line(f"  {t['regions'][region]}: {t['not_covered']}.", []))
            continue
        grade = {c: max(f.grade for f in fs) for c, fs in assessed.items()}
        region_mean[region] = sum(grade.values()) / len(grade)
        parts, refs = [], []
        for g in (4, 3, 2, 1):
            cs = [c for c in codes if grade.get(c) == g]
            if cs:
                parts.append(f"{t['sev'][g]} {t['of']} {_join([nm[c] for c in cs], lang)}")
                refs += [f.id for c in cs for f in assessed[c]]
        pres = [c for c in codes if grade.get(c) == 0]
        text = f"  {t['regions'][region]}: " + ("; ".join(parts) if parts else "")
        if pres:
            text += (". " if parts else "") + f"{t['preserved']} {t['of']} {_join([nm[c] for c in pres], lang)}"
            refs += [f.id for c in pres for f in assessed[c]]
        dist = [(c, f.evidence.get("distribution")) for c in assessed for f in assessed[c]
                if f.evidence.get("distribution") in ("rim", "core")]
        for kind in ("rim", "core"):
            cs = sorted({c for c, d in dist if d == kind})
            if cs:
                text += f". {t[kind].capitalize()}: {_join([nm[c] for c in cs], lang)}"
        for kind in ("atrophy", "hypertrophy"):
            cs = sorted({c for c in assessed for f in assessed[c] if f.evidence.get("volume") == kind})
            if cs:
                text += f". {t[kind]}: {_join([nm[c] for c in cs], lang)}"
                refs += [f.id for c in cs for f in assessed[c] if f.evidence.get("volume") == kind]
        missing = [c for c in codes if c not in assessed]
        if missing and len(missing) < len(codes):
            text += f". {t['unable']}: {_join([nm[c] for c in missing], lang)}"
        out.append(Line(text + ".", refs))

    # 2. pattern
    prox = [region_mean[r] for r in ("pelvis", "thigh") if r in region_mean]
    dist_ = region_mean.get("leg")
    if prox and dist_ is not None and abs(max(prox) - dist_) >= 0.5:
        where = t["proximal"] if max(prox) > dist_ else t["distal"]
    elif prox and dist_ is None:
        where = None
    else:
        where = t["diffuse"]
    asym = any("Asymmetry" in s.text for s in report.sentences)
    comp = [s for s in report.sentences if "predominates in the" in s.text]
    bits = [b for b in (where, t["asym"] if asym else t["sym"]) if b]
    out.append(Line(f"{t['pattern']}: {', '.join(bits)}.", [r for s in comp for r in s.refs]))

    # 3. conclusion with reasons
    sg = report.suggestions
    out.append(Line(f"{t['conclusion']}:", []))
    if not sg:
        out.append(Line("  " + t["no_pattern"], []))
    else:
        names = {s.disease: s.name for s in sg}
        for s in sg[:n_suggest]:
            reasons = [x for x in s.supporting if "key sign" in x.text or ":" in x.text][:3] or s.supporting[:3]
            rtxt = _join([_reason(x.text, nm, t) for x in reasons], lang)
            out.append(Line(f"  {t['suggests']} {_dname(s.disease, names, lang)} ({t['because']}: {rtxt}).",
                            sorted({r for x in reasons for r in x.refs})))
        unlikely = getattr(report, "unlikely", [])[:n_unlikely]
        if unlikely:
            parts, refs = [], []
            for d, name, chk in unlikely:
                parts.append(f"{_dname(d, {d: name}, lang)} ({t['against']} {_reason(chk.text, nm, t, against=True)})")
                refs += chk.refs
            out.append(Line(f"  {t['unlikely']}: " + "; ".join(parts) + ".", sorted(set(refs))))
    out.append(Line(f"{t['limits']}: {t['lim_text']}", []))
    return out


def _reason(check_text: str, nm: dict, t: dict, against: bool = False) -> str:
    """'key sign: AM more affected than GR' -> 'adductor major més afectat que gràcil'."""
    txt = check_text.replace("key sign: ", "")
    if " more affected than " in txt:
        a, b = txt.split(" more affected than ")
        a, b = a.strip(), b.strip()
        if against:
            return f"{t['expected']} {nm.get(a, a)} {t['more']} {nm.get(b, b)} {t['but']}"
        return f"{nm.get(a, a)} {t['more']} {nm.get(b, b)}"
    if ":" in txt:
        code, rest = txt.split(":", 1)
        kind = ("atrophy" if "atrophy" in rest else "hypertrophy" if "hypertrophy" in rest
                else "rim" if "rim" in rest else "core" if "core" in rest else None)
        if kind:
            return f"{t[kind]} ({nm.get(code.strip(), code.strip())})"
    return txt


def as_text(lines: list[Line], with_refs: bool = True) -> str:
    return "\n".join(f"{ln.text}" + (f"  [{', '.join(ln.refs)}]" if with_refs and ln.refs else "") for ln in lines)
