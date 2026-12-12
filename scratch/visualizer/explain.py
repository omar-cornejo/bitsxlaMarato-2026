"""mini-muscle: capa opcional de redacción con Gemma local.

La fuente de verdad es el informe determinista. El LLM solo recibe un JSON
cerrado de hechos y devuelve una versión divulgativa. Si inventa algo, se
descarta y se usa el texto determinista.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "scratch" / "tableA")):
    if p not in sys.path:
        sys.path.insert(0, p)

from muscledecode import labels as L  # noqa: E402
from muscledecode.report.narrative import DISEASE_SHORT, NAMES  # noqa: E402

from report import build_payload  # noqa: E402

MODEL = os.environ.get("MUSCLEDECODE_LLM", "gemma2:2b")
HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
MUSCLE_CA = NAMES["ca"]


def _disease_ca(code: str, fallback: str | None = None) -> str:
    return DISEASE_SHORT.get(code, fallback or code)


def facts_from_entry(entry: dict, source: str = "hybrid") -> dict:
    payload = build_payload(entry, source)
    result, match = payload["result"], payload["match"]
    rows = result.get("rows") or []

    def row(code, side, region, status, grade, ff, assessable):
        return {
            "code": code, "side": side, "region": region,
            "name": MUSCLE_CA.get(code, code),
            "grade": grade, "ff": ff,
            "status": status, "assessable": bool(assessable),
        }

    assessed = [
        row(r.get("code"), r.get("side"), r.get("region"), r.get("status"),
            r.get("grade"), r.get("ff"), r.get("assessable", r.get("status") == "ok"))
        for r in rows
    ]
    affected = [r for r in assessed if r["assessable"] and r["grade"] is not None and r["grade"] >= 2]
    mild = [r for r in assessed if r["assessable"] and r["grade"] == 1]
    preserved = [r for r in assessed if r["assessable"] and r["grade"] == 0]
    unable = [r for r in assessed if not r["assessable"]]

    coverage = result.get("coverage") or {}
    top3 = []
    for c in (match.get("top3") or [])[:3]:
        top3.append({
            "disease": c.get("disease"),
            "name": _disease_ca(c.get("disease"), c.get("name")),
            "score": round(float(c.get("score", 0.0)), 3),
            "coverage": round(float(c.get("coverage", 0.0)), 3),
            "supporting": [x.get("text") for x in (c.get("supporting") or [])[:5]],
            "against": [x.get("text") for x in (c.get("against") or [])[:5]],
        })

    # deterministic pattern summaries (the LLM may phrase them, not invent them)
    def mean_grade(region):
        gs = [r["grade"] for r in assessed if r.get("region") == region and r["assessable"] and r["grade"] is not None]
        return sum(gs) / len(gs) if gs else None
    prox = [mean_grade(r) for r in ("pelvis", "thigh") if mean_grade(r) is not None]
    leg = mean_grade("leg")
    if prox and leg is not None and abs(max(prox) - leg) >= 0.5:
        pattern = "proximal" if max(prox) > leg else "distal"
    else:
        pattern = "difús"
    pairs = {}
    for r in assessed:
        if r["assessable"] and r["grade"] is not None:
            pairs.setdefault(r["code"], {})[r["side"]] = r["grade"]
    asymmetric = any(abs(v.get("R", 0) - v.get("L", 0)) >= 2 for v in pairs.values() if "R" in v and "L" in v)
    symmetry = "asimètric" if asymmetric else "simètric"

    limitations = [
        "Graduació basada en T1, no en Dixon.",
        "Referència de normalitat pública adulta; no hi ha baseline pediàtric validat.",
    ]
    if float(match.get("top1_coverage") or 0) < 0.5:
        limitations.append("Cobertura de checks inferior al 50%: el patró no és interpretable.")
    if result.get("sequence") == "TIRM":
        limitations.append("TIRM: no es pot graduar el greix amb el model T1.")

    return {
        "case": result.get("case_id"),
        "source": source,
        "sequence": result.get("sequence"),
        "quality": result.get("quality"),
        "coverage": {
            region: {
                "assessed": int(v.get("assessed", 0)),
                "total": int(v.get("total", 0)),
            }
            for region, v in coverage.items()
        },
        "pattern": pattern,
        "symmetry": symmetry,
        "match_status": match.get("match_status"),
        "top1": match.get("top1"),
        "top1_coverage": match.get("top1_coverage"),
        "margin": match.get("margin"),
        "affected": affected,
        "mild": mild,
        "preserved": preserved,
        "unable": unable,
        "top3": top3,
        "limitations": limitations,
        "allowed_muscles": sorted({r["code"] for r in assessed}),
        "allowed_diseases": sorted({c["disease"] for c in top3}),
        "has_against": any(c.get("against") for c in top3),
    }


def build_prompt(facts: dict) -> str:
    # the prompt only gets the facts the text may mention; validation keeps the rest
    public = {
        "case": facts["case"],
        "sequence": facts["sequence"],
        "coverage": facts["coverage"],
        "pattern": facts["pattern"],
        "symmetry": facts["symmetry"],
        "match_status": facts["match_status"],
        "top3": facts["top3"],
        "affected": facts["affected"],
        "mild": facts["mild"],
        "preserved": facts["preserved"],
        "unable": facts["unable"],
        "limitations": facts["limitations"],
    }
    facts_json = json.dumps(public, ensure_ascii=False, indent=2)
    return f"""Ets mini-muscle, un assistent de redacció. No ets metge i no fas diagnòstics.

Utilitza NOMÉS els fets del JSON. No afegeixis cap múscul, xifra, malaltia, signe ni dada que no surti al JSON.
No canviïs els noms dels músculs ni els graus. Escriu "grau", no "gradació".
No facis servir la paraula "assessable".
Si coverage < 0.5, no donis cap conclusió: digues que no és interpretable.
No diguis "poc probable" si no hi ha cap signe en contra al JSON.
No facis servir les paraules "diagnòstic", "confirma" ni "és segur".
Escriu en català, amb aquestes seccions:
1. Troballes: per pelvis, cuixes i cames.
2. Patró: usa el camp pattern i symmetry.
3. Conclusió: només si coverage >= 0.5; si no, "No interpretable per cobertura insuficient".
4. Limitacions.

Fets:
{facts_json}
"""


def _call_ollama(prompt: str, model: str = MODEL, host: str = HOST) -> str:
    body = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "num_predict": 500, "num_ctx": 4096, "num_gpu": 0},
        "keep_alive": "2m",
    }
    req = urllib.request.Request(
        host + "/api/generate",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        data = json.loads(r.read().decode("utf-8"))
    return str(data.get("response", "")).strip()


def _numbers(text: str) -> set[str]:
    out = set()
    for m in re.findall(r"\d+(?:[.,]\d+)?\s*%?", text):
        out.add(m.replace(" ", "").replace(",", ".").lower())
    return out


def clean_text(text: str, facts: dict) -> str:
    text = text.replace("## ", "").replace("**", "")
    text = text.replace("usa el camp pattern i symmetry", facts.get("pattern", "") + ", " + facts.get("symmetry", ""))
    text = text.replace("pattern i symmetry", facts.get("pattern", "") + ", " + facts.get("symmetry", ""))
    text = text.replace("només si coverage >= 0.5; si no, ", "")
    if float(facts.get("top1_coverage") or 0) < 0.5:
        lines = []
        for line in text.splitlines():
            if line.lower().startswith("conclusió"):
                lines.append("Conclusió: No interpretable per cobertura insuficient.")
            else:
                lines.append(line)
        text = "\n".join(lines)
    return text.strip()


def validate(text: str, facts: dict) -> list[str]:
    errs = []
    low = text.lower()
    if len(text.strip()) < 80:
        errs.append("resposta massa curta")
    if "troballes" not in low:
        errs.append("falta la secció Troballes")
    if "limitacions" not in low:
        errs.append("falta la secció Limitacions")

    allowed_codes = set(facts["allowed_muscles"])
    for code in L.CODES:
        if code not in allowed_codes and re.search(rf"\b{re.escape(code)}\b", text):
            errs.append(f"múscul no present: {code}")
    allowed_names = {MUSCLE_CA[c] for c in allowed_codes if c in MUSCLE_CA}
    for code, name in MUSCLE_CA.items():
        if code in allowed_codes:
            continue
        if re.search(rf"\b{re.escape(name)}\b", low):
            errs.append(f"múscul no present: {name}")

    allowed_dis = set(facts["allowed_diseases"])
    for code, name in DISEASE_SHORT.items():
        if code in allowed_dis:
            continue
        if re.search(rf"\b{re.escape(name)}\b", low) or re.search(rf"\b{code}\b", text):
            errs.append(f"malaltia fora del top-3: {code}")

    if "poc probable" in low and not facts.get("has_against"):
        errs.append("'poc probable' sense cap signe en contra")

    if float(facts.get("top1_coverage") or 0) < 0.5:
        bad = re.search(r"(patró suggestiu|suggestiu de|compatible amb|conclusió:)", low)
        if bad and "no interpretable" not in low:
            errs.append("conclusió amb coverage < 0.5")

    if re.search(r"\b(diagnòstic|diagnostic|confirma|és segur)\b", low):
        errs.append("llenguatge de diagnòstic")

    # numbers: only allow numbers present in the facts JSON, formatting variants included
    blob = json.dumps(facts, ensure_ascii=False)
    allowed_numbers = _numbers(blob)
    # allow common percentage renderings of fractions in the facts
    for v in re.findall(r"0\.\d+|1\.0|0\.0", blob):
        try:
            x = float(v)
            allowed_numbers |= {f"{x*100:.0f}%", f"{x*100:.1f}%", f"{x*100:.2f}%"}
        except ValueError:
            pass
    for n in _numbers(text):
        if n not in allowed_numbers and n not in {"1", "2", "3", "4", "5", "50", "0", "100"}:
            # 1-5 can be Mercuri grades; 50/100 are coverage thresholds
            errs.append(f"xifra no present als fets: {n}")
            break
    return sorted(set(errs))


def explain_entry(entry: dict, source: str = "hybrid", model: str = MODEL) -> dict:
    try:
        facts = facts_from_entry(entry, source)
    except Exception as exc:
        return {"ok": False, "model": model, "error": f"fets no disponibles: {type(exc).__name__}: {exc}"}
    prompt = build_prompt(facts)
    t0 = time.time()
    try:
        text = _call_ollama(prompt, model=model)
    except urllib.error.URLError as exc:
        return {"ok": False, "model": model, "error": f"mini-muscle no disponible: {exc.reason}"}
    except Exception as exc:
        return {"ok": False, "model": model, "error": f"mini-muscle: {type(exc).__name__}: {exc}"}
    text = clean_text(text, facts)
    errs = validate(text, facts)
    if errs:
        return {"ok": False, "model": model, "error": "validació fallida", "details": errs,
                "elapsed": round(time.time() - t0, 1)}
    return {"ok": True, "model": model, "text": text, "elapsed": round(time.time() - t0, 1)}
