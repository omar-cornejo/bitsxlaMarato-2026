"""Informe HTML determinista para casos held-out (catalán)."""

from __future__ import annotations

from datetime import datetime
from html import escape

from muscledecode import labels as L
from muscledecode.report.narrative import DISEASE_SHORT, NAMES
from narrative_rules import TITLE, explanation_from_payload

REGION_CA = {"thigh": "Cuixes", "pelvis": "Pelvis", "leg": "Cames"}
SIDE_CA = {"R": "Dret", "L": "Esquerre"}
STATUS_CA = {
    "normal": "Normal",
    "normal_or_early": "Normal o molt precoç",
    "known_pattern": "Patró compatible",
    "ambiguous": "Ambigu",
    "low_coverage": "Cobertura baixa",
    "not_catalogued": "No catalogat",
    "not_matchable": "Sense patró",
    "unable_tirm": "No valorable (TIRM)",
    "unable_to_assess": "No valorable",
}
QUALITY_CA = {"ok": "Correcta", "low_coverage": "Cobertura baixa", "unable": "No valorable"}


def pct(value) -> str:
    if value is None:
        return "—"
    return f"{100 * float(value):.1f}%"


def disease_label(code: str, fallback: str | None = None) -> str:
    return DISEASE_SHORT.get(code, fallback or code)


def translate_check(text: str) -> str:
    replacements = (
        ("key sign:", "signe clau:"),
        ("more affected than", "més afectat que"),
        ("not expected in this disease", "no esperat en aquesta malaltia"),
        ("pattern", "patró"),
        ("atrophy", "atròfia"),
        ("hypertrophy", "hipertròfia"),
        ("normal", "normal"),
    )
    out = text
    for a, b in replacements:
        out = out.replace(a, b)
    return out


def _badge(text: str, cls: str) -> str:
    return f'<span class="badge {cls}">{escape(text)}</span>'


def _coverage_rows(result: dict) -> str:
    rows = []
    for region in ("thigh", "pelvis", "leg"):
        cov = (result.get("coverage") or {}).get(region) or {}
        assessed = cov.get("assessed", 0)
        total = cov.get("total", 0)
        frac = (assessed / total) if total else 0
        cls = "ok" if frac >= 0.8 else "warn" if frac >= 0.5 else "bad"
        info = (result.get("regions") or {}).get(region)
        detail = ""
        if info:
            bits = [str(info.get("series") or "—")]
            if info.get("slices") is not None:
                bits.append(f"{info['slices']} talls")
            if info.get("fat_suppressed"):
                bits.append("seqüència amb supressió de greix")
            if info.get("low_contrast"):
                bits.append("contrast greix/múscul baix")
            detail = " · ".join(bits)
        elif result.get("sequence") == "TIRM":
            detail = "TIRM: no es pot graduar greix"
        elif assessed:
            detail = "segmentació disponible"
        else:
            detail = "no coberta per cap sèrie"
        rows.append(
            f"<tr><td>{REGION_CA[region]}</td>"
            f"<td>{assessed}/{total}</td>"
            f"<td><div class='bar'><span class='{cls}' style='width:{100*frac:.1f}%'></span></div></td>"
            f"<td class='muted'>{escape(detail)}</td></tr>"
        )
    return "".join(rows)


def _findings(result: dict) -> tuple[list[dict], str]:
    res = result.get("_res")
    if res is not None and getattr(res, "report", None) is not None:
        rows = []
        for f in res.report.findings:
            ev = f.evidence or {}
            rows.append(
                {
                    "code": f.muscle,
                    "side": f.side,
                    "name": NAMES["ca"].get(f.muscle, f.muscle_name),
                    "status": f.status,
                    "grade": f.grade,
                    "reason": f.reason,
                    "ff": ev.get("fat_fraction"),
                    "region": L.REGION.get(f.muscle, ""),
                }
            )
    else:
        rows = []
        for r in result.get("rows", []):
            code = r.get("code") or r.get("muscle")
            assessed = bool(r.get("assessable", r.get("status") == "ok")) and r.get("grade") is not None
            rows.append(
                {
                    "code": code,
                    "side": r.get("side"),
                    "name": NAMES["ca"].get(code, code),
                    "status": "assessed" if assessed else "unable",
                    "grade": r.get("grade"),
                    "reason": r.get("status"),
                    "ff": r.get("ff"),
                    "region": r.get("region", ""),
                }
            )

    assessed = [r for r in rows if r["status"] == "assessed" and r["grade"] is not None]
    affected = [r for r in assessed if r["grade"] >= 2]
    mild = [r for r in assessed if r["grade"] == 1]
    preserved = [r for r in assessed if r["grade"] == 0]
    unable = [r for r in rows if r["status"] != "assessed"]

    def names(items):
        return ", ".join(f"{REGION_CA.get(r['region'], '')} {r['name']} ({SIDE_CA.get(r['side'], r['side'])})" for r in items)

    summary = []
    if affected:
        summary.append(f"<p><strong>Músculs amb afectació moderada/greu:</strong> {escape(names(affected))}.</p>")
    if mild:
        summary.append(f"<p><strong>Canvis lleus:</strong> {escape(names(mild))}.</p>")
    if preserved:
        summary.append(f"<p><strong>Preservació relativa:</strong> {escape(names(preserved))}.</p>")
    if unable:
        summary.append(f"<p class='muted'><strong>No valorables:</strong> {len(unable)} músculs/lados.</p>")

    order = {"thigh": 0, "pelvis": 1, "leg": 2}
    assessed.sort(key=lambda r: (order.get(r["region"], 9), r["code"], r["side"]))
    body = []
    for r in assessed:
        grade = r["grade"]
        cls = "ok" if grade == 0 else "warn" if grade <= 2 else "bad"
        body.append(
            f"<tr><td>{escape(r['name'])}</td><td>{SIDE_CA.get(r['side'], r['side'])}</td>"
            f"<td class='{cls}'>{grade}</td><td>{pct(r['ff'])}</td>"
            f"<td>{escape(REGION_CA.get(r['region'], r['region']))}</td></tr>"
        )
    table = (
        "<details><summary>Taula completa de músculs avaluats</summary>"
        "<table class='small'><thead><tr><th>Múscul</th><th>Costat</th><th>Grau</th><th>FF</th><th>Regió</th></tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table></details>"
    )
    return summary, table


def _pattern_section(match: dict) -> str:
    status = match.get("match_status")
    note = match.get("note")
    top3 = match.get("top3") or []
    margin = match.get("margin")

    bits = [
        f"<p><strong>Estat:</strong> {_badge(STATUS_CA.get(status, status or '—'), 'ok' if status == 'known_pattern' else 'warn' if status in ('low_coverage', 'ambiguous', 'normal_or_early') else 'bad')}</p>"
    ]
    if note:
        bits.append(f"<p class='muted'>{escape(str(note))}</p>")
    if not top3:
        bits.append("<p>No hi ha cap patró compatible amb prou cobertura.</p>")
        return "".join(bits)

    if (match.get("top1_coverage") or 0) < 0.5:
        bits.append(
            "<div class='alert'><strong>Cobertura &lt; 50%.</strong> "
            "El patró no és interpretable; cal revisar les sèries i la segmentació.</div>"
        )

    for i, c in enumerate(top3, 1):
        cls = "top1" if i == 1 else "topx"
        support = "".join(f"<li>{escape(translate_check(x['text']))}</li>" for x in (c.get("supporting") or [])[:6])
        against = "".join(f"<li>{escape(translate_check(x['text']))}</li>" for x in (c.get("against") or [])[:6])
        false_first = c.get("false_first")
        ff = f" · fals primer {100*false_first:.0f}%" if false_first is not None else ""
        bits.append(
            f"<div class='card {cls}'><div class='cardhead'><span class='rank'>#{i}</span>"
            f"<strong>{escape(disease_label(c['disease'], c.get('name')))}</strong>"
            f"<span class='score'>{c['score']:+.2f}</span></div>"
            f"<div class='muted'>cobertura {pct(c.get('coverage'))}{ff}</div>"
            f"<div class='checks'><div><em>A favor</em><ul>{support or '<li>—</li>'}</ul></div>"
            f"<div><em>En contra</em><ul>{against or '<li>—</li>'}</ul></div></div></div>"
        )
    if margin is not None:
        bits.append(f"<p class='muted'>Marge top-1/top-2: {margin:+.3f}" + (" · ambigu si &lt; 0.05" if margin < 0.05 else "") + "</p>")
    return "".join(bits)


def _nearest_section(nearest: list[dict]) -> str:
    if not nearest:
        return "<p class='muted'>No hi ha casos locals comparables amb prou músculs compartits.</p>"
    rows = []
    for i, r in enumerate(nearest, 1):
        label = f" ({escape(r['label'])})" if r.get("label") and r["label"] != "—" else ""
        rows.append(
            f"<tr><td>{i}</td><td>{escape(r['case_id'])}{label}</td>"
            f"<td>{r['distance']:.3f}</td><td>{r['n_shared']}</td><td>{escape(r['metric'])}</td></tr>"
        )
    return (
        "<p class='muted'>Comparació descriptiva amb els casos locals de referència; "
        "no és un diagnòstic ni una validació.</p>"
        "<table class='small'><thead><tr><th>#</th><th>Cas local</th><th>Distància</th><th>Músculs compartits</th><th>Mètrica</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def render_report(payload: dict, public: bool = False, generated: str | None = None, lang: str = "ca") -> str:
    result = payload["result"]
    match = payload["match"]
    nearest = payload.get("nearest") or []
    case_id = result.get("case_id", "H_?")
    generated = generated or datetime.now().strftime("%Y-%m-%d %H:%M")
    explanation = payload.get("explanation") or explanation_from_payload(payload, lang)
    explanation_title = TITLE.get(lang, TITLE["ca"])

    summary, table = _findings(result)
    warnings = result.get("warnings") or []
    warnings_html = ""
    if warnings:
        warnings_html = "<ul class='warnings'>" + "".join(f"<li>{escape(str(w))}</li>" for w in warnings) + "</ul>"

    nearest_html = ""
    if not public:
        nearest_html = f"<h2>Veïnatge amb casos locals</h2>{_nearest_section(nearest)}"

    normality = payload.get("normality") or {}
    normality_html = ""
    if normality:
        status = normality.get("status", "—")
        flags = normality.get("flags") or []
        status_cls = "ok" if status == "normal" else "warn" if status == "borderline" else "bad"
        rows = "".join(
            f"<tr><td>{escape(str(f.get('muscle', '—')))}</td><td>{escape(str(f.get('feature', '—')))}</td>"
            f"<td>{escape(str(f.get('value', '—')))}</td><td>{escape(str(f.get('threshold', '—')))}</td></tr>"
            for f in flags
        )
        normality_html = (
            "<h2>Normalitat</h2>"
            f"<p>Estat: {_badge(str(status), status_cls)} · {len(flags)} flag(s)</p>"
            + ("<table class='small'><thead><tr><th>Múscul</th><th>Feature</th><th>Valor</th><th>Llindar</th></tr></thead>"
               f"<tbody>{rows}</tbody></table>" if flags else "<p class='muted'>Sense flags.</p>")
        )

    return f"""<!doctype html>
<html lang="ca">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Informe {escape(case_id)}</title>
<style>
:root {{ --ink:#17212b; --muted:#5d6b7a; --line:#d9e0e7; --bg:#f6f8fa; --card:#fff; --ok:#1f7a4d; --warn:#a86400; --bad:#b3261e; --accent:#235789; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif; }}
main {{ max-width:1100px; margin:0 auto; padding:28px 20px 60px; }}
header {{ border-bottom:3px solid var(--accent); padding-bottom:14px; margin-bottom:22px; }}
h1 {{ margin:0 0 4px; font-size:28px; }}
h2 {{ margin:28px 0 10px; font-size:20px; border-bottom:1px solid var(--line); padding-bottom:5px; }}
h3 {{ margin:18px 0 8px; font-size:16px; }}
.muted {{ color:var(--muted); }}
.badge {{ display:inline-block; padding:2px 8px; border-radius:99px; font-size:13px; font-weight:600; color:#fff; }}
.badge.ok {{ background:var(--ok); }} .badge.warn {{ background:var(--warn); }} .badge.bad {{ background:var(--bad); }}
.meta {{ display:flex; flex-wrap:wrap; gap:8px 22px; margin-top:10px; color:var(--muted); font-size:14px; }}
table {{ width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--line); border-radius:8px; overflow:hidden; }}
th,td {{ padding:8px 10px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }}
th {{ background:#eef2f6; font-size:13px; text-transform:uppercase; letter-spacing:.03em; }}
tr:last-child td {{ border-bottom:none; }}
table.small {{ font-size:14px; }}
.bar {{ width:130px; height:9px; background:#e6ebf0; border-radius:99px; overflow:hidden; }}
.bar span {{ display:block; height:100%; }}
.bar .ok {{ background:var(--ok); }} .bar .warn {{ background:var(--warn); }} .bar .bad {{ background:var(--bad); }}
.card {{ background:var(--card); border:1px solid var(--line); border-left:5px solid var(--line); border-radius:8px; padding:12px 14px; margin:10px 0; }}
.card.top1 {{ border-left-color:var(--accent); box-shadow:0 2px 10px rgba(35,87,137,.08); }}
.cardhead {{ display:flex; align-items:center; gap:10px; }}
.rank {{ color:var(--muted); font-weight:700; }}
.score {{ margin-left:auto; font-variant-numeric:tabular-nums; font-weight:700; }}
.checks {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-top:8px; }}
.checks ul {{ margin:4px 0 0 18px; padding:0; }}
.checks li {{ margin:2px 0; }}
.alert {{ background:#fff4e5; border:1px solid #f0c27a; color:#6b4300; padding:10px 12px; border-radius:8px; margin:12px 0; }}
.explanation {{ background:#f7f9fb; border:1px solid var(--line); border-radius:8px; padding:12px 14px; white-space:pre-wrap; font:14px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace; }}
.warnings {{ background:#fff8f7; border:1px solid #e7b4af; padding:10px 12px 10px 28px; border-radius:8px; }}
details {{ margin-top:10px; }}
summary {{ cursor:pointer; color:var(--accent); font-weight:600; }}
footer {{ margin-top:36px; border-top:1px solid var(--line); padding-top:12px; color:var(--muted); font-size:13px; }}
@media (max-width:700px) {{ .checks {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body><main>
<header>
<h1>Informe de ressonància muscular</h1>
<div class="muted">ID cec: <strong>{escape(case_id)}</strong> · {escape(generated)}</div>
<div class="meta">
<span>Seqüència: <strong>{escape(str(result.get('sequence') or '—'))}</strong></span>
<span>Qualitat: <strong>{escape(QUALITY_CA.get(result.get('quality'), result.get('quality') or '—'))}</strong></span>
<span>Músculs avaluats: <strong>{result.get('n_assessed', 0)}</strong></span>
</div>
</header>

<div class="alert"><strong>Informe automàtic.</strong> És una suggerència descriptiva, no un diagnòstic. Cal correlacionar amb clínica, genètica i revisió especialitzada.</div>

<h2>Cobertura per regió</h2>
<table><thead><tr><th>Regió</th><th>Evaluats</th><th></th><th>Detall</th></tr></thead><tbody>{_coverage_rows(result)}</tbody></table>

<h2>Troballes</h2>
{''.join(summary) or "<p class='muted'>Sense troballes valorables.</p>"}
{warnings_html}
{table}

<h2>Patró suggestiu</h2>
{_pattern_section(match)}

<h2>{escape(explanation_title)}</h2>
<pre class="explanation">{escape(explanation)}</pre>

{normality_html}

{nearest_html}

<h2>Limitacions</h2>
<ul>
<li>Graduació basada en T1, no en Dixon; el greix és una estimació.</li>
<li>Referència de normalitat i voluntaris públics adults; no hi ha baseline pediàtric validat.</li>
<li>La cobertura per sota del 50% no és interpretable.</li>
<li>Els casos locals de referència són una comparació descriptiva, no una validació.</li>
<li>No s'han desat imatges, màscares ni dades identificatives en aquest informe.</li>
</ul>

<footer>
Informe generat automàticament per MuscleDecode · {escape(generated)} · No és un dispositiu mèdic.
</footer>
</main></body></html>"""


def render_index(payloads: list[dict], public: bool = False, generated: str | None = None) -> str:
    generated = generated or datetime.now().strftime("%Y-%m-%d %H:%M")
    rows = []
    for p in payloads:
        result, match = p["result"], p["match"]
        top = (match.get("top3") or [{}])[0]
        top_name = disease_label(top.get("disease", ""), top.get("name")) if top else "—"
        rows.append(
            f"<tr><td><a href='{escape(p['filename'])}'>{escape(result.get('case_id', '—'))}</a></td>"
            f"<td>{escape(top_name)}</td><td>{pct(match.get('top1_coverage'))}</td>"
            f"<td>{escape(STATUS_CA.get(match.get('match_status'), match.get('match_status') or '—'))}</td>"
            f"<td>{result.get('n_assessed', 0)}</td></tr>"
        )
    return f"""<!doctype html><html lang="ca"><head><meta charset="utf-8"><title>Held-out — informes</title>
<style>body{{font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif;margin:0;background:#f6f8fa;color:#17212b}}main{{max-width:900px;margin:0 auto;padding:28px 20px}}table{{width:100%;border-collapse:collapse;background:#fff;border:1px solid #d9e0e7}}th,td{{padding:9px 10px;border-bottom:1px solid #d9e0e7;text-align:left}}th{{background:#eef2f6;font-size:13px}}a{{color:#235789}}</style></head>
<body><main><h1>Informes held-out</h1><p class="muted">Generat {escape(generated)} · {len(payloads)} casos · No és un diagnòstic.</p>
<table><thead><tr><th>ID</th><th>Top-1</th><th>Cobertura</th><th>Estat</th><th>Músculs</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
</main></body></html>"""
