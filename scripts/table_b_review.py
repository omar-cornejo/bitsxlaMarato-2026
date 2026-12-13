"""Write a one-page-per-disease review sheet of Table B (knowledge/patterns.yaml) for a clinical expert.

    .venv/bin/python scripts/table_b_review.py > docs_public/TABLA_B_revision.md
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from muscledecode import labels as L  # noqa: E402
from muscledecode.knowledge.patterns import load_patterns  # noqa: E402

ES = {"RF": "recto femoral", "VL": "vasto lateral", "VI": "vasto intermedio", "VM": "vasto medial",
      "SA": "sartorio", "GR": "grácil", "AL": "aductor largo", "AB": "aductor corto", "AM": "aductor mayor",
      "SM": "semimembranoso", "ST": "semitendinoso", "BL": "bíceps femoral (cabeza larga)",
      "BB": "bíceps femoral (cabeza corta)", "GMX": "glúteo mayor", "GMD": "glúteo medio", "GMN": "glúteo menor",
      "TFL": "tensor de la fascia lata", "IL": "ilíaco", "TA": "tibial anterior", "EDL": "extensor largo dedos",
      "PER": "peroneo largo", "SOL": "sóleo", "MG": "gastrocnemio medial", "LG": "gastrocnemio lateral",
      "TP": "tibial posterior", "FDL": "flexor largo dedos", "FHL": "flexor largo del dedo gordo"}
# measured on the full Myo-Guide set (974 subjects) with the current profiles;
# `scripts/predictor_eval.py myoguide --xlsx <myoguide_dryad_data.xlsx>` reproduces it
GENERIC = {"LAMA2": 1, "LMNA": 16, "TK2": 5, "SEPN1": 13, "TPM3": 12, "TTN": 8, "DMD": 9, "COL6": 10, "SMA": 4, "RYR1": 1}


def names(codes, region):
    return ", ".join(ES[c] for c in codes if L.REGION[c] == region) or "—"


print("# Tabla B: hoja de revisión para un experto\n")
print("Patrones que usa el sistema para sugerir enfermedad (`muscledecode/knowledge/patterns.yaml`), resumidos")
print("de los artículos de la carpeta de referencia. **Por favor, corrija lo que no se ajuste a su experiencia en")
print("niños**: músculos que sobran o faltan, signos clave, y si el patrón cambia con la edad.\n")
print("La columna *falso 1.º* indica con qué frecuencia este patrón sale primero en los 974 pacientes públicos que NO")
print("tienen esta enfermedad (Myo-Guide, otras distrofias): un valor alto indica un patrón demasiado genérico. Se mide")
print("con `scripts/predictor_eval.py myoguide` (mitad determinista: estable).\n")
for k, p in load_patterns().items():
    print(f"## {k}: {p['name']}  ·  falso 1.º: {GENERIC.get(k, '?')} %\n")
    print("| | Muslo | Pelvis | Pierna |")
    print("|---|---|---|---|")
    for label, field in (("Afectados", "involved"), ("Precoces", "early"), ("Preservados", "spared")):
        print(f"| {label} | {names(p[field], 'thigh')} | {names(p[field], 'pelvis')} | {names(p[field], 'leg')} |")
    keys = "; ".join(f"{ES[a]} > {ES[b]}" for a, b in p.get("key_contrasts", []))
    print(f"\n**Signos clave** (A más afectado que B): {keys or '—'}  ")
    pkeys = p.get("pediatric_key_contrasts")
    if pkeys:
        pkeys = "; ".join(f"{ES[a]} > {ES[b]}" for a, b in pkeys)
        print(f"\n**Signos clave pediátricos** (<18 años, edad del DICOM): {pkeys}  ")
    for fld, txt in (("distribution", "Distribución intramuscular"), ("volume", "Volumen"), ("gradient", "Gradiente")):
        if p.get(fld):
            print(f"**{txt}:** " + ", ".join(f"{ES[c]}: {v}" for c, v in p[fld].items()) + "  ")
    print("\n**Matices:**")
    for c in p.get("caveats", []):
        print(f"- {c}")
    print("\n**Referencias:**")
    for r in p.get("refs", []):
        print(f"- {r}")
    print("\n**Correcciones del experto:** ______________________________________________\n")
    print("---\n")
