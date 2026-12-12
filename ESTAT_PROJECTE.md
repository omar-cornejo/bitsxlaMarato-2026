# Estat del projecte MuscleDecode: traspàs per continuar

Resum de tot el que s'ha fet perquè qualsevol membre de l'equip pugui continuar. Branca de treball:
**`tabla-a-unificada`** (fusió de `main` i `predictor-qc`; vegeu la secció 7). Les xifres detallades i la manera de reproduir-les són a `REPRODUCIBILITY.md`.

> **Normes de dades (obligatòries).** Les RM dels casos (`docs/casos/`) són confidencials:
> - Es llegeixen en només lectura i es processen en memòria. No s'escriuen imatges, màscares ni informes, ni en directoris temporals. Única excepció, decidida per l'equip: la Taula A amb `--out`, que només es pot desar dins de `docs/` (fora de git).
> - Fora de la màquina aprovada només es comparteixen **mètriques agregades**: executa sempre amb `--summary-only`. Les línies `[DMD case 1] ...` són per pacient i no es copien enlloc.
> - Els pesos entrenats amb casos no es guarden. Els entrenats només amb dades públiques, sí.
> - Slides, repositori i demos, només amb imatges sintètiques.
> - Si surt l'avís «Possible text burned into an image», cal avisar els mentors.
> - `docs/`, `runs/`, `models/` i `imagenes/` no es pugen mai. Un hook de pre-commit bloqueja DICOM, NIfTI, `.npy` i checkpoints.

## 1. Què fa el prototip

**Entrada:** una carpeta amb les sèries DICOM d'un pacient (cuixa, pelvis i/o cama, en T1).

**Sortida (en memòria):**
- per a cada múscul i costat: la fracció grassa, el grau de Mercuri (0–4), la distribució (vora o centre), l'àrea relativa (atròfia o hipertròfia), el gradient proximal/distal, l'asimetria i l'estat: valorat o **«unable to assess»** amb el motiu;
- un informe estructurat (JSON i text) en què cada frase enllaça amb el múscul, el tall i la mesura;
- la Taula A (`TABLA_A.md`);
- com a **suggeriment per a l'especialista**, el top-3 de malalties amb els signes a favor i en contra. El sistema s'absté si no hi ha prou evidència.

**Flux:**
1. **Lectura i selecció de sèrie:** `muscledecode/dicomio/` llegeix el DICOM (incloent-hi JPEG Lossless) en només lectura i en memòria. `case.choose_series` tria, per a cada regió, la sèrie que la mostra millor i descarta les que tenen supressió greix (STIR/TIRM).
2. **Segmentació:** `muscledecode/segment/musclemap.py` aplica MuscleMap whole-body v1.4 (MIT), que reconeix 113 estructures; nosaltres fem servir 27 músculs per costat. Té el preprocessament reimplementat en memòria. Per a nens petits, si troba pocs músculs, ho torna a provar amb la imatge ampliada ×1,6 o ×2,2.
3. **Segona opinió a la cuixa:** `muscledecode/segment/scratch_unet.py` és el UNet2D de l'equip, entrenat només amb dades públiques. Si els dos models no coincideixen en un múscul (Dice < 0,5), aquell múscul no es valora en aquell tall.
4. **Greix:** `muscledecode/grade/fat.py` calcula la pseudo-fracció grassa en T1 a partir de dues referències del mateix pacient, el múscul magre i el greix subcutani: (I − múscul) / (greix − múscul). Després la passa a graus de Mercuri.
5. **Control de qualitat:** `muscledecode/qc/` i `case.py` decideixen quan un múscul o una regió és «unable to assess»: múscul massa petit, fora del camp, confiança baixa, supressió greix, **contrast greix/múscul < 1,8** o desacord entre els models.
6. **Coneixement:** la **Taula B** és `muscledecode/knowledge/patterns.yaml`, amb 10 malalties (COL6, DMD, LAMA2, LMNA, RYR1, SEPN1, SMA, TK2, TPM3, TTN). Té els músculs afectats, preservats i precoços, els signes clau («A més afectat que B»), la distribució, el volum i el gradient, cadascun amb la seva cita. La versió llegible per al ponent és `docs_public/TABLA_B_revision.md`, que es genera amb `scripts/table_b_review.py`.
7. **Classificador:** `muscledecode/knowledge/classifier.py` puntua cada malaltia amb contrastos relatius dins del pacient. Abans aplica dos filtres: si menys de 2 músculs de la cuixa superen el rang sa, no busca cap patró; i amb menys de 10 músculs diferents valorats, s'absté.
8. **Informe:** `muscledecode/report/` genera l'informe estructurat i narratiu (ca/es/en) amb plantilles deterministes, sense LLM.
9. **Seguretat:** `muscledecode/security/guard.py` bloqueja en temps d'execució les escriptures a disc i la xarxa. Els tests inclouen un test de «no escriptura» i un de «sense xarxa».

## 2. Com s'executa

```bash
# entorn (Python 3.10, CPU)
python -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
# pesos a models/ (veure models/README.md): MuscleMap a models/musclemap/, UNet a models/unet2d_v1/best.pt (via interna)
.venv/bin/python -m muscledecode.cli weights        # quins pesos troba
.venv/bin/python -m pytest -q                       # 55 tests

# casos reals (els executa l'equip; només es comparteix el bloc agregat)
.venv/bin/python -m muscledecode.cli evaluate --dir docs/casos --summary-only
.venv/bin/python -m muscledecode.cli evaluate --dir docs/casos --only SANOS --summary-only
.venv/bin/python -m muscledecode.cli diagnose --dir docs/casos --only sma --show   # inspecció visual, res es guarda
```

Altres ordres del CLI:
- `inspect` i `structure`: comptes agregats de la carpeta.
- `diagnose --table/--json/--blind/--tta/--pca`: la Taula A, cega al diagnòstic.
- `classify`: classifica a partir de graus experts (CSV).
- `view`: visor de sèries.
- `run`: un tall sintètic.

Opcions de `evaluate` i `diagnose`: `--no-second` desactiva la segona opinió; `--only` limita l'execució a una o més carpetes.

Carpetes de casos: `docs/casos/<malaltia>/...`. Una carpeta anomenada `sanos`, `healthy` o `control` es tracta com a **controls sans**: allà el resultat correcte és «cap suggeriment», i es compten a part.

## 3. Validació (només dades públiques)

| Què | Dades | Resultat |
|---|---|---|
| Segmentació MuscleMap | Folkhälsan, 27 casos | Dice 0,83 |
| Segona opinió UNet2D | 14 casos de test (no vistos) | Dice 0,836 (MuscleMap 0,816); on els models no coincideixen, error de greix vs Dixon 0,144 contra 0,094 |
| Greix T1 contra Dixon | Huashan, 61 pacients, 1.340 músculs | R² 0,76 entre pacients, **0,62 dins del pacient**; pendent 0,68 |
| Progressió de Becker | BMD, 4 estadis | Fracció grassa 0,04 → 0,55 |
| Patró LMNA i DMD | Myo-Guide, 976 pacients amb graus experts | Meitat de test: DMD 88 % primera, LMNA 94 % top-3 |
| LMNA extern | Lin 2018, 22 perfils | 56 % primera, 72 % top-3 |
| TTN en T1 | Pacients públics | TTN al top-3 en 58–88 % dels pacients amb TTN, contra 3–5 % dels altres |
| Filtre «sense patró» | 17 adults sans | 17/17 sense suggeriment |
| Contrast greix/múscul | 88 subjectes en T1 | Tots ≥ 1,81 (mediana 3,24): la regla de 1,8 no n'exclou cap |

**Alternatives provades que no van millorar** les regles: distància apresa, prototips empírics, normalitzacions, línia base sana per múscul, classificadors apresos amb 88 subjectes (66 % amb 6 classes) i STIR com a mesura de greix. Ho detalla el `REPRODUCIBILITY.md`.

## 4. Resultats amb els casos del hackathon (agregats)

**Malalts:** 9 pacients, un per malaltia. La carpeta de SEPN1 és buida.

| | Valor | Atzar |
|---|---|---|
| Casos amb suggeriment | 5/9 | — |
| La malaltia correcta surt primera (dels 5) | 20 % | 10 % |
| La malaltia correcta és al top-3 (dels 5) | 60 % (IC 95 % aprox. 15–95 %) | 30 % |

D'on venen les 4 abstencions:
- **2 per massa pocs músculs valorables**, sobretot perquè les sèries tenen supressió greix.
- **2 aturades pel filtre de rang sa**, és a dir, afectació lleu.

**Nens sans** (2 nens; 3 estudis, 1 dels quals sense extremitats inferiors):
- **Primera execució:** 1 correcte i **1 falsa alarma**. Hi coincidien tres problemes d'imatge: imatge ampliada, cuixa a la vora del camp, i greix poc més brillant que el múscul (el greix infantil té més aigua).
- **Correcció**, basada en un principi i no ajustada al cas: si el contrast greix/múscul és < 1,8, la regió passa a «unable to assess». Una variació del 10 % en la brillantor del múscul es converteix en un error de 0,1/(contrast − 1) en la fracció grassa. A més, s'hi afegeix la segona opinió.
- **Després de la correcció:** 2 de 2 sense suggeriment, tots dos amb una valoració completa. **No és una prova independent:** és el cas que va motivar la correcció. És l'«error explicat» per a la demo.

## 5. Pendent, per prioritat

1. **Tornar a executar els 9 casos de malaltia** amb el contrast i la segona opinió, i comprovar que no empitjorin. La línia «for low fat/muscle contrast in N» hauria de donar 0 a la cuixa.
2. **Saber quina correcció arregla la falsa alarma:** `evaluate --only SANOS --summary-only --no-second`.
3. **Mentors:**
   - Avisar del possible text incrustat en una imatge d'un nen sa.
   - Confirmar l'entorn aprovat per a la demo (portàtil o MN5).
   - Comunicar que les capçaleres DICOM conserven la data de naixement, l'edat, el sexe i el pes.
   - Preguntar si falten dades de SEPN1.
   - Preguntar si tenen més RM de nens sans.
4. **Revisió de la Taula B pel ponent** (`docs_public/TABLA_B_revision.md`). Els perfils de LAMA2, LMNA i TK2 són massa genèrics: surten primers en un 17–22 % de pacients que no tenen aquestes malalties. Les correccions es fan al `patterns.yaml` i després es valida amb Myo-Guide, Lin i TTN.
5. **Presentació i demo:**
   - Guió de 5 minuts.
   - Imatges sintètiques: `scripts/demo_synthetic.py` i `docs_public/`.
   - L'error explicat: la falsa alarma del nen sa, amb la causa i la correcció.
6. **Neteja, després de la demo:**
   - Unir `structure` amb `inspect`.
   - Eliminar el suport del model només de cuixa.
   - Els scripts de `scripts/marenostrum/` escriuen NIfTI i màscares a disc. **Això no està permès amb casos reals:** cal passar-los al pipeline en memòria.

## 6. Notes per a qui continuï

- **Model UNet2D** (branca `scratch`, pesos a `models/unet2d_v1/` o `runs/unet2d_v1/`):
  - Les classes segueixen els números d'etiqueta del conjunt de dades: 1 SA, 2 RF, 3 VL, 4 VI, 5 VM, 6 AM, 7 GR, 8 BL, 9 ST, 10 SM, 11 BB. **No segueixen** l'ordre de `CLASS_NAMES` del notebook, així que els noms dels Dice per múscul que s'hi mostren estan intercanviats.
  - Aquí el checkpoint està descomprimit com a carpeta `runs/unet2d_v1/best/`. El codi accepta tant `best.pt` com la carpeta.
- **Límits coneguts:**
  - Les referències són d'adults (el filtre de rang sa i les àrees normals).
  - No hi ha graus experts dels casos del hackathon per validar la graduació.
  - Amb ≤ 8 músculs, les regles van a l'atzar.
  - 7 de les 10 malalties no tenen dades públiques per pacient: les seves regles només venen de la literatura.
- **Els canvis han de validar-se primer amb dades públiques.** Amb els casos del hackathon només es fa la prova final, que és agregada. Ajustar paràmetres per encertar aquests 9 casos invalidaria el resultat.
- **Commits:** missatges curts en anglès («Add …», «Fix …»), sense línies de coautoria.

## 7. Branca unificada `tabla-a-unificada` (main + predictor-qc)

Tot el que hi havia a `predictor-qc` es manté igual (segona opinió, regla de contrast, controls sans,
documentació). S'hi afegeix:

- **Una sola manera d'obtenir la Taula A**: `diagnose` accepta els casos com a DICOM (`--dir`, segmentats
  aquí) o com a resultats de `mm_segment` de MareNostrum (`--nifti` + `--dseg`). Les dues fonts passen per la
  mateixa anàlisi (`case.analyse_regions`): selecció de sèrie, supressió greix, contrast < 1,8, segona opinió
  i Taula A. `evaluate` també accepta les dues fonts.
- Amb `--blind`, cada cas té el seu identificador (C001, C002…) i la clau és per cas, no per carpeta.
- `--out docs/<fitxer>.txt` desa el que surt per pantalla, només dins de `docs/`.
- `--tta` ja funciona (abans faltava el codi de la rotació).
- Pesos en un sol lloc, `models/` (`models/README.md`), i l'ordre `weights` per comprovar-los.
- MareNostrum: `scripts/marenostrum/README.md`, amb 4 passos, inclosa la Taula A en GPU (`table_a.slurm`).

