# Tabla A: qué contiene

Una fila por **caso × músculo × lado**. Se genera **sin conocer el diagnóstico**.

## Identificación

| Columna | Qué es |
|---|---|
| `case_id` | Código del paciente (seudónimo, p. ej. `C001`). No revela quién es ni la enfermedad |
| `muscle` | Uno de los 13 músculos del muslo (ver abajo) |
| `side` | `R` derecho / `L` izquierdo |

## Infiltración (grasa)

| Columna | Qué es |
|---|---|
| `ff` | **Fracción grasa** estimada (*fat fraction*): 0 = sin grasa, 1 = todo grasa |
| `grade` | **Grado de Mercuri** 0–4: 0 normal · 1 trazas · 2 < 30 % · 3 30–60 % · 4 > 60 % |
| `distribution` | Dónde está la grasa: `rim` (en el borde), `core` (en el centro) o `diffuse` (repartida) |

## Tamaño

| Columna | Qué es |
|---|---|
| `csa_mm2` | **Área de la sección** del músculo (*cross-sectional area*), en mm² |
| `csa_rel` | Ese área dividida por el área de todos los músculos del muslo. Permite comparar niños de distinto tamaño |

## Asimetría

| Columna | Qué es |
|---|---|
| `asym_ff` | Grasa del lado derecho − grasa del lado izquierdo |
| `asym_csa` | Diferencia de tamaño entre el lado derecho y el izquierdo, en proporción |

## Afectación relativa

| Columna | Qué es |
|---|---|
| `ff_rel` | Grasa del músculo comparada con la grasa típica (mediana) de los músculos de ese mismo paciente. Positivo = más afectado que el resto |
| `rank` | Posición del músculo dentro del paciente: 1 = el más afectado |

## Fiabilidad

| Columna | Qué es |
|---|---|
| `status` | `ok`, o por qué no se puede valorar: `not_found` (no encontrado), `too_small` (demasiado pequeño), `out_of_fov` (cortado por el borde de la imagen) o `low_conf` (poca confianza) |
| `confidence` | De 0 a 1: cuánto nos fiamos de la segmentación de ese músculo |

## Los 13 músculos

| Grupo | Músculos |
|---|---|
| Anteriores | **RF** recto femoral · **VL** vasto lateral · **VI** vasto intermedio · **VM** vasto medial · **SA** sartorio |
| Mediales | **GR** grácil · **AM** aductor mayor · **AL** aductor largo · **AB** aductor corto |
| Posteriores | **SM** semimembranoso · **ST** semitendinoso · **BL** bíceps femoral, cabeza larga · **BB** bíceps femoral, cabeza corta |

## Ejemplo de fila

| case_id | muscle | side | ff | grade | distribution | csa_mm2 | csa_rel | asym_ff | asym_csa | ff_rel | rank | status | confidence |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C001 | VL | R | 0.42 | 3 | rim | 1850 | 0.14 | 0.03 | 0.05 | +0.25 | 2 | ok | 0.91 |

*Valores inventados, solo para ilustrar el formato.*
