# Presupuesto de memoria DeepSeek-V4.1-Flash-1214 `UD-IQ1_S` en Ares (Fase 2)

Máquina objetivo: RTX 2080 Ti **22 GiB** (sm_75), 62.7 GiB RAM total, NVMe. Fecha: 2026-12-22 21:13 CET.
Estado de la máquina al calcular: carga `72.14 95.57 59.38`; `nvidia-smi` 22528 MiB totales / 20435 MiB libres; `free` 67.3e9 B totales, 55.6e9 disponibles; `/` 194 GiB libres.
No se tocó código del repo ni se hizo commit. No se envió señal a ningún proceso (el PID 2943796 ya no estaba en ejecución al terminar; el log de descarga muestra un error de xet/Hugging Face a las 21:12 y desaparición del `.incomplete` grande del shard 5). Los tamaños del shard 5 salen de su cabecera capturada antes en `/tmp/ds4-mapping-report.md` y en el resumen de `/tmp/ds4_full_check.py`; el resto de tamaños sale de las cabeceras reales de los shards 00001–00004.

Fuentes de datos: cabeceras GGUF reales en `/home/iris/models/deepseek-v4.1-flash-1214/UD-IQ1_S/` y `.cache/huggingface/download/UD-IQ1_S/`; `/tmp/ds4-mapping-report.md`; `/tmp/ds4_full_check.py`; `NOTES-ds4.md`; `deepseek-plan.md` (Fase 2); `docs/user/options.md`; `docs/dev/architecture/host-memory.md`, `flash-next.md`, `sequence-state.md`; constantes de Ares en `crates/core/src/ggml_type.rs`, `crates/cuda/src/attention.rs`, `crates/cuda/src/q4.rs`, `crates/cuda/src/experts.rs`, `crates/runtime/src/expert_store/mod.rs`, `crates/server/src/plan.rs`, `crates/model/src/mixture/{part/frame.rs,options.rs,runtime/plan.rs}`. Los cálculos reproducibles están en `/tmp/ds4_budget_calc.py`, `/tmp/ds4_budget_numbers.py` y `/tmp/ds4_budget_summary.json`.

Unidades: **GiB = 2^30**, MiB = 2^20; cuando se dice GB es 10^9. `--ram 50G` se toma como 50 GiB = 53,687,091,200 B. VRAM útil = 21 GiB = 22,548,578,304 B (22 GiB menos 1 GiB de reserva).

---

## 1. Tamaños reales del GGUF (1043 tensores, 5 shards)

| Concepto | Bytes | GiB | GB |
|---|---:|---:|---:|
| Datos de los 1043 tensores | 232,973,760,224 | 216.9737 | 232.974 |
| Ficheros completos (5 shards) | 232,979,612,925 | 216.9792 | 232.980 |
| Expertos enrutados (40 capas × 384) | 115,228,016,640 | 107.3145 | 115.228 |
| Tabla Engram `per_layer_token_embd.weight` (IQ4_NL) | 110,595,290,400 | 103.0000 | 110.595 |
| **Pesos densos** (todo menos expertos enrutados y tabla Engram) | **7,150,453,184** | **6.6594** | **7.150** |
| Pesos densos sin `token_embd` (p. ej. si va mapeado en host) | 6,607,477,184 | 6.1537 | 6.607 |

La tabla Engram es 768,022,850 filas × 256 valores IQ4_NL: 256/32 × 18 B = **144 B/fila**; 768,022,850 × 144 = 110,595,290,400 B (103.0 GiB). **No cabe ni en VRAM (21 GiB) ni en RAM (62.7 GiB) completa**: vive en SSD y se leen filas.

### 1.1 Desglose de pesos densos (VRAM)

| Bloque | Bytes | MiB | GiB | Notas |
|---|---:|---:|---:|---|
| Atención (`attn_*`, 40 capas; 360 tensores) | 3,937,079,296 | 3,754.69 | 3.6667 | Q6_K en 27 capas, Q5_K en 13; `q_b` y `output_b` son 1.304 GB cada uno en total |
| Expertos compartidos (`ffn_*_shexp`) | 1,272,637,440 | 1,213.68 | 1.1852 | Q6_K ×27 capas, Q8_0 ×13 |
| Router (`ffn_gate_inp` + `exp_probs_b*.bias`) | 314,695,680 | 300.12 | 0.2931 | F32; 7.86 MB/capa |
| Proyecciones Engram (`engram_kv` ×2 + `engram_gate` ×2) | 258,211,840 | 246.25 | 0.2405 | `engram_kv` Q6_K [6144,25600] en capas 1 y 14 |
| Hiper-conexiones (`hc_*`) | 157,295,040 | 150.01 | 0.1465 | F32 |
| Indexer (8 capas q_b/proj + 4 capas k/k_norm) | 87,033,856 | 83.00 | 0.0811 | BF16 salvo `k_norm` F32 |
| Compresores (`attn_compressor_*`, capas 2,8,14,20) | 36,708,352 | 35.01 | 0.0342 | BF16 |
| `ffn_norm` | 819,200 | 0.78 | 0.0008 | F32 |
| `token_embd.weight` Q6_K [5120,129280] | 542,976,000 | 517.82 | 0.5057 | En mezcla Ares se lee mapeado del fichero en host; solo se fijan filas del paso (`4200 B/fila`: 1.05 MiB a 256 filas, 34.4 MB a 8192) |
| Cabeza salida `output.weight` Q6_K [129280,5120] | 542,976,000 | 517.82 | 0.5057 | **Cabe de sobra en VRAM**; conviene dejarla en VRAM (se usa cada token; moverla a RAM costaría ~518 MiB por token por PCIe) |
| `output_norm.weight` | 20,480 | 0.02 | 0.0000 | F32 |
| **Total denso** | **7,150,453,184** | **6,819.20** | **6.6594** | media 151.6 MB/capa sin cabeza/embedding |

---

## 2. K/V comprimida, ventana e indexer (supuestos Ares)

### 2.1 Geometría y formatos

- Página Ares = **128 celdas** (`ENTRY_CELLS=128`, `crates/cuda/src/attention.rs:145`). Una celda es un latente comprimido K/V de **512 dimensiones** (`head_count_kv=1`, `key_length=value_length=512`).
- `q8` de Ares: 34 B por grupo de 32 valores (8.5 bits/valor) → fila K o V de 512 = 16×34 = **544 B**; celda con K y V separados = **1,088 B**; página de 128 celdas = 128×1,088 = **139,264 B (136 KiB)** (`converted_entry_bytes`, `crates/cuda/src/attention.rs:240-257`).
- Alternativas por celda/página (misma geometría, sin contar medias/exactos de q7–q4): `f16` 2,048 B/celda (256 KiB/página); `q7` 960 B (120 KiB); `q6` 832 B (104 KiB); `q5` 704 B (88 KiB); `q4` 576 B (72 KiB). Con `q7`–`q4` Ares añade la media del tile (2×512×2 = 2,048 B por cabeza y tile) y celdas exactas de política, no incluidas aquí.
- **Ojo K=V:** la referencia de DeepSeek usa el mismo vector `kv` de 512 como clave y valor (`reference/mod.rs:742-792`). Ares lo modela como K y V separados en `CacheGeometry` (conservador: 1,088 B/celda). Si se aliasa el mismo vector para K y V, el estado K/V se reduce a la mitad (544 B/celda, 68 KiB/página); **no se asume en el presupuesto principal**.
- Claves del indexer: **128 dims por celda comprimida**. Ares sirve `KeyFormat::F16` (`crates/server/src/plan.rs:1099-1107`): 256 B/celda; página de 128 celdas = **32,768 B (32 KiB)** por capa fuente. Alternativa F32 = 512 B/celda (64 KiB/página). Las claves viven en VRAM por la regla de atención dispersa de Ares.
- Solo son fuente de K/V e indexer las capas `2, 8, 14` (ratio 2) y `20` (ratio 1) (`kv_source_layers=[2,8,14,20]`; `indexer.attn_k/k_norm` solo ahí). Las capas 3–7, 9–13, 15–19 y 21–39 leen el estado de su fuente; 24/28/32/36 calculan queries pero miran las claves de 20. Las capas 0 y 1 tienen ratio 0 (solo ventana). Por eso hay **4 estados comprimidos**, no 40.

### 2.2 Bytes exactos por capa fuente

| Capa fuente / ratio | Celdas a 64K | Páginas 64K | K/V q8 64K | Claves f16 64K | Total 64K | Celdas/páginas a 128K | K/V q8 128K | Claves f16 128K | Total 128K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 (ratio 2, sirve 2–7) | 32,768 | 256 | 34.00 MiB (35,651,584 B) | 8.00 MiB | 42.00 MiB | 65,536 / 512 | 68.00 MiB | 16.00 MiB | 84.00 MiB |
| 8 (ratio 2, sirve 8–13) | 32,768 | 256 | 34.00 MiB | 8.00 MiB | 42.00 MiB | 65,536 / 512 | 68.00 MiB | 16.00 MiB | 84.00 MiB |
| 14 (ratio 2, sirve 14–19) | 32,768 | 256 | 34.00 MiB | 8.00 MiB | 42.00 MiB | 65,536 / 512 | 68.00 MiB | 16.00 MiB | 84.00 MiB |
| 20 (ratio 1, sirve 20–39) | 65,536 | 512 | 68.00 MiB (71,303,168 B) | 16.00 MiB | 84.00 MiB | 131,072 / 1,024 | 136.00 MiB | 32.00 MiB | 168.00 MiB |
| **Total** | **163,840** | **1,280** | **170.00 MiB (178,257,920 B / 0.166 GiB)** | **40.00 MiB** | **210.00 MiB** | **327,680 / 2,560** | **340.00 MiB (356,515,840 B / 0.332 GiB)** | **80.00 MiB** | **420.00 MiB** |

Por token original (constante con la profundidad):
- capa fuente ratio 2: **544 B/token K/V** + **128 B/token claves** = 672 B/token (con K=V aliasado: 272 + 128 = 400 B/token);
- capa fuente ratio 1: **1,088 B/token K/V** + **256 B/token claves** = 1,344 B/token (aliasado: 544 + 256 = 800 B/token);
- suma de las 4 fuentes: **2,720 B/token K/V + 640 B/token claves = 3,360 B/token** (3.28 KiB/token); 64K → 210 MiB; 128K → 420 MiB; a 1M (contexto propio del GGUF) → ~3.28 GiB.
- Capas no fuente: **0 B adicionales** de K/V comprimida (comparten la fuente). Las 40 capas sí mantienen su estado de ventana.
- Claves en F32 duplican la columna de claves: 80 MiB a 64K, 160 MiB a 128K.
- Redondeo por secuencia: cada secuencia con cola parcial desperdicia hasta una página por fuente; con 4 secuencias el extra máximo es pequeño (4×4×136 KiB K/V + 4×4×32 KiB claves ≈ 2.6 MiB), no cambia el gate.

### 2.3 Ventana de 128 tokens (40 capas, por slot de secuencia)

Cada capa guarda sus K/V crudos de los 128 tokens más nuevos (la ventana no depende de la profundidad). Con K y V separados `q8` (conservador; 1,088 B/celda):
- por capa y slot: 128 × 1,088 = **139,264 B (136 KiB)**;
- 40 capas × 1 slot: **5,570,560 B = 5.3125 MiB**;
- con `--parallel 4` (defecto de Ares): 4 × 5.3125 = **21.25 MiB** (22,282,240 B).

Variantes: si K=V se guarda una vez (q8) → 68 KiB/capa/slot, **2.656 MiB/slot**, 10.625 MiB para 4 slots; en `f16` separado → 10 MiB/slot, 40 MiB para 4; `f16` con K=V aliasado → 5 MiB/slot, 20 MiB para 4. Si la ventana se implementa como *ring* de Ares con `max_rows` filas, añade `ceil(max_rows/128)` páginas de 136 KiB por capa/slot (a 256 filas: ~64 MiB para 4 slots; a 512: ~106 MiB). Sigue siendo pequeño frente al gate.

### 2.4 Scratch de prefill y buffer de scores del indexer

- Buffer de scores del indexer (`SCORE_ROWS=256`, 4 B por bloque de 1 celda comprimida): a 64K la fuente 20 tiene 65,536 bloques → 256 KiB por fila; buffer de 256 filas = **64 MiB**; a 128K = **128 MiB**. A 1M serían 1 GiB y conviene revisar `SELECT_MAX_BLOCKS` (2^21 = 2,097,152 bloques; 1,048,576 celdas cabe con `block=1`).
- Estimación del scratch de Frame de Ares con esta geometría (`n_embd=5120`, 4 streams, 64 cabezas de 512, 1 KV head, q_per_kv=64, indexer 32×128 top_k=512 block=1, 384 expertos top_k=6, `q8` sin medias, 68 SM, `--parallel 4`, 1M? no: 64K):
  - 256 filas: **~660 MiB (0.645 GiB)**, incluidos 185 MiB de estados de atención y 64 MiB de scores;
  - 512 filas: **~1.11 GiB**;
  - 1024 filas: **~2.03 GiB**;
  - 8 filas (decode): ~138 MiB (sobre todo estados de atención; el stage de embedding de 256 filas es ~1 MiB y a 8192 filas ~34 MiB).
- Ares elige las filas del paso propio con `room = min(memoria_device/32, max_buffer)` (`crates/model/src/mixture/runtime/plan.rs:60-88`): con 21 GiB, `room ≈ 0.656 GiB`, lo que encaja con ~256 filas (0.645 GiB); los prefill anchos pueden ir en *pass* por capas con scratch prestado por los slots de expertos y devuelto. **Presupuesto: reservar 1 GiB de scratch** (sensibilidad: probado con 2 GiB; el gate también pasa).

---

## 3. VRAM: presupuesto y Gate 2

VRAM útil: **21.000 GiB** (22 GiB − 1 GiB reserva).

| Caso (todo en GiB) | Densos | K/V q8 | Claves f16 | Ventana 4 slots | Scratch | Total VRAM | Libre para expertos | ¿≥6 GiB? | Slots expertos aprox. |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **Gate 2 literal, 64K, peor caso** (`token_embd` en VRAM, scratch 1 GiB) | 6.659 | 0.166 | 0.039 | 0.021 | 1.000 | **7.885** | **13.115** | **SÍ** (+7.115) | **1,877** |
| **Gate 2 literal, 64K, colocación mezcla Ares** (`token_embd` mapeado en host) | 6.154 | 0.166 | 0.039 | 0.021 | 1.000 | **7.380** | **13.620** | **SÍ** (+7.620) | **1,949** |
| Gate 2 literal, 128K, peor caso | 6.659 | 0.332 | 0.078 | 0.021 | 1.000 | **8.090** | **12.910** | **SÍ** (+6.910) | **1,848** |
| Gate 2 literal, 128K, colocación Ares | 6.154 | 0.332 | 0.078 | 0.021 | 1.000 | **7.585** | **13.415** | **SÍ** (+7.415) | **1,920** |
| **Regla real Ares sparse, 64K**: claves en VRAM + near pages (1 página a todas) + K/V far en RAM | 6.154 | 0.0001–0.166 | 0.039 | 0.021 | 1.000 | **7.214–7.380** | **13.620–13.786** | **SÍ** | **1,950–1,973** |
| Regla real Ares sparse, 128K, solo página 0 near | 6.154 | 0.0001 | 0.078 | 0.021 | 1.000 | **7.254** | **13.746** | **SÍ** | **1,965** |

Slots aproximados = libre / tamaño medio de slot experto (`7,501,824 B = 7.154 MiB`; ver §4). Con scratch de 2 GiB, los peores casos aún dejan 11.91 GiB (128K) y 12.12 GiB (64K) libres para expertos: **también pasan**.

Regla de Ares para atención dispersa (`docs/dev/architecture/flash-next.md`, "The plan: context, K and V, RAM"; `docs/user/options.md`, `--context`): las claves del indexer de todas las páginas se quedan en VRAM; K y V de las páginas más allá de las `near` (medidas al cargar por valor/byte, página 0 siempre near) van a RAM y la atención lee solo las celdas elegidas. Aquí K/V far a 64K son solo 170 MiB en RAM, y a 128K 340 MiB; el resto de VRAM queda para expertos. En la práctica el gate literal es más restrictivo que el camino Ares y **aun así pasa con ~13 GiB de margen**.

### Veredicto Gate 2

**CUMPLE, sin necesidad de escalar por memoria.** Las partes densas + K/V de 64K + claves + ventana + 1–2 GiB de scratch ocupan **7.38–8.89 GiB** de 21 GiB útiles según el supuesto, dejando **12.1–13.8 GiB** para slots de expertos, muy por encima de los **6 GiB** exigidos. A 128K el resultado también cumple (7.59–9.09 GiB, libres 11.9–13.4 GiB). La cabeza Q6_K (518 MiB) cabe y debe quedarse en VRAM; la tabla Engram (103 GiB) nunca va entera a VRAM ni a RAM.

---

## 4. Expertos enrutados: bytes por experto y slots

Tipos reales por capa (varían; no asumir un tipo único):
- **20 capas** (0–19): gate IQ1_S, up IQ1_S, down IQ1_S.
- **14 capas** (20–29 y 35–38): gate IQ1_S, up IQ1_S, down IQ2_XXS.
- **6 capas** (30–34 y 39): gate IQ2_XXS, up IQ2_XXS, down IQ2_XXS.

Bloques ggml (`crates/core/src/ggml_type.rs`): IQ1_S 50 B/256 valores; IQ2_XXS 66 B/256; Q6_K 210 B/256; IQ4_NL 18 B/32.

| Combinación (capas) | Nº capas | Bytes/experto | MiB/experto | Bytes/capa (384 expertos) | Total combinación |
|---|---:|---:|---:|---:|---:|
| IQ1_S / IQ1_S / IQ1_S (0–19) | 20 | 6,912,000 B | 6.592 | 2,654,208,000 B (2.472 GiB) | 53,084,160,000 B (49.44 GiB) |
| IQ1_S / IQ1_S / IQ2_XXS (20–29,35–38) | 14 | 7,649,280 B | 7.295 | 2,937,323,520 B (2.735 GiB) | 41,122,529,280 B (38.30 GiB) |
| IQ2_XXS / IQ2_XXS / IQ2_XXS (30–34,39) | 6 | 9,123,840 B | 8.701 | 3,503,554,560 B (3.263 GiB) | 21,021,327,360 B (19.58 GiB) |
| **Media ponderada** | 40 | **7,501,824 B** | **7.154** | 2,880,700,416 B (2.683 GiB) | **115,228,016,640 B (107.31 GiB)** |

- **Slot en VRAM** (`ExpertShape::slot_bytes`, `crates/cuda/src/experts.rs:263-300`): exactamente los bytes del experto alineados a 16 B; coinciden con la tabla (6,912,000 / 7,649,280 / 9,123,840 B).
- **Slot en RAM** (`ram_matrix_bytes`, `crates/runtime/src/expert_store/mod.rs:779`): cada matriz se lleva a bloques de lectura directa (4096 B en esta NVMe; bloque 512 B solo cambia la media <0.2 %) + un bloque. Con bloque 4096: 6,930,432 B (6.609 MiB), 7,667,712 B (7.312 MiB), 9,142,272 B (8.719 MiB); media ponderada **7,520,256 B (7.172 MiB)**. La página de cada pieza redondea como mucho unos KiB más.
- **Suelo de VRAM** con CPU sirviendo fallos (`StoreConfig::vram_floor` con `cpu_serves=true`): 6 slots/capa ×40 = 240 slots = **1,800,437,760 B (1.677 GiB)**; muy por debajo de los 13.1–13.8 GiB libres.
- **Suelo de RAM** (`Layout::ram_floor`): staging 2×11×9.142 MB ≈ 191.8 MiB + 2 rondas de un slot por capa (2×286.9 MiB) = **802,750,464 B (765.6 MiB / 0.748 GiB)**.
- Total de expertos = 40×384 = **15,360**.

### Slots según presupuesto (aproximados; el store reparte por calor y respeta suelos)

| Presupuesto | Bytes | Slots (media 7.502 MB VRAM / 7.520 MB RAM) | % de 15,360 | Media/capa |
|---|---:|---:|---:|---:|
| VRAM 6 GiB (mínimo Gate 2) | 6.000 GiB | **859** | 5.6 % | 21.5 |
| VRAM 13.115 GiB (caso peor con 1 GiB scratch) | 13.115 GiB | **1,877** | 12.2 % | 46.9 |
| VRAM 13.620 GiB (Ares, `token_embd` en host) | 13.620 GiB | **1,949** | 12.7 % | 48.7 |
| RAM 46 GiB | 46.000 GiB | **6,568** | 42.8 % | 164.2 |
| RAM 44 GiB | 44.000 GiB | **6,282** | 40.9 % | 157.1 |
| RAM 42 GiB | 42.000 GiB | **5,997** | 39.0 % | 149.9 |
| RAM 40 GiB | 40.000 GiB | **5,711** | 37.2 % | 142.8 |

---

## 5. RAM (`--ram 50G`) y SSD

Regla de Ares (`docs/user/options.md` "Host memory"; `docs/dev/architecture/host-memory.md` "The users and their rank"): `--ram` es un solo límite para toda la memoria fijada en RAM (y se vigila la memoria libre de la máquina). Dentro de él, **K/V de secuencias en marcha = memoria requerida**, luego **tier de expertos en RAM = elástico máximo**, y **caché de prompt = último, cede primero**. `--ram 50G` = 50 GiB = 53,687,091,200 B.

### 5.1 Desglose propuesto con `--ram 50G`

| Uso en RAM | 64K | 128K | Notas |
|---|---:|---:|---|
| K/V comprimida far (fuera de near pages en VRAM) | 0.166 GiB (170 MiB) | 0.332 GiB (340 MiB) | Requerida; claves indexer siguen en VRAM (40/80 MiB) |
| Ventana/estado por slot | ~0.021 GiB (4 slots) | ~0.021 GiB | En VRAM normalmente; marginal |
| Caché de filas de Engram (`row_cache`) | 1–4 GiB (elegir) | 1–4 GiB | Ver §5.2; defecto Ares 16 MiB es demasiado poco aquí |
| Buffers de paso/lectura/gather + stage de embedding | ~1.0–1.5 GiB (estimado) | ~1.0–1.5 GiB | A refinar cuando exista Frame DeepSeek; incluye `RowReader` (ventana 16 MiB + buffers) y gathers |
| Suelo de caché de prompt | ~0.05–0.2 GiB | ~0.05–0.2 GiB | Dos checkpoints (ventana ~5.3 MiB/slot) + páginas en tránsito con `--cache` |
| **Tier de expertos en RAM (resto)** | **~46 GiB (≈6,570 slots)** | **~46 GiB (≈6,570 slots)** | Con caché filas 2 GiB y buffers 1.5 GiB; si se dejan 4 GiB para caché de prompt, tier ≈42.2 GiB (≈6,020 slots) |

Observación de rango de Ares: el tier de expertos *quiere* más de 46 GiB (15,360 expertos, de los que VRAM solo cubre ~1,900), así que con la regla actual se queda todo lo sobrante y la **caché de prompt en RAM solo conserva su suelo** salvo que se limite el tier o se use `--cache` en SSD. No es un fallo del gate de RAM (sobra mucha RAM: 50 GiB > ~1.7 GiB requeridos + K/V), pero conviene decidirlo en Fase 4/5: p. ej. dejar ~42 GiB de tier (~6,000 slots) y ~4 GiB de caché de prompt en RAM, o asumir que el historial vive en NVMe con `--cache`.

### 5.2 Tabla Engram: filas, caché y coste por token

- Tabla total: **110,595,290,400 B = 103.0 GiB** (capa 1: 384,006,168 filas ×144 = 55.297 GB / 51.50 GiB; capa 14: 384,016,682 filas ×144 = 55.298 GB / 51.50 GiB). **Solo en SSD**, nunca completa en VRAM/RAM.
- Por token: 2 capas × ((4−1)×8) = **48 filas/token** ×144 B = **6,912 B/token** crudos (6.75 KiB); decodificados a f32 48×256×4 = 49,152 B/token.
- Caché de filas (bytes de tabla en RAM):
  - 16 MiB (defecto `ModelOptions::row_cache`, `crates/model/src/mixture/options.rs:177`): 116,508 filas ≈ 2,427 eventos-token (~5 % de un 64K).
  - 1 GiB: 7,456,540 filas ≈ 155,345 eventos-token; también contiene todas las filas distintas de un 64K si no se repiten (3,145,728 filas = 432 MiB) con 2.3× de margen.
  - 2 GiB: 14,913,080 filas ≈ 310,689 eventos-token; contiene las filas distintas de un 128K (6,291,456 filas = 864 MiB).
  - 4 GiB: 29,826,161 filas ≈ 621,378 eventos-token; cubre ~256K distintas (1.69 GiB) o muchos n-gramas repetidos.
- Para 64K/128K, **1–2 GiB de caché de filas** es un buen punto de partida; 4 GiB si se quiere cubrir 256K o reutilización fuerte. El resto de filas se lee del NVMe por bloques (cada fila de 144 B puede costar hasta un bloque O_DIRECT de 4 KiB si falla caché; 48 filas/token = hasta ~192 KiB/token en frío), lo que hace importante el acierto de esta caché.

### 5.3 Caché de prompt (estado por conversación)

Un estado de conversación DeepSeek = K/V comprimida + claves indexer + ventana + grupos parciales de compresor + últimos tokens para Engram (~3 tokens ×4 B por slot, despreciable):
- 64K: **210 MiB** (170 MiB K/V + 40 MiB claves f16); 1 GiB ≈ 4.9 conversaciones 64K; 4 GiB ≈ 19.5; 8 GiB ≈ 39.
- 128K: **420 MiB**; 1 GiB ≈ 2.4; 4 GiB ≈ 9.8; 8 GiB ≈ 19.5.
- Si solo se guardan páginas K/V sin claves (claves siempre en VRAM): 170/340 MiB.

### 5.4 SSD (tier que no cabe en VRAM+RAM)

| Escenario | Slots VRAM | Slots RAM | Total residente (VRAM+RAM) | Resto expertos en SSD | Tabla Engram en SSD |
|---|---:|---:|---:|---:|---:|
| Mínimo Gate 2 (6 GiB VRAM) + tier 46 GiB | 859 | 6,568 | 7,427 (48.4 %) | **59.51 GB (55.43 GiB)** (51.6 %) | 110.60 GB (103.00 GiB) |
| Ares real (13.115 GiB VRAM) + tier 46 GiB | 1,877 | 6,568 | 8,445 (55.0 %) | **51.87 GB (48.31 GiB)** (45.0 %) | 110.60 GB (103.00 GiB) |
| Ares real (13.62 GiB VRAM) + tier 42.33 GiB | 1,949 | 6,044 | 7,993 (52.0 %) | **55.26 GB (51.47 GiB)** (48.0 %) | 110.60 GB (103.00 GiB) |
| Mínimo Gate 2 + tier 42.33 GiB | 859 | 6,044 | 6,903 (44.9 %) | **63.45 GB (59.09 GiB)** (55.1 %) | 110.60 GB (103.00 GiB) |

El modelo completo ocupa 216.98 GiB (232.98 GB) en NVMe; el resto de expertos (~45–55 %) se lee bajo demanda del fichero, y la tabla Engram (103 GiB) se sirve siempre por filas desde SSD (salvo aciertos de la caché en RAM). En total, el tráfico de tier SSD cubre aproximadamente el resto de expertos (~52–59 GB) más la tabla Engram (110.6 GB) a través del lector de filas; los pesos densos y la cabeza se cargan una vez en VRAM.

---

## 6. Resumen ejecutivo y riesgos/decisiones

1. **Gate 2: PASA con holgura.** Peor caso literal (denso con embedding en VRAM + K/V q8 de 64K + claves f16 + ventana 4 slots + 1 GiB scratch) = **7.885 GiB de 21 GiB útiles**, libres **13.115 GiB** para expertos (≥6 GiB). Con 2 GiB scratch sigue pasando (12.115 GiB libres). A 128K: 8.090 GiB con 1 GiB scratch, libres 12.910 GiB. No hay que escalar por VRAM/RAM.
2. **Densos reales = 6.659 GiB** (6.154 GiB sin `token_embd` si se mapea en host como hace la mezcla de Ares). Cabeza Q6_K = **517.8 MiB**: cabe y debe quedarse en VRAM, no en RAM.
3. **K/V comprimida es pequeña**: estado solo en 4 capas fuente; 210 MiB a 64K y 420 MiB a 128K (K/V + claves), 3,360 B/token. Ares sparse mantiene solo claves (40/80 MiB) y near pages en VRAM; K/V far en RAM (170/340 MiB).
4. **Cuello de botella real = expertos y Engram en SSD**, no el gate: con `--ram 50G`, ~1.9–2.0k slots en VRAM y ~6.0–6.6k en RAM cubren ~50–55 % de los 15,360 expertos; el ~45–50 % restante (~52–59 GB) y la tabla Engram (103 GiB) viven en NVMe. El tier de RAM es hambriento y por la regla de rangos de `host-memory.md` deja a la caché de prompt en RAM en su suelo si no se limita el tier o se usa `--cache`.
5. **Engram**: 144 B/fila, 48 filas/token (6,912 B/token crudos); caché de filas de 1–2 GiB cubre las filas distintas de 64K/128K; el defecto de 16 MiB solo guarda ~2.4K tokens de filas y es insuficiente para este modelo.
6. **Supuestos a confirmar en Fase 3/4**: `block=1` en `IndexerShape` (claves por celda comprimida, no por bloque muestreado); página de 128 celdas comprimidas por capa fuente; `q8` K/V con K y V separados (si se aliasa K=V se ahorra la mitad de K/V); ventana sin ring adicional o con `max_rows≈256` (+~64 MiB para 4 slots); scratch real cuando exista el Frame DeepSeek (aquí 0.645 GiB a 256 filas, 1.108 GiB a 512, 2.034 GiB a 1024). DSpark/MTP y prompt-cache SSD no están incluidos en los pesos (fuera de alcance de la Fase 2).
