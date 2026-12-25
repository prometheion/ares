# NOTES-ds4

Worktree: `/home/iris/Documentos/ares-ds4` (branch `ds4/port` from `main` 10ca125)
Target dir: `/home/iris/Documentos/ares-ds4-target`

## Fase 0

### 0.1 Disco

- Estado 2026-12-22 20:15 CET: `df -h /` = 246 GB libres, en descenso por la descarga.
- **Gate 0.1 NO cumplido**: el plan pide ≥ 320 GB libres antes de empezar; la descarga
  real es `UD-IQ1_S` (5 shards, 232 979 612 925 B = 216.98 GiB / 232.98 GB) y la máquina
  tenía 290 GB libres al empezar. Después de la descarga quedarán ~50 GB.
- `UD-IQ1_S` no es el `UD-IQ2_XXS` que nombraba el plan; se trabaja con el archivo que
  se está descargando. Suma de shards: 232.98 GB.

### 0.2 Maya

- Clonado oficial en `/home/iris/src/project-maya`:
  `git log -1` = `58ad940 v1.2.16: bump VERSION, CHANGELOG, and document MAYA_Q4_GPU_PEER (#1712, #1710)`,
  commit completo `58ad9406b09306780e809c23f8ec70463f398b73`.
- `LICENSES.md` confirma MIT para `src/ds4/`, `src/core/`, `src/kernels/`, `tools/` y el
  resto salvo `src/qwen4moe/`, `tests/qwen4moe/`, `tools/qwen4/`, `docs/qwen4moe/`,
  `tools/qwen4moe_*.py`, `tools/test_qwen4moe_*.py` y `cmake/qwen4moe.cmake`, que son
  Project Maya Attribution License 1.0 (solo ideas, nunca código).

### 0.3 Descarga

- PID 2943796: `hf download unsloth/DeepSeek-V4.1-Flash-1214-GGUF --include UD-IQ1_S/*
  --local-dir /home/iris/models/deepseek-v4.1-flash-1214 --max-workers 4`.
- Shards: `00001` 5 782 365 B (solo metadatos, 0 tensores) + `00002` 49 120 285 760 B +
  `00003` 48 899 707 968 B + `00004` 24 358 546 240 B + `00005` 110 595 290 592 B
  (suma 232 979 612 925 B).
- `DSpark-MRE/DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.gguf` ya estaba (4 139 505 728 B).

### 0.4 Cabecera GGUF

`DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf`: GGUF v3, 0 tensores, 96 claves.
Arquitectura `deepseek41`; 40 capas; `embedding_length=5120`; 64 cabezas de 512 (1 KV
compartida); `rope.dimension_count=64`; `q_lora_rank=1280`; `o_groups=8`; `o_lora_rank=1024`;
`sliding_window=128`; 384 expertos, 6 usados, `ff=2304`, 1 compartido, escala 1.5,
`expert_gating_func=4`; `swiglu_clamp_exp` y `swiglu_clamp_shexp` = 40 × 10.0;
`indexer` 32 cabezas × 128, `top_k=512`, fuentes `[2,8,14,20,24,28,32,36]`,
`candidate_source_layer=20`, `top_k_blocks=2048`, `block_size=8`; K/V fuentes `[2,8,14,20]`;
`compress_ratios` = 43 valores (40 capas + 3 ceros de DSpark): `[0,0, 2×18 (2..19), 1×20 (20..39), 0,0,0]`;
`hyper_connection`: 4 streams, 20 iteraciones Sinkhorn, eps 1e-6; `encoding_length_out=20480`
(= 4 × 5120); `hash_layer_count=0`.
Engram (`ple.*` + `engram.*`): capas `[1,14]`, ngram 4, 8 cabezas por n-gram, fila 256,
`layer_multipliers` 8 valores, `head_offsets`/`head_vocab_sizes` 48 valores
(2 capas × 24 columnas), filas por capa `[384006168, 384016682]`, tabla total 768022850
filas; `engram.vocab_size=16000000`, `pad_token_id=2`, `compressed_vocab_size=99092`,
`token_map` 129280 valores (≥0, <99092).
DSpark: `block_size=5`, `noise_token_id=128799`, `target_layers=[37,38,39]`,
`markov_rank=256`, 128 expertos, 3 usados.
Tokenizer: `gpt2`, `pre=joyai-llm`, 129280 tokens, 127741 merges, chat template DSML incluida
en `tokenizer.chat_template`.

Tensores (1043 en los 4 shards con datos; metadatos leídos de las cabeceras parciales de
los `.incomplete`, sin esperar a que baje el cuerpo):
- `blk.N.*` convención llama.cpp; por capa: `attn_norm`, `attn_sinks` [64],
  `attn_q_a` Q6_K [5120→1280], `attn_q_a_norm` [1280], `attn_q_b` Q6_K [1280→32768],
  `attn_kv` Q6_K [5120→512], `attn_kv_a_norm` [512], `attn_output_a` Q6_K [4096→8192]
  (8 grupos de [4096→1024]), `attn_output_b` Q6_K [8192→5120];
  compresor solo en fuentes: `attn_compressor_kv` BF16 [5120→512] y `attn_compressor_norm`
  [512] en 2,8,14,20; `attn_compressor_gate` BF16 [5120→512] en 2,8,14;
  indexer en [2,8,14,20,24,28,32,36]: `indexer.attn_q_b` BF16 [1280→4096],
  `indexer.proj` BF16 [5120→32]; y en [2,8,14,20] también `indexer.attn_k` BF16 [512→128]
  e `indexer.k_norm` [128];
  `hc_attn_fn` F32 [20480→24], `hc_attn_base` [24], `hc_attn_scale` [3]; igual `hc_ffn_*`;
  `ffn_norm` [5120]; `ffn_gate_inp` F32 [5120→384]; `exp_probs_b.bias` F32 [384];
  `exp_probs_b_vl.bias` F32 [384]; `ffn_gate_shexp`/`ffn_up_shexp` Q6_K [5120→2304];
  `ffn_down_shexp` Q6_K [2304→5120]; `ffn_gate_exps`/`ffn_up_exps` IQ1_S [5120,2304,384];
  `ffn_down_exps` IQ1_S [2304,5120,384]; en capas Engram 1,14: `engram_gate` F32 [5120→4],
  `engram_kv` Q6_K [6144→25600].
- Global: `token_embd` Q6_K [5120→129280], `output_norm` F32 [5120], `output` Q6_K [5120→129280],
  `per_layer_token_embd` IQ4_NL [256, 768022850] (una tabla; capas concatenadas).

### 0.5 Oráculo

Entorno listo: `/home/iris/src/ds4-oracle-venv` (Python 3.14.10, torch 2.16.0+cpu,
numpy 2.5.5, tokenizers 1.0.0, gguf 0.19.0 desde `/home/iris/llama.cpp/gguf-py`).
Imports de `ref` y `ref_gguf` OK. Pendiente el gate (una capa sobre 8 tokens) hasta que
termine la descarga. Avisos de `ref_gguf.py` para `UD-IQ1_S`: `RefGguf.forward` solo
decodifica `embed.weight` BF16/Q8_0 y aquí es Q6_K; `RefGguf.engram` solo Q6_K/MXFP8 y
la tabla es IQ4_NL; el CLI pide `--dev cpu` y un wrapper para una sola capa.
Detalle en `/tmp/ds4-oracle-env.md`.

### Fase 1.3 Tokenizer

Implementado `joyai-llm` en `crates/tokenizer/src/pretok.rs` y probado contra
`llama-tokenize` b12752 y beellama-v0.5.0 con 28 frases (inglés, alemán, código, CJK,
control, DSML): 1354/1354 ids iguales; 216/216 comparaciones directas. Golden y test en
`crates/tokenizer/tests/joyai.rs` y `tests/golden/joyai_ids.txt`. Detalle en
`/tmp/ds4-tokenizer-report.md`. Verificación de mapeo de 1043/1043 tensores y 60/60
claves en `/tmp/ds4-mapping-report.md`.


## Fases 1.1-1.4 (estado 2026-12-22 21:30)

- `crates/model/src/deepseek41/{config,weights,reference}` escritos y con tests
  sintéticos (`crates/model/tests/deepseek41.rs`, 5 tests OK): config estricta
  (60 claves), tabla de pesos exacta (1043 tensores), referencia CPU con
  atención comprimida/indexer, hyper-connections, MoE, Engram, bf16/fp8/fp4
  roundings y estado incremental. `Reference::block` coincide con el forward
  completo en las cuatro capas sintéticas (clases plain, Engram, ratio2, ratio1).
- Revisión independiente de la referencia contra Maya (`/tmp/ds4-ref-review.md`):
  corregidos `block` (rechaza capas no fuente o posteriores al candidate source),
  signo de `dot==0` en Engram, clamps `swiglu_clamp_exp/shexp` (config exige
  iguales), redondeos fp8/fp4 por grupo/cabeza y validación de múltiplos de 32.
  Pendiente opcional: paridad bit a bit de RoPE f32/f64 (anotado como precisión).
- Fase 1.3 verificada contra `llama-tokenize` (28 frases, 1354/1354 ids) y
  plantilla DSML real (`tests/deepseek_chat.rs`, 8 tests OK; añadidos `integer`,
  `dict`, `length` de Iterable al dialecto Jinja). Hueco observado:
  `Tokenizer::tool_format()` devuelve None para DSML (parseo/streaming de tool
  calls en servidor, fuera de esta fase).
- Fase 1.5/1.6: ejemplos `ds4_layer_check` y `ds4_slice` creados; `ds4_slice`
  probado con GGUF sintético (109 tensores, bytes idénticos); slice real esperado
  12.88 GB, sin Engram (la tabla de 110.6 GB no cabe). Config acepta ausencia de
  Engram cuando faltan `ple.layers` y `engram.token_map`.
- Oráculo CPU: venv `/home/iris/src/ds4-oracle-venv`, wrapper
  `/home/iris/src/ds4-oracle/layer_oracle.py` para capas 0,1,2,20 con `embed`
  Q6_K e IQ4_NL de Engram; falta ejecutarlo cuando acabe la descarga.
- Fase 2: informe `/tmp/ds4-memory-budget.md` y borrador `NOTES-ds4-memory.md`;
  Gate 2 CUMPLE: densos 6.659 GiB + K/V q8 64K 0.166 GiB + claves 0.039 GiB +
  ventana 0.021 + scratch 1 GiB = 7.885 GiB de 21 GiB, deja 13.115 GiB para
  expertos (≥6 GiB). A 128K deja 12.910 GiB. Expertos totales 115.228 GB;
  Engram IQ4_NL 110.595 GB en SSD (144 B/fila).
- Descarga: el proceso original falló en shard 5 (error Xet/CAS); el usuario la
  reanudó (PID 3101260) y sigue bajando `00005` (~110.6 GB). No tocar.
- `NOTES-ds4-memory.md` y `/tmp/ds4-docs-summary.md` contienen el presupuesto y
  el resumen de docs para fases 3-4.


## Fase 0.5 y 1.5: oráculo real (2026-12-22 21:45)

- Como el shard 5 (tabla Engram, 110.6 GB) seguía descargándose, se preparó
  `/tmp/ds4-model-links/` con enlaces simbólicos a los shards 1-4 completos y un
  shard 5 disperso (`truncate` a 110 595 290 592 B) con solo la cabecera real:
  suficiente para `Gguf::open` y para el pack de Maya; la capa 0 no toca la tabla
  Engram. El pack real está en `/home/iris/src/ds4-oracle/pack` (47 284 tensores,
  `ds4.txt`, `tensors.txt`, `engram.bin`).
- `layer_oracle.py` (CPU, venv) ejecutó capas reales sobre 8 tokens (`ids 1..8`)
  y volcó `.npy`:
  - capa 0 (atención ventana + MoE): `ds4_layer_check` residual `rel_l2=2.87e-6`,
    pre `rel_l2=1.19e-6` -> PASS.
  - capa 1 (Engram IQ4_NL): `rel_l2=3.80e-7`, pre `1.76e-7` -> PASS.
  - capa 2 (ratio 2, compresor+indexer): `rel_l2=3.75e-7`, pre `2.02e-7` -> PASS.
  - capa 20 (ratio 1, compresor+indexer+candidato): `rel_l2=3.88e-5`,
    pre `4.47e-6` -> PASS (≤1e-3).
- `ds4_slice` real con capas 0,1,20,21 desde `/tmp/ds4-model-links`: escribió
  12 886 608 608 B en 6.5 s, 109 tensores, sin Engram; `ds4_layer_check` sobre
  el slice (capa 0) coincide con el oráculo (`rel_l2=2.87e-6`) y carga sin
  claves `ple.*`/`engram.*` (probado en `deepseek41.rs`).
- Descarga reanudada por el usuario (PID 3101260) sigue con el shard 5
  (~52 GB de 110.6 GB al escribir esto). No se tocó.


## Validación adicional (2026-12-22 21:55)

- Slice real de 2 capas [20,21] (6.79 GiB) + oráculo Maya:
  - `ds4_run --model slice --ids 1..8 --generate 2` dio `72225,47166`.
  - El wrapper CPU de Maya sobre el mismo slice dio `[72225, 47166]`.
  Esto valida el sharing K/V+indexer+candidato entre capa fuente (20) y
  no-fuente (21), la cabeza de salida y el greedy; y el ajuste de
  `candidate_source_layer=0` en slices renumerados.
- `ds4_run` (example) sirve para el gate 1: acepta `--ids`, `--text` o `--chat`,
  `--generate`, `--threads`, `--logits`.


## Modelo completo (sin Engram real aún) contra Maya (2026-12-22 22:00)

- Con `/tmp/ds4-model-links` (shard 5 disperso de ceros), `ds4_run --ids 0
  --generate 0 --threads 16` sobre las 40 capas reales tardó ~11.3 s (debug
  opt-level=1) y produjo logits de 129 280 valores.
- `full_oracle.py` (Maya `ref_gguf.py` con embed Q6_K y Engram IQ4_NL
  parcheados) hizo el forward completo de 40 capas sobre el mismo pack y token
  0. Comparación de logits: `max_abs=1.43e-5`, `rms_err=1.99e-6`,
  `rel_l2=8.06e-7`, argmax y top-5 idénticos (`5,201,372,30,1897`).
- Esto valida las 40 capas (indexers 24/28/32/36, sharing 20->21..39, máscara de
  candidatos, cabeza y greedy) con pesos reales; solo falta repetirlo con la
  tabla Engram real del shard 5 (que sigue bajando).


## Gate 1: capas reales OK; comparación de generación (2026-12-22 23:15)

- Capas reales contra oráculo Maya (tras corregir Engram): 0, 1, 2, 14 y 20 pasan
  (rel_l2 3e-7..4e-5); 40 capas con token 0 real: todas las capas rel_l2 < 1e-6.
- Prueba de generación con prompt de 5 tokens:
  - Maya (ref_gguf con fp8/fp4 roundings): primer token `11111` (" Paris").
  - llama.cpp (sin simular los roundings fp8/fp4; compilado CPU): 16 tokens
    `11111,16,455,6102,294,8760,344,11111,16,455,6102,294,8760,344,11111,16`.
  - Nuestra referencia con roundings: primer token `671` ("The"); los logits
    difieren rel_l2=0.29. Causa: los roundings FP8/FP4/bf16 crean
    discontinuidades; una diferencia de ~1e-6 en capa 1 (f64 exacto frente a
    f32 de torch) cruza un borde E2M1 en capa 2 y se amplifica ~3x por capa.
  - Nuestra referencia sin roundings fp8/fp4 (bf16 sí): `11111,16,455` igual a
    llama.cpp, luego `446` frente a `6102` (texto: " Paris. The Eiffel Tower is
    in Paris..." frente a " Paris. The capital...").
  - Matmul f32 con FMA/16 lanes mejora capa 1 de 4.6e-6 a 2.1e-6 pero no elimina
    los saltos; no se adopta. Sin roundings la capa 1 falla el oráculo de Maya
    (rel_l2 0.014..0.12 > 1e-3), así que se mantienen los roundings por defecto.
- **Escalado (regla 7)**: el gate de tokens idénticos es sensible a la precisión
  de la aritmética por los cuantizados simulados; conviene decidir si el oráculo
  de generación es Maya (con roundings), llama.cpp (sin ellos) o si se acepta
  una tolerancia por logits. Mientras, las capas reales y el modelo completo
  token 0 están verificados contra Maya.


## Fase 3: primer lote de kernels CUDA (2026-12-22)

- `crates/cuda/kernels/ds4.cu` y `crates/cuda/src/ds4.rs`:
  `embed_streams`, `init_pre`, `hc_mix`, `hc_split`, `hc_pre_norm`, `hc_post`.
- Tests GPU `crates/cuda/tests/ds4.rs`: 3/3 pasan con `ARES_TEST_CUDA=1`
  (`hyper_connections_match_reference`, `embed_streams_round_bf16_and_replicate`,
  `pre_init_is_identity`).
- Siguiente: RoPE/finish/almacenamiento q8, compresor, indexer, atención,
  router/FFN con clamp, Engram.


## Fase 3: kernels CUDA completos (2026-12-23)

- Integrados en `crates/cuda/kernels/ds4.cu` + `crates/cuda/src/ds4.rs`:
  roundings de la referencia, RoPE/yarn, `finish_f32`, almacenamiento q8/f16 y
  claves del indexer, compresor ratio 1/2, indexer (query/key/score/candidatos/
  selección top-k), atención dispersa + merge + finish, router sqrt(softplus)+bias
  top-6, expertos con clamp (decode y many-row) y SwiGLU compartido con clamp,
  Engram dequant IQ4_NL + gate.
- `crates/cuda/tests/ds4.rs`: 37 tests, 37 OK con `ARES_TEST_CUDA=1 --test-threads=1`.
- `cargo fmt --all --check`, `cargo clippy -p ares-model -p ares-cuda -p ares-gpu
  --all-targets -- -D warnings` OK.
- Bugs corregidos tras revisión: test MoE many-row con 32 filas (record de plan
  sin `host_record`), guardas de atención para filas de una pieza/multi-fila,
  NaN en SwiGLU con clamp, `__launch_bounds__(1024)` en SwiGLU f16, validación
  temprana de Engram dequant. Tolerancias MoE ajustadas a cuantización f16/int8
  (0.75 pasos en hidden int8; 5e-3 rel RMS en hidden f16).
- Pendiente de Fase 4: conectar `DeepSeek41Kernels` al trait de `ares-gpu`,
  construir planes de atención por fila con `n_slots >= 1` (los ítems `n_rows=1`),
  y soportar `ATTN_FAR_BIT` en `store_entry_rows` si la K/V va al pool lejano.
- Nota: al ejecutar toda la suite `ares-cuda`, `tests/attention.rs`
  `a_row_of_a_window_has_the_bits_it_has_alone` falla con
  `CUDA_ERROR_ILLEGAL_ADDRESS` en la 2080 Ti; el resto de atención pasa al
  ejecutarse aislado. Investigar si es previo/ajeno a los kernels nuevos.


## Fase 4: base del runtime (2026-12-23)

- `ares-gpu`: trait `DeepSeek41Kernels<Gpu>` con los 26 métodos y reenvío CUDA;
  Vulkan rechaza por nombre con `NoDeepSeek41`.
- `ares-model`: `MixtureGpu` separado de `Qwen4Gpu` para que `Feed`/`Flow`/
  `Board`/`Usage`/`PruneMask` sirvan a otros modelos; `runtime/state.rs`
  (layout/checkpoint versionado, 11 tests) y `runtime/engram.rs` (hash exacto,
  feed sobre `RowReader`, 6 tests).
- `ares-server`: arquitectura `deepseek41` registrada, validación de opciones y
  esqueleto de carga (`load/deepseek41.rs`); la carga real queda tras
  `TODO(deepseek41)` porque falta `DeepSeek41` en el runtime.
- Clippy y tests unitarios de state/engram y servidor en verde.


## Fase 4: runtime mínimo y DSML (2026-12-23)

- `crates/model/src/deepseek41/runtime/{model,device,load,frame,part}.rs`: runtime
  mínimo de un dispositivo/una fila a la vez, todos los expertos en VRAM,
  ventana q8 por capa, K/V comprimida y claves en páginas de VRAM, Engram por
  feed; 21 tests unitarios. Limitaciones: sin tiers, sin selección top-k del
  indexer cableada (>top_k celdas rechazado), sin checkpoints/prompt cache,
  sin MTP/DFlash/multi-GPU/Vulkan.
- Tool format DSML de DeepSeek en `ares-api`/`tokenizer`/`grammar`/`server`,
  con parser streaming y tests; documentos actualizados.
- Clippy y tests filtrados de model/tokenizer/server en verde.


## Fase 4: runtime conectado al servidor (2026-12-23)

- Fusionados: selección top-k/rangos del indexer, checkpoints/prompt cache,
  tiers/Engram SSD mínimos, carga real del servidor `deepseek41` con
  `phases::run` y test `deepseek41_gpu`.
- 38 tests unitarios de runtime, 6 de carga del servidor y clippy en verde.
- Test GPU sintético `prefill_and_decode_match_the_reference` se ejecuta en la
  2080 Ti pero falla: logits rel L2 1.2724 (umbral 0.1). Pendiente depurar el
  forward del runtime mínimo contra la referencia.


## Fase 4: runtime sintético GPU corregido (2026-12-23)

- Corregido offset de logits por fila (`n_embd` -> `n_vocab`) y generador
  sintético SplitMix64. `deepseek41_gpu` pasa 3/3 con `ARES_TEST_CUDA=1`:
  picks iguales a la referencia en prefill/decode; rel_l2 máximo 0.0676
  (umbral 0.1). Tests unitarios 42 + 6 de referencia CPU.


## Fase 5.2: perfil inicial de expertos (2026-12-23)

- `data/expert-profile-ds4.bin`: convertido del perfil crudo de Project Maya
  (`/home/iris/src/project-maya/data/expert-profile-ds4.bin`, commit
  `58ad9406b09306780e809c23f8ec70463f398b73`, MIT; 40x384 `u32` little-endian,
  61 440 B, sha256 `44fb8ea94ba449b1eb2218e867453ff432613ac7fa285ba7087bd683296c97e2`)
  al formato `ExpertProfile` de Ares (ARESHEAT v2): 61 492 B, 36 B cabecera +
  61 440 B de `f32` + 16 B ChainHash; sha256
  `c6e9260f946a54617f56df91ff6547b945151c31a74488c9fb1a91833edefb25`; 15 276
  expertos con calor; clave `9f1b8f1e5e3e60c3445e4edd3546b39d` para la
  geometría/cabecera de UD-IQ1_S (40 capas, 5120 embd, 129280 vocab, 1048576
  contexto, 384 expertos/6 usados/ff 2304, 5 partes, 1043 tensores,
  232 973 760 224 B de tensores, tipos por capa IQ1_S/IQ2_XXS según el GGUF).
  La clave se comprobó con `ds4_profile key` sobre la cabecera real (sin
  ejecutar el modelo); `install` y `convert` reproducen el archivo byte a byte.
- `crates/model/src/deepseek41/profile.rs`: `from_maya`, `from_counts`,
  `from_heat`, `maya_counts`, `TOKENS=2048`; `Reference::record_routes` y
  `take_route_counts` para contar rutas de un corpus (inglés/alemán/código/shell)
  igual que `tools/ds4/profile.py make` (peso igual por entrada, cada capa a
  2048 tokens * top_k, mínimo 1). Crédito Maya en cabecera y
  `THIRD-PARTY-NOTICES`.
- `crates/model/examples/ds4_profile.rs`: `key`, `convert --maya`,
  `count --ids/--text-file`, `install --profile`; `--dir` escribe bajo
  `<fingerprint>.experts` en el directorio de perfiles.
- Servidor: `profile_dir` compartido en `load/mod.rs`; la carga `deepseek41`
  calcula la clave, lee `<fingerprint>.experts`, registra found/none/ignored y
  pasa `ExpertProfile` en `DeepSeek41Options::profile`. `Placement` valida la
  clave; `StorePlan` reparte slots VRAM/RAM con la calor; `Part::open` siembra
  la calor y rellena primero VRAM y luego RAM (`FillOrder::Heat`, parada 60 s).
  Interfaz `DeepSeek41::profile()` para tests.
- Verificado sin GPU: `cargo fmt --all --check`; `cargo check -p ares-model
  --all-targets` y `-p ares-server --all-targets`; clippy `-p ares-model
  -p ares-server --all-targets -- -D warnings`; `cargo test -p ares-model --lib
  deepseek41` (47 OK), `--test deepseek41` (7 OK), `-p ares-server --lib
  load::deepseek41` (8 OK). Host checks con `NVCC=/tmp/opencode/fake-nvcc.sh
  ARES_CUDA_ARCHS=75` por la carga concurrente; no se tocaron kernels CUDA.
- No verificado / pendiente: no se ejecutó modelo real ni tests GPU; el runtime
  mínimo aún no guarda/actualiza el perfil tras servir (no hay bucle de usage
  para DS4); el servidor aún no pasa `--ram`/`--vram` a `DeepSeek41Options`
  (presupuestos de tiers pendientes de Fase 4); el llenado desde perfil al
  abrir puede tardar y no se midió; el perfil incluido es de UD-IQ1_S, otro
  quant/modelo necesita `ds4_profile convert/count`.


## Fase 5 integrada (2026-12-23)

- `ds4_prune` + `--expert-prune` en runtime/servidor; perfil inicial
  `data/expert-profile-ds4.bin` (convertido de Maya, MIT, 61 492 B) + example
  `ds4_profile` y carga en servidor; caché de Engram dimensionada por `--ram`
  (`--row-cache`); capas tardías exactas (cono `keep=2668`, anclas de
  checkpoint).
- 71 tests de `deepseek41`, 9 de carga del servidor y clippy en verde; sin GPU
  ni modelo real en esta integración.


## Fase 4: slice real bit-exacto (2026-12-23)

- Causa de la divergencia: productos int8 de Ares, caché q8 doble-cuantizada y
  aritmética f32 frente a f64 de la referencia (saltos FP8/FP4).
- Corregido con: caché F16/F16 para DeepSeek, kernel `matvec_precise` (f64 desde
  pesos decodificados f32) en gpu/cuda, matemáticas f64 de hyper-connections,
  compresor, SwiGLU, router host, `rope_table_f64`, `finish_exact`,
  `attn_exact` y `weighted_add_f32`; loader por defecto f16/f16.
- En `/tmp/ds4-slice-real.gguf` (4 capas reales): logits del prompt bit-exactos
  contra `ds4_run` (rel_l2 0.0), greedy 16 tokens idénticos; test sintético GPU
  rel_l2 0.0; servidor con caché de prompt reutiliza 4 tokens y mismo texto.
- Verificado por el agente: `cargo test --workspace` 3429 OK, clippy workspace
  OK, `ares-cuda --test ds4` 37/37, `deepseek41_gpu` 3/3.


## Fase 4b: modelo completo con tiers y Engram (2026-12-23)

- Corregido el plan de contexto del servidor: reservaba `layout.expert_bytes`
  entero (107 GiB) en VRAM; ahora reserva el suelo de expertos para elegir
  páginas y asigna a slots VRAM solo lo que sobra tras densos/estado/páginas.
- Carga real completa (5 shards, 233 GB): dense 6.15 GiB + slots VRAM 12.41 GiB
  + RAM tier 31.66 GiB + caché Engram 256 MiB; 18.56 GiB VRAM, carga 15.3 s.
- Petición `/v1/completions` `The capital of France is`, max_tokens 4: texto
  `"The capital of France"` (coincide con `ds4_run` completo: ids
  `[671,6102,294,8760]`, mismo texto). Prompt 3.42 s, decode 1.33 s (2.26 tok/s).
- Segunda petición con mismo prefijo: 4 tokens de caché, mismo texto/hash.
- Probado bajo cgroup `MemoryMax=46G` (RSS ~40 GiB); `--ram 32G`; sin congelar.
- Pendiente: `--cache` SSD con prompt >=2048, 64 tokens en/de/código, varias
  secuencias, mediciones Fase 5/6 y revisión del test existente de attention.


## Fases 4b/d/e y 5: validación con modelo completo (2026-12-23)

- Contabilidad VRAM corregida: el plan del servidor resta buffers del runtime
  (`Part`) y del executor antes de los slots de expertos; añadido test
  (`the_context_plan_counts_the_runtime_and_executor_buffers`).
- Carga completa: 15-22 s, ~18.6 GiB VRAM (dense 6.15 + expertos 12.4-12.5),
  tier RAM ~31.7 GiB, RSS ~37-40 GiB, caché Engram 256 MiB desde shard 5;
  probado bajo cgroup `MemoryMax=46G` sin congelar.
- Gate 4 paridad: inglés y alemán **64/64 tokens greedy idénticos** a
  `ds4_run` (ids, texto, token_hash) a ~2.9-3.1 tok/s decode y ~3.4 s prefill;
  código: 14 tokens emitidos + EOS idénticos (el modelo para en EOS en el 15).
- Gate 4d: mismo prompt reutiliza 4/5 tokens (hash idéntico, prefill 1.69 s vs
  3.41 s); prefijo común A/B: 10/12 tokens cacheados, salida idéntica a
  referencia fría.
- Gate 4e `--cache`: umbral real 2048 tokens. Prompt real de 2237 tokens:
  cold 2181 tokens en 687.9 s (3.17 tok/s); al descargar escribe 18 páginas +
  2 checkpoints (40.8 MiB). Tras reiniciar con el mismo `--cache`, log
  `store holds 18 pages and 2 checkpoints in 40.8 MiB`, reanuda 2176 tokens
  (61 a computar) y da el mismo texto/hash `a90130faa193a8ac`. Hueco conocido:
  textos <128 tokens no tienen ancla de página y no reanudan de disco.
- Varias secuencias: `--parallel 2 --context 256` solapa dos peticiones
  (<2 ms de espera) con los mismos 16 tokens que aisladas; `--context 128`
  encola la segunda porque el contexto es compartido.
- Fase 5: perfil `data/expert-profile-ds4.bin` carga y mantiene salida idéntica
  (rendimiento no concluyente en muestra única); `--expert-prune skip:6` carga
  tras el fix de reservas VRAM y acelera en muestra única (3.93 vs 2.94 tok/s,
  salida distinta avisada); `similar` sin tabla `.near`; capas tardías activas
  en >2048 (3.17 tok/s prefill consistente con el cono).
- Tests: server `load::deepseek41` 10/10, model `deepseek41` 71/71.
- Limitaciones: sin A/B alternante formal ni decode a 32K (coste de horas);
  `--expert-prune router` y `similar` sin probar; chat/DSML en modelo completo
  sin probar; Vulkan fuera de alcance.


## Corrección Ares: shared de atención Turing (2026-12-23)

- `a_row_of_a_window_has_the_bits_it_has_alone` fallaba en la 2080 Ti con
  `CUDA_ERROR_ILLEGAL_ADDRESS` (sanitizer: lectura shared fuera de rango en
  `ares_attn_d256_s8`). Causa: `smem_bytes` reservaba 8 filas de pesos para un
  `NVW==1` mientras `ldmatrix.x2` direcciona 16 filas (lanes 16..31).
- `AttnShape::smem_bytes` redondea el buffer de pesos a `pv >= 2`; el test pasa.
  Suite `ares-cuda --test attention`: 14/14 OK (265 s).


## Fase 6: cierre y mediciones finales (2026-12-23)

- Carga del modelo completo (233 GB, 5 shards): 12.9-22.4 s según caché de
  página; VRAM 18.56-18.84 GiB (densos 6.15 + slots expertos 12.4-12.5);
  tier RAM 31.66 GiB; caché Engram 256 MiB; RSS 36.9-38.4 GiB; `--ram 32G`,
  cgroup de prueba 46 G, sin congelar.
- Decode a contexto 128: inglés 64 tokens 2.939 tok/s (21.44 s), alemán 64
  tokens 3.052 tok/s (20.64 s), código 14+EOS; prefill de 5-6 tokens ~2.9-3.4 s.
- Prompt largo real (2237 tokens, `--cache` SSD): 2181 tokens fríos en 687.9 s
  (3.171 tok/s); reanudación desde SSD: 2176 cacheados, 61 computados en 30.8 s
  (1.983 tok/s), salida y hash idénticos.
- Pruebas: `cargo fmt --all --check`; `cargo clippy --workspace --all-targets
  -- -D warnings`; `ares-cuda --test ds4` 37/37; `ares-cuda --test attention`
  14/14; `ares-model --test deepseek41_gpu` 3/3; `ares-server --lib
  load::deepseek41` 10/10; `ares-model --lib deepseek41::runtime` 53/53;
  `check-doc-links` limpio. La suite host completa se pasó antes del último fix
  de atención (3429 OK); tras él se repitieron los tests GPU y filtrados.
- No medido: decode a 1K/32K/64K, prefill frío de 30K, `tools/agent-replay.py`
  y sesión real de Claude Code: el camino exacto f64 rinde ~3 tok/s de decode y
  ~3 tok/s de prefill en la 2080 Ti, por lo que 30K en frío llevaría horas; la
  medición de 2237 tokens ya costó 11.5 min. No se hizo A/B alternante formal
  de poda/perfil; `--expert-prune similar`/router no probados (falta tabla
  `.near`); chat/DSML solo en tests unitarios; Vulkan fuera de alcance.
- Estado final del worktree: commits en `ds4/port`; sin procesos de prueba ni
  unidades systemd activas; GPU libre.


## Fix: panico del grammar DSML con etiquetas UTF-8 (2026-12-23)

- Una peticion con herramientas al router provoco 502 (`socket hang up`):
  `strings::before` cortaba `close[..close.len()-cut]` sin comprobar que ese
  indice fuese frontera de caracter; con `</U+FF5C DSML U+FF5C parameter>`
  caia dentro de `｜` y hacia panic en un worker tokio de Ares.
- Corregido comprobando ambas fronteras con `is_char_boundary`; test nuevo
  `a_closing_tag_with_multibyte_characters_is_never_cut_inside_one`; tests de
  `ares-grammar` (strings 6, calls 26) OK.


## Análisis y optimización de kernels de atención DeepSeek (2026-12-23)

- Medidos ambos caminos: `sparse_attn`/`merge`/`finish` (programado) y
  `attn_exact`/`finish_exact`/`rope_table_f64` (runtime real). Herramientas:
  CUDA events + copias instrumentadas con `clock64`, SASS/lineinfo con nvcc
  (no hay `ncu` en la máquina) y dos pasadas.
- Sparse (RTX 2080 Ti, release): `scores` 46-60% de ciclos, `stage_k`+`stage_v`
  24-33%, `vaccum` 8-12%, `metadata` 6-9%; `attn_finish` 1.79 ms a T=64.
  `sparse_attn` optimizado con softmax online por subchunk de 16 y un solo
  stage K/V: 19-30% más rápido en ventana/comprimido (p.ej. q8 512 T=1
  279->196 us, 2048 T=64 7309->5905 us, 8192 T=64 30937->23571 us); 38/38
  tests `ares-cuda --test ds4`.
- Exacto (runtime): `attn_exact` 154/239/322/773 us para 128/192/256/640
  celdas; `finish_exact` out 8.8 us, kv 18.2 us, q_a_norm 8.4 us, cell
  10.9 us; `rope_table_f64` 2.0 us. `attn_exact` 70% scores / 29% V.
  Optimizado a warp-por-celda en scores (16 valores/lane, sin barrera por
  celda, `cvt.f64.f16`), manteniendo acumulación f64 y bits idénticos
  (`bitwise=true` en banco): 103/195/303/560 us (hasta 33% menos en bulk;
  `deepseek41_gpu` rel_l2 0.0000 y picks iguales; 38 tests ds4 OK).
- Upstream: el streaming SSD ya estaba en la base `10ca125`; los 17 commits
  de `origin/main` (`0a58651`) no tocan el núcleo de cache/SSD/state, solo
  pricing de prompts, APIs de expertos many-row, logs JSON y Vulkan/DFlash.
  Merge directo viable con 5 conflictos + ajustes mecánicos (compilación OK en
  copia, `merge-resolution.patch`); se decide mantener `ds4/port` separada
  hasta cerrar optimización y mergear justo antes del PR.


## Huecos de prefill: perfil, poda, eventos y --ram 50G (2026-12-23)

- Bucle de perfil de expertos DS4: `runtime/usage.rs` mantiene un
  `ExpertProfile` en caliente con las rutas (ids y pesos del router) de cada
  fila/capa, decae el calor cada 32 filas y lo escribe atomicamente al
  directorio de perfiles (`--cache`, `$XDG_CACHE_HOME/ares` o `~/.cache/ares`)
  cada 60 s y al descargar el modelo (`Drop` de `Part`). El perfil cargado
  (`--profile`/`DeepSeek41Options::profile`) siembra el perfil y los tiers; el
  archivo de perfil no es page-locked y no cambia el reparto de `--ram`.
- `ds4_prune` genera la tabla `.near` con `calibrate` + `near`; `near` acepta
  `--dir` y, sin `--out`/`--dir`, escribe en el directorio de perfiles por
  defecto. El formato `ARESNEAR` se prueba de ida y vuelta contra
  `validate_setup` y el servidor carga la tabla con la misma clave.
- `load/deepseek41.rs` emite `load_plan`, `load_formats`, `load_estimate` y
  `device_loaded` con campos JSON (pesos, estado, cuota de K/V por 1000 tokens,
  slots de expertos, RAM reservada, tomado/libre, ms de carga).
- Programacion host de prefill: en `Part::enqueue` todas las filas del paso
  comparten un `store.begin_step/end_step`, las copias pinned/positions/embed
  se hacen una vez por paso, `store.finished` libera los picks de cada capa de
  la fila y las lecturas de Engram contiguas por slot se piden en un solo
  lote; el `stream.synchronize` queda uno por paso. El bucle layer-major de
  kernels no se toca.
- `--ram 50G` se parsea como 50 GiB (`53 687 091 200 B`) y el plan lo respeta
  sin tope de 32 GiB (`--cache-size` 32G es solo el tope del store SSD).
  Esperado con UD-IQ1_S en la 2080 Ti: VRAM ~18.6-18.9 GiB (densos ~6.15 +
  slots ~12.4), RSS ~51-54 GiB con ~48 GiB de tier RAM (row-cache 1 GiB;
  ~48.4 GiB con 256 MiB) mas buffers/ejecutor/estado; quedan ~45-50 GiB de
  expertos y los 103 GiB de Engram en SSD.


## Investigación de inestabilidad de salida y caché (2026-12-23)

- Reproducción: prompts raw `/v1/completions` con `temperature=0` daban a veces
  texto coherente y a veces bucles (`## 2.2.2.2...`). Con caché de prefijo,
  `cached_tokens=9, replayed=9` reproducía las filas por la ruta decode mientras
  leía páginas K/V escritas por la ruta batch: estado híbrido y salida distinta
  de la petición fresca.
- Bugs corregidos:
  - `prefill_compress_ratio1/2` calculaban la clave del indexer desde el latente
    ya rotado y cuantizado a fp4; ahora se proyecta desde el latente crudo.
  - El batch no abría/protegía los picks en el store ni llamaba
    `transit_forget(layer)`; se añadió `ExpertStore::route`, se sincroniza la
    ronda residente antes de liberar/transitar y se limpian entradas/guesses.
  - Eliminado el prefetch obsoleto (`last_missing[layer+1]` del chunk anterior).
  - El decode acumulaba expertos en orden residente→subidos, dependiente de la
    residencia; ahora cada pick escribe en `Frame::moe_contrib` y se suma en
    orden de picks. `--expert-prune`/route prior quedan fuera del batch.
  - La cabeza de salida usa siempre el producto exacto f64 (`matvec_exact`).
  - Caché: `PrefixCache::replay_needs_checkpoint` (activo en DeepSeek41) hace
    que un prefijo parcial sin checkpoint exacto se recalcule desde cero en vez
    de reproducir filas por la ruta decode; con checkpoint al final del prefijo
    (conversaciones multi-turno) sí se restaura (`replayed_tokens=0`).
- Precision vs calidad (2080 Ti 22 GB, UD-IQ1_S, crudo):
  - default q8 (`ARES_DS4_EXACT` sin definir): ~7-9 tok/s decode, pero algunos
    prompts crudos EN/DE caen en bucles.
  - `ARES_DS4_EXACT=2` (productos f32 exactos, `matvec_exact`): ~4.5-4.8 tok/s
    decode; 10/10 prompts EN/DE/FR/código coherentes; fresco y repetido
    coinciden bit a bit con el fallback de caché; segundo turno restaura caché
    (26 tokens, replay 0) y responde coherente.
  - `ARES_DS4_EXACT=1` (f64): ~3 tok/s.
  - Batch rows=1 es ~437 ms/paso (no sirve para decode); batch prefill sigue
    siendo la ruta rápida (objetivo >=100 tok/s).
- Memoria: se probó `--ram 53G` (52.59 GiB tier RAM); con `--vram 20.8G` solo
  quedaban ~377 MiB VRAM al cargar y avisos de presión; sin `--vram` la reserva
  automática deja ~1.8 GiB VRAM. En tarjeta modificada conviene no forzar el
  límite de VRAM. Host con 62.7 GiB: 53G deja ~2.4 GiB disponibles y zram swap
  activo.
- Tests: `cargo test -p ares-model --lib deepseek41::runtime::` 62 OK;
  `cargo test -p ares-runtime --lib cache::` 57 OK + test nuevo de fallback.


## DSpark integrado (2026-12-24)

- Nuevo `ares_model::dspark::File` (abre el GGUF `dflash` DSpark, valida 78 tensores y guarda
  `bytes` alineados a 256); el clasificador `dspark::is_dspark` lo separa de DFlash2 antes de
  `dflash::File::open` y `drafters::Full::dflash` ya no lo trata como DFlash2 (no se recuantiza).
- Servidor: `--drafters /ruta/DSpark.gguf` aceptado para `deepseek41` como `Drafter::File` y usado
  tal cual (`as_is`, sin medir ni reescribir); se rechazan `mtp`, `dflash` oficial, ficheros que no
  sean DSpark, `--draft-device`, `--draft-vocab`, `--mtp-window` y `--window`. El plan de VRAM
  resta `dspark_bytes` (pesos + anillo/taps/rollback/scratch) antes de calcular slots de expertos y
  lo registra en `load_plan`/`load_estimate`; `Engine.window=block+1=6`, `logit_rows>=slots*6`,
  `own_rows=slots*6`, `draft_rows=6`, `draft_trees=false`.
- Runtime: `DeepSeek41Options::dspark`; `runtime/dspark.rs` carga los 78 tensores en un arena VRAM,
  captura taps de las capas objetivo (media HC) en fila y prefill, siembra anillos, ejecuta los 3
  bloques con kernels existentes y hace cabeza Markov/confianza en host; `Part` atiende pasos
  `drafts_only`, escribe la lista de drafts y tokens del record, guarda snapshots de estado por
  fila de ventanas verify (rollback host/device + Engram) y en el commit restaura las filas
  aceptadas y siembra sus taps. Los anillos DSpark aún no van en checkpoints (drafts obsoletos
  posibles; la verificación mantiene la salida exacta).
- `Reference::draft` corregido: replica la fila de embedding en los `hc` streams (antes indexaba
  fuera de rango con `hc>1`).
- Probado en host: `cargo fmt --all --check`, clippy `-p ares-model -p ares-server --all-targets
  -- -D warnings`, test real `ARES_TEST_DSPARK_FILE` (parser + `File::open` + bytes arena), tests
  nuevos de clasificación (`drafters` y servidor), `cargo check --workspace` con
  `ARES_CUDA_ARCHS=75`. No se ejecutó GPU ni servidor real (según instrucción); el camino DSpark GPU
  queda compilado y pendiente de validar contra la referencia CPU en tarjeta.


## DSpark q2 integrado y primera ejecución real (2026-12-23)

- Servidor CUDA con `--drafters .../DSpark-MRE-IQ2_XXS.gguf`: carga en 73.4 s,
  plan con 3.92 GiB del drafter, slots de expertos del trunk reducidos a 6.43 GiB
  (19.75 GB tomados de VRAM, 1.77 GiB libres con reserva automática).
- Drafts-only, verificación y commit con rollback funcionan: 5 drafts por bloque,
  `draft_n`/`draft_n_accepted` reportados por el servidor. Prueba EN: 4/16
  aceptados, 3.63 tok/s, salida coherente; prueba DE: 8/8 aceptados, 7.55 tok/s
  (el bucle q8 de DE es la precisión conocida del trunk por defecto, no del
  drafter).
- El camino funcional aún no acelera: la verificación corre las filas de la
  ventana por la ruta row (una por una, con snapshots de estado) y cada pasada
  DSpark de 5 borradores cuesta ~300 ms medidos en el warmup. Siguiente trabajo:
  verificar ventanas en batch/layer-major y optimizar la pasada DSpark (o juzgar
  la aceptación real del q2) antes de fijar DSpark como mejora de velocidad.
- Anillo DSpark aún no está en checkpoints de caché de prefijo; la verificación
  mantiene la salida exacta aunque los borradores restaurados se rechacen.

## DSpark: pasada de draft acelerada y verificación (2026-12-24)

- Pasada de draft en `runtime/dspark.rs`:
  - Carles Markov en dispositivo: `markov_w2` (BF16) con `matvec_precise` por
    token; `markov_w1` se decodifica en host por fila; argmax y confianza en host.
    Se eliminó la copia host de `markov_w2_raw` (66 MiB).
  - Productos densos y de expertos por lotes sobre las filas del bloque (trozos
    de hasta `MAX_BATCH=8`): `q_a/q_b/kv`, `output_a` por grupos con
    `copy_strided`, `output_b`, router, expert compartido, gate/up/down de
    expertos enrutados y cabeza de salida; `act_x` precomputa activaciones por
    fila. Expertos con `matvec_exact` f32 (antes `matvec` int8).
  - Test GPU nuevo en `runtime/dspark.rs` contra la referencia CPU con el fichero
    real (`ARES_TEST_CUDA=1`, `ARES_TEST_DSPARK_FILE`): siembra de anillos y draft
    con cabeza cero, embeddings/taps sintéticos; tokens Markov idénticos y
    diferencia de confianza 3.9e-5 con expertos f32 exactos (2.2e-4 con int8).
  - Coste de draft (warmup `dflash by drafts`, 1..5 drafts, 2080 Ti, UD-IQ1_S,
    DSpark IQ2_XXS, `--ram 53G`, `ARES_CUDA_ARCHS=75`):
    - antes: 100.3 / 148.2 / 208.3 / 254.5 / 300.6 ms;
    - Markov GPU + lotes con `matvec` int8: 21.4 / 21.1 / 25.2 / 25.6 / 26.6 ms;
    - con expertos f32 exactos (elegido): 35.1 / 35.3 / 37.1 / 40.3 / 41.3 ms.
- Exactitud de salida (mismo build, caché fresca, `--context 131072 --parallel 1`,
  puerto 18083, carga del host ~3–5):
  - Prompt EN "Write a short sentence about the ocean." 24 tokens:
    - sin drafter: 4105 ms eval, 5.60 tok/s, `token_hash` b13b8523b3c26d25;
    - con DSpark (verificación por filas): 6903 ms eval, 3.33 tok/s,
      `token_hash` b13b8523b3c26d25 (texto idéntico), aceptación global 11/27,
      `dflash` 9/15 (pos 0: 6/8 = 75 %, pos 1: 1/4 = 25 %), `ngram` 2/3.
  - Prompt "The capital of France is" 24 tokens: sin drafter 4133 ms, 5.57 tok/s,
    hash 6f63b6e4f5a5e39a; con DSpark 7581 ms, 3.03 tok/s, hash idéntico.
    `dflash` 3/11 (pos 0: 3/9 = 33 %, pos 1: 0/2).
  - El test GPU contra la referencia descarta un fallo de geometría/Markov; la
    baja aceptación del segundo borrador es calidad del drafter IQ2_XXS (y del
    trunk q8 por defecto, que ya cae en bucles en esos prompts).
  - Memoria: 18.42 GiB VRAM tomados (6.15 densos, 6.52 slots, 3.92 DSpark,
    buffers/páginas), 1.84 GiB libres; RSS ~52.1 GiB; carga 48.9 s.
- Verificación:
  - La ruta por filas (exacta) sigue costando ~36 filas objetivo para 24 tokens
    en el prompt EN (verifica la ventana entera aunque falle el primer borrador):
    318 ms/token vs 178 ms/token sin drafter. Los snapshots de estado por fila
    (~5.2 MiB) no son el cuello; las filas seriales sí.
  - Se probó una ruta batch layer-major para ventanas verify (prefill path) con
    snapshot pre-ventana, snapshots de pending por fila y restauración de celdas
    del anillo sobrescritas por filas rechazadas (compilado y medido, revertido):
    precios warmup de ventana 4/5/6 filas 324/332/349 ms (vs 313/370/454 serial),
    pero con tokens distintos en real 5.36 s / 4.29 tok/s en el prompt EN (vs
    4.10 s / 5.60 sin drafter) y **texto distinto** ("The ocean has fish..." vs
    "The ocean is deep..."): la ruta prefill usa otra aritmética (matmul tensor
    core f16, `finish_f32`, atención prompt) y rompe la salida exacta. Revertido.
  - Siguiente trabajo para ganar velocidad: verificación por lotes con la
    aritmética exacta de la ruta decode (matvec decode por fila agrupado por
    experto + `finish_exact` + atención directa) o una ventana más corta cuando
    la confianza calibrada del segundo borrador es baja; con aceptación ~60 % en
    pos 0 y el coste de expertos del tier SSD, batchear solo ahorra poco.
- Checks host: `cargo fmt --all --check`, clippy `-p ares-model -p ares-server
  --all-targets -- -D warnings`, `cargo check --workspace` con
  `ARES_CUDA_ARCHS=75`, `cargo test -p ares-model --lib deepseek41::runtime::`
  (63 OK), test GPU DSpark real, `python3 tools/check-doc-links.py`.

## Verificación batch: prueba real y vuelta al modo serial por defecto (2026-12-24)

- Integradas las ramas de verificación batch, memoria DSpark y política/pricing.
- Prueba GPU real con DSpark: la ruta batch cambió el `token_hash` frente a sin
  drafter (`ea84d5a3...` vs `0d96f7a8...`, salida "Avav" vs "AI assistant");
  además 0/3 borradores aceptados y ~5.4 tok/s. Con
  `ARES_DS4_NO_VERIFY_BATCH=1` la ruta serial volvió al hash exacto
  (`0d96f7a8...`) a ~5.92 tok/s. La verificación batch queda opt-in con
  `ARES_DS4_VERIFY_BATCH=1` hasta corregir la diferencia de estado/salida
  (sospecha en rollback/snapshots por fila o layout de productos batcheados).
- Política/pricing: `passes=(1,1)` para block drafter, ventana completa ofrecida
  y recorte por confianza, precios `Estimate::Mean` por forma, `draft_rows` total
  y logs INFO por fuente/posición; compila y pasa tests unitarios.
- Memoria: `markov_w1` (63.1 MiB) queda solo en host y staging DSpark pinned
  (3.55 MiB) contabilizado en `--ram`; VRAM total baja a ~18.03 GiB con
  DSpark, slots VRAM del trunk ~6.22 GiB.
- Test GPU real del draft DSpark contra la referencia CPU: pasa (4.8 s).
- `cargo test -p ares-model --lib deepseek41::runtime::` 65 OK; `dspark::` 3 OK;
  `cargo fmt --all --check` OK.

## Fase 1: reparto CPU/enlace, colas y workers (2026-12-24)

- Auditoría de `CostModel` en base `05a05a1`: `split_by` ya ejecuta el reparto
  `max(CPU, enlace)` por capa enumerando prefijos (no compara experto por
  experto); `split_row` ya precio cada experto de decode a una clase de un par.
  Lo que faltaba era observación y un recuento exacto de la cola del enlace.
- Corregido en `route_row_cpu`: un miss forzado al enlace que ya está subiendo
  en VRAM (`vram.is_loading`) ya estaba en `queued_uploads` y se sumaba otra vez
  con `link.len()`; ahora sólo suma un upload futuro por miss que no lo estaba.
  `split_by` cuenta `queued` también cuando la opción es cero uploads propios
  (no cambia el argmin monótono, sí la crítica predicha).
- Contadores nuevos de decode (`ARES_DS4_BREAKDOWN=1`): `split_pred_max_ms`
  (suma de `max(pred_cpu, pred_link)` por capa), `split_cpu_queue_ms` (llegada
  del record al último fin de job CPU), `split_link_queue_ms` (llegada al
  último miss de enlace usable en VRAM) y `split_max_ms` (máximo de ambas por
  capa); junto a `split_pred_cpu_ms/link_ms`, `split_cpu_ms`, `cpu_wait_ms` y
  `wait_ram_ms`/`ram_miss_sum_ms` permiten comparar modelo y realidad.
- `ARES_DS4_CPU_WORKERS=<n>` (entero positivo, ≤ CPUs lógicas permitidas)
  sustituye el número de workers de `Placement::for_machine`: 6/7/8 en el
  3700X (por defecto 7; 8 añade el núcleo de rendimiento reservado y deja los
  hermanos SMT para I/O). El load loguea `workers`, `cpus` y `free`.
- Checks host: `cargo fmt --all -- --check`, `cargo check -p ares-runtime -p
  ares-model --tests`, `cargo test -p ares-runtime --lib` filtrado (20 tests
  de `expert_store::cpu::pool` y `expert_store::hybrid`, OK),
  `cargo test -p ares-model --lib` filtrado (`precision_classes_tests` y
  `breakdown::tests`, 3 OK), `python3 tools/check-doc-links.py`. Sin GPU,
  servidor ni tests GPU.
- Para el padre (GPU, tras Fase 0): comparar `ARES_DS4_CPU=0`, `measured` y
  `cpu` con breakdown; después `measured` con `ARES_DS4_CPU_WORKERS=6,7,8`
  (y `cpu` con los mismos para aislar escalado). Mirar por capa/paso:
  `split_layers`, `split_cpu_experts`, `split_link_experts`,
  `split_pred_*`, `split_cpu_queue_ms`, `split_link_queue_ms`, `split_max_ms`,
  `cpu_wait_ms`, `store_spin_ms`, `wait_ram_ms`/`ram_miss_sum_ms`, `uploads`,
  `upload_bytes`, `cpu_busy_ms`. Criterio: `measured` no peor que `0` ni `cpu`
  (5 % mediana en dos de tres prompts; calidad 10/10) y workers sólo si la
  mediana gana sin subir swap ni empeorar la salida; ojo a la competencia de
  ancho de banda entre CPU y DMA al subir workers.


## Plan de optimización: integración y estado tras reinicio (2026-12-25)

- HEAD `ds4/dspark` = `7b3f82c`: fusionadas `ds4/plan-gpu` (perfil
  release-local, `ARES_DS4_TRACE`, docs Fase 0), `ds4/plan-cost` (split/colas
  CPU+link, `ARES_DS4_CPU_WORKERS`), `ds4/plan-phase3` (prefetch opt-in y
  `ARES_DS4_PREFETCH=observe`), `ds4/plan-cpu-audit` (silu CPU en f64 exacto) y
  `ds4/plan-head` (`ARES_DS4_HEAD_FAST` Q6_K preciso, sin medir GPU).
- Un reinicio del host durante compilación+modelo borró `/tmp`. No se perdió
  código: los commits estaban en ramas. Se recuperaron desde la BD de sesiones
  de opencode los prompts exactos y scripts en
  `/home/iris/Documentos/ares-bench/` (bench.py, gate_prompts.json,
  prep_prompts.py, prep_code_orig.py, prompts/). Los 4K EN/DE/code tienen
  4095/4095/4096 tokens y reproducen los hashes históricos de Gate 0
  (`0da2d92c...`, `edd8f9bc...`, `bdb23870...`). No volver a dejar el único
  harness en `/tmp`; un solo proceso pesado a la vez (compilar o cargar modelo,
  nunca ambos) y esperar a que libere RAM.
- Build `release-local` de `7b3f82c`: 145 s, binario 208 MiB,
  sha256 `39f83ef345ee5ba996e5b7913ad4613064c6cac275fd907d68f581dde0bcde31`.
  Gate 0 limpio con `ARES_DS4_CPU=0`: EN 8.072 tok/s (hash `0da2d92c...`),
  DE 8.407 (`edd8f9bc...`), code 5.962 (`bdb23870...`); load 2.8-5.5, RSS
  55.2 GiB, GPU 20.365/22.528 GiB. Datos crudos en
  `/home/iris/Documentos/ares-bench/runs/`.
- Gate 1 `q_a,shared` 128 tokens en release-local:
  - `ARES_DS4_CPU=0`: 10/10 coherente, hashes idénticos a la tabla histórica,
    mediana 7.010 tok/s (5.409-8.192), load 3.4-4.5.
  - `ARES_DS4_CPU=measured` tras silu f64 + CostModel: 9/10; `de_himmel`
    (`79f3e5db...`) repite `## Antworten:` tras una primera respuesta correcta;
    `fr_ciel` ya no hace bucle; hashes distintos de CPU=0. `experts_ms` baja
    ~13.8->10-12 y `wait_ram_ms` ~30-40->18-26, pero la mediana 7.068 tok/s no
    es comparable (load 4.1-10.2) y el coste de calidad persiste.
  - Decisión: mantener `ARES_DS4_CPU=0` como línea base de calidad y no
    promover `measured`/`cpu` por defecto con `q_a,shared` hasta paridad de
    acumulación o gate de calidad explícito.
- Checks host en `7b3f82c`: fmt, cargo check model/runtime/server con
  `ARES_CUDA_ARCHS=75`, 4 tests `cpu_audit`, 2 tests `q6_k_fast`, doc-links.
  Pendientes: A/B 4K de CPU=0/measured/cpu y workers 6/7/8, test GPU y A/B de
  `ARES_DS4_HEAD_FAST`, Gate 3 observe/prefetch, clippy/workspace y tests GPU
  completos. DSpark sigue fuera hasta paridad de verificación batch.
- Estado de servicios: router detenido para las mediciones; volver a arrancarlo
  al cerrar. GPU libre; sin servidores Ares activos.
