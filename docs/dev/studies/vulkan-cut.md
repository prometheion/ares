# What was cut from the Vulkan backend (#42)

A record of what went and why, written 2027-01-01 after the cut. The plan it followed was the study
of the same name at `efbe9fd3c` (`git show efbe9fd3c:docs/dev/studies/vulkan-cut.md`).

The owner's decision: Vulkan is for integrated GPUs, Intel's GPUs and the older cards CUDA and HIP do not
reach. What only makes a card faster that CUDA or HIP runs is not built for it, and Vulkan follows CUDA
feature by feature no longer. NVIDIA cards through Vulkan may run slower; they must still run and be right.
Kept on purpose: AMD's verdicts and host rules (a card without ROCm, and RDNA 3 and 2 until one has run
on HIP, reach Vulkan alone), Qualcomm's Turnip rows and its non-Adreno Off row, the cooperative-matrix
kernels (RDNA 3 and 4, Arc and Turing run them), the measurement of the matrices' rate (about 40 ms at
load; it picks `mm_h`), the mesh's routes `Host` and `Staged` and the lanes of a split by layers.

## What went, in four commits

| Package | What | Lines |
| --- | --- | --- |
| 1 Gate | The NVIDIA architecture classes and driver rows, `MatrixGate::Trusted`, `check_cooperative_matrices`, `ARES_TEST_VULKAN_CHECK_MATRICES`, the Intel Windows-driver row. The Qualcomm fault-report row stays (its driver crashed on an Adreno 840). Every device with matrices is checked at load against the host; NVIDIA's proprietary driver and NVK fall to "not known", so they are checked. | 13 files, +84 -250 |
| 2 Mesh | `Route::Peer`, the sum kernels (`mesh_sum`, `mesh_push`, `mesh_poll_test`), `device_groups`, `vk_mesh_probe`, the sums of `tests/mesh.rs` and of `vk_link_bench`. The Vulkan `Mesh::sum_f32` answers "not built"; the server refuses a tensor split on Vulkan already. | 12 files, +208 -2263 (`mesh.rs` 1405 to 627) |
| 3 Layouts | `Layout`, `LayoutTable`, the rearrangement, the layout probes and table, the `mml_*` shaders (84 modules, 1 119 lines) and `coop_layout_check*`, `vk_layout_bench`, the layout arms of `vk_mm_bench`, the layout hooks of `Kernels` and `Prefill`; in `ares-gpu` the answers `File` and `false`. | 22 files, +581 -3249 |
| 4 Benches | `vk_steady_bench`, the `VK_NV_cooperative_matrix` half of `vk_coop_probe`; the page keeps the first paragraph and "Whom it meets" of NVIDIA's profiling of pipelines. | 4 files, +12 -280 |

Together 6 245 lines out and 975 in (the new lines are the replacement check, the product test and the
docs), against the 4 250 the plan expected: the mesh and the layout tests were larger than counted.

## How the parts were settled

- **`Mesh::verify`.** The plan feared a redesign. It is a check of about 70 lines: a parcel of 4096 floats
  goes over a `Lane` both ways between neighbours, three times, and the bytes are compared. It replaces
  the sums that proved a route. A mesh no longer allocates the per-device inbox for the sums.
- **The peer route** never worked on the test cards (two NVIDIA cards): memory exported as `OPAQUE_FD` or
  `DMA_BUF` by one card is imported by the other without data (`mesh.rs` keeps these findings in its docs).
  It never ran on an AMD pair either, where RADV imports across cards and the old mesh tried it first, for
  a split by layers and for `--draft-device`. Two RDNA 2 or 3 cards on RADV now get `Staged`: accepted
  (owner, 2027-01-01), as AMD runs through HIP. The exportable memory API (`ShareKind`, `SharedMemory`,
  `new_exportable`, `export`, `import`) went with it; `describe_sharing` in `instance.rs` stays (host-page
  and timeline facts).
- **The layouts** were the one NVIDIA-only block: kernels that build the operand of an `mma m16n8k16` in
  registers. What stays of `layout.rs` is `kernels/product.rs`: the product for the file's layout,
  `matrix_bytes`, the activation forms. `tests/layout.rs` became `tests/product.rs`: one test of the
  product on 12 types, Fast and Exact, and one of the matrix bytes.
- **The trait layer.** `ares-gpu`'s `Kernels<B>` is CUDA's surface, so Vulkan keeps the methods and
  answers `has_device_layout` false, `layout_for` File, and an `Unsupported` error for `rearrange` and
  the layout tables (an uninhabited `NoLayoutTable`).

## Proofs (RTX 4070 and RTX 3060; commands and output in the lane's `notes.md`)

- **SPIR-V.** `shader_images.rs` lists 2018 modules before and 1929 after; the 1929 are byte-identical by
  name (sha256). The 89 removed are `mml_*` 84, `mesh_*` 3, `coop_layout_check*` 2. No kernel a kept
  device runs changed.
- The GPU runs, the pipeline statistics and `hostcheck.sh` are in the report of the lane.

## The price, stated

An NVIDIA card that CUDA runs reads prompts and batched decode slower through Vulkan. The last numbers
(`experiments/vulkan-kernels.md`, 2026-11-11, 27B passes): 8 rows 24.0 ms with the layout, 40.7 without;
16 rows 33.6 and 96.8; 64 rows 68.1 and 102.4; one row equal. `AGENTS.md` names this exception to
"Nothing gets slower". Every NVIDIA device with matrices is checked at load now (about 13 M
multiply-adds on the host and three launches).

## Open

- **Owed:** the Arrow Lake iGPU on the LLM host is off, so no Intel device ran the cut tree, and no AMD
  card is here. Their paths are covered by the byte-identical shaders and the host tests.
- **Later**, when RDNA 3 and 2 run on HIP: RDNA 3 and 4 told apart in the gate (about 25 lines) and, if
  the owner accepts tiles on an AMD card without ROCm, AMD's coop verdict off (about 200).
