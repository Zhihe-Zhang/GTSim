# GTSim v0.1.0

GTSim (GPU-Tile-Sim) is a tile-centric GPU simulation framework for LLM
hardware-software co-design. It executes a warp-centric tile graph whose nodes
describe tile-level operations and whose edges encode data and order
dependencies.

This repository accompanies [GPU-Tile-Sim: A Tile-Centric GPU Simulation
Framework for LLM Hardware-Software Co-Design](https://arxiv.org/abs/2607.11262). 
This paper is accepted and to appear in the proceedings of **MICRO 2026**.

This public core release provides the graph-driven simulator core and two H100
reference workload builders:

- a persistent two-stage H100 GEMM; and
- an H100 FA3 two-stage pipeline.

It is a scoped, runnable artifact rather than a complete release of every
frontend, workload, runtime optimization, or case-study feature described in
the GTSim paper. See [the v0.1.0 release scope](docs/release-scope.md) before
citing or extending the repository.

## Build and run

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# H100 persistent two-stage GEMM: M N K
./build/gtsim_gemm 512 512 512

# H100 FA3 reference: batch heads_q heads_kv sequence_q sequence_kv
./build/gtsim_fa3 1 32 8 128 128
```

### Architecture selection

GEMM accepts `--arch=h100` (default) and `--arch=ppu15`, before or after the
dimensions. Both the device profile and the kernel graph change with this option.

```bash
./build/gtsim_gemm --arch=h100 512 512 512
./build/gtsim_gemm --arch=ppu15 512 512 512
```

| Architecture | Workloads | Runtime parameters |
| --- | --- | --- |
| H100 SXM | Reference FP16 GEMM and FA3 | [configs/h100/device.cfg](configs/h100/device.cfg) |
| PPU 1.5 | Experimental BF16 GEMM, FP32 accumulation | [configs/ppu15/device.cfg](configs/ppu15/device.cfg) |

Profiles are plain `key=value` files read at launch. Edit the profile and rerun the
same executable. It prints the selected file and calibration status. A build-tree
executable uses the repository's profiles; an installed executable uses
`share/gtsim/configs` relative to its installation prefix. To use another set,
point `GTSIM_CONFIG_DIR` at the directory containing `h100/` and `ppu15/`.
The historical H100 YAML is retained as release metadata.

The PPU builder models one 64 × 64 output tile per block and 32 elements per K
step. It accepts positive multiples of these sizes. One producer feeds two TSM
buffers. Four consumer warps load BF16 register fragments from TSM, issue TC02
16 × 16 × 16 MMA instructions and cast the FP32 accumulators to BF16 for storage.
For one 64 × 64 × 32 tile, the model issues 32 MMA instructions and reports
8 KiB of AIU input, 20 KiB of TSM reads and 8 KiB of output. The
[PPU calibration register](docs/ppu-1.5-calibration.md) tracks kernel mapping,
instruction timing and device assumptions. FA3 currently has an H100 builder only.

PPU execution uses CU-wide component queues. SIMD and SFU service time is
the node's element count divided by the component rate. Independent ready
nodes share that rate and can use different components concurrently. TC02
uses its configured fragment rate, and transfers use their path's
bandwidth and latency. The DAG governs readiness and overlap. Warp and block
identities describe placement, occupancy, dependencies and memory accesses.

### Import a TileLang PPU device module

An experimental [tile/region model](docs/tile-region-model.md) is also available
through `scripts/gtsim_region.py`. It extracts supported structured PPU device TIR
before warp expansion, with bounded loop state, effective-byte caches and NoC arbitration.
Unsupported proofs require explicit whole-case fallback; hardware accuracy is not
yet calibrated. The device-TIR importer below retains its existing fine-grained model.

Pass the device-side TIR serialized by `tvm.ir.save_json(device_mod)` to the
Python frontend. The importer assigns tensor IDs in kernel parameter order and
derives loads, stores, SIMD operations and their data dependencies from buffer
accesses and expressions. It uses the Python standard library and the native
`gtsim_ir` executable.

```bash
python3 scripts/gtsim_tilelang.py tests/data/tilelang/tail_add_fp32.json.gz \
  --sim ./build/gtsim_ir --dag kernel.dag --timeline timeline.tsv
./build/gtsim_ir < kernel.dag
```

The supported PPU 1.5 subset covers resolved launch and loop extents, local
fragments, scalar and per-lane vector copies, and elementwise arithmetic. It
includes FP16, BF16, FP32, FP8 E4M3, E8M0, packed FP4 and integer storage. Packed
FP4 transfers charge the actual byte footprint. Warp formation uses x-fastest
thread order and each active lane contributes its own addresses. Distinct
global parameters represent distinct allocations. Supply `--inputs` with a
JSON object keyed by device parameter name for runtime integer shape scalars
and flat, read-only integer tensors used for control or addresses. Indirect
indices can be staged in local registers. Unresolved memory predicates and
unsupported intrinsics report an import error. Kernels must be race-free.

Use `--kernel` to select a PrimFunc from a multi-function device module. For
multiple host launches, `scripts/gtsim_launches.py` takes an explicit ordered
manifest and sums complete kernel times with cold caches per launch. See
[host launches and modeling assumptions](docs/tilelang-host-launches.md) for
the format, FP16/TF32 matrix paths, cp.async groups, FP32 atomic add, and
the parameters currently borrowed from other operations.
For construction/runtime timing and exact dependency optimizations, see
[adaptor performance and reproducible benchmarks](docs/adaptor-performance.md).
For build-only exports, validated DAG caching, independent profile sweeps and
optional host timing/memory reports, see [DAG reuse and profiling](docs/dag-cache-and-profiling.md).

The DeepSeek-V4.1 regression covers FP8 activation quantization, FP4
quantization/dequantization, FP8 and mixed FP8/FP4 GEMM, sparse attention, and
mHC Sinkhorn. For the bundled sparse-attention TIR, set `topk_idxs` in the
input JSON to 128 indices into 1,024 KV rows. The input determines the gather
addresses and masked-off loads. Use the intended workload's indices when
comparing simulated cache behavior.

FP32 Softmax uses the scalar `tl::AllReduce<...>::run` template from the PPU
TileLang backend. The importer expands each XOR round into a shuffle and a
combine, or into a TSM store, load and combine with the template's CTA barriers
for cross-warp rounds. The device TIR samples contain one row with 32 or 128
elements and one active thread per element. Supported reductions use full
participating warps and static power-of-two spans and lane strides. Cross-warp
rounds use a validated workspace and a uniform one-dimensional CTA.
`run_batch` and other reduction types require distinct lowering. Named shared
barriers require an explicit participating thread count and complete warps.
The PPU profile models `exp`, `exp2`, `rsqrt` and `log2` on the SFU and uses a separate effective rate
for FP32 division on the shared SIMD resource. SFU, division, shuffle and
barrier settings are calibration inputs.

The BF16 GEMM path supports AIU copies with explicit commit/wait, CTA barriers,
swizzled fragment reads and `m16n16k16` MMA. Time and occupancy estimates use
the selected PPU profile. Supply a matching `--backend-report` for the
allocated register budget, or set `--register-bytes-per-block N` for an
explicit override. Otherwise the frontend estimates peak live TIR bytes per
thread, then the native reader rounds this peak for the launched warps and
the profile's allocation units. The maximum across the kernel is applied to
each CTA and capped at the CU's register capacity. A capped CTA uses the
entire register budget of its CU until retirement. The log and report record
the rounded estimate, effective budget, CU capacity, and cap reason.
`--register-policy legacy` selects the historical budget.
V6 carries the raw register peak. V5 and later carry resource provenance,
conversion width per lane, typed work fields, and physical TSM offsets.
The native reader also accepts V1–V5.

`--jobs N` builds independent CTAs in parallel and streams them in launch order.
`--timeline-blocks 0,17` limits TSV output to those CTAs while simulating the
full DAG. The TSV separates `issue`, `issue_release`, and `end`. Its
`fu_service_cycles` column measures pipeline service occupancy, including
the front-end service of ordinary memory instructions. Cache waits and result
tails are outside this count. AIU and barriers have no ordinary FU service
entry. `--residency` saves the actual CU admit and retire events. `--report`
saves run status, binary and TIR hashes, inputs, the effective resource source,
and the profile, completion cycle, and per-cache counters, including runs
with zero compiled work. Invalid commands record a failure when the report
path can be identified uniquely and does not alias another file argument.
Sparse comparisons should reuse
identical indices across architectures.

To calibrate a particular conversion, add
`conversion.SRC.DST.PACK=COMPONENT ELEMENTS_PER_CYCLE TAIL_CYCLES` to the PPU
profile. `PACK` is the number of elements per lane in TIR. The configured rate
shares the chosen CU component (`SIMD` or `SFU`). Unspecified conversions
use the default SIMD rate. The backend report format is documented in
[Issue 004](docs/issue/004-deepseek-v41-ppu15-performance-fidelity.md#7-修复后的输入和验证口径).

For `tl.tix_ldmatrix_swzl`, mode 1 selects a 64-byte column panel and mode 0
selects a 128-byte panel. The importer handles transpose and block permutation
for a 16-byte-aligned bulk packet wholly inside one column panel. It decodes
the packet from the effective TSM address and mode. Plain non-transposed x4
loads use the row addresses supplied by the individual lanes. Allocation
and compact buffer declarations bound accesses through derived pointers.
Compiler-provided shared alignment requirements apply to the declared views.
The default profile models one 4-byte chunk per destination lane per request.
Different words on the busiest bank serialize, while reads within one word
share service. Each request takes the larger of its bandwidth service time and
its busiest bank's service time. The hardware bank ports, broadcast behavior and service grouping
still need measurement. [Calibration notes](docs/ppu-1.5-calibration.md)

The PPU profile can opt into a bank model for indexed TSM stores with
`tsm_write_bytes_per_lane`. The model assumes same-word service can merge.
`copy_coalescing=command` merges cache transactions within an AIU command,
while the default `subrequest` uses the existing subrequest coalescing domain.

The compressed device modules in `tests/data/tilelang` come from
`t-head/tilelang-for-sail` revision `cd65f13dbffffef1d72fed6620c74886cb1ab877`.
They include AIU-on/off GEMM, FP16 and BF16 copy, a two-dimensional FP32 copy,
FP32 add with full and partial output tiles, and a fused FP32 expression
`(X + Y) * (X - Y)` with FP16 output. In `tail_add_fp32.json.gz`,
273 elements span three 128-element tiles. The final tile has 17 active lanes.
The DAG and timeline share node IDs so each dependency can be checked against
its simulated issue and completion cycles. The TSV records command acceptance
in `issue` and the actual release of I edges in `issue_release`. For AIU loads,
`operands_read` marks when source data has returned and `end` marks when the
destination is visible. The TSV includes CU, FU instance, batch or copy
transaction count, and each ordinary TSM request's bytes and modeled penalty.

Run the smoke tests with `ctest --test-dir build --output-on-failure`. The
checked reference outputs are in
[`configs/h100/references.json`](configs/h100/references.json). To
re-run and compare those outputs, use:

```bash
python3 scripts/run_reference.py --build-dir build --verify
```

Run the measured H100 validation suite (8 GEMM and 6 FA3 cases) with:

```bash
python3 scripts/run_validation.py --build-dir build
```

It reports MAPE and Pearson correlation and writes the per-case report to
`validation/results/`. The v0.1.0 result snapshot is in
[`validation/v0.1.0.md`](validation/v0.1.0.md).

## License

The repository is distributed under the MIT license.
