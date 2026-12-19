# Measuring decode on a shared Mac

Run from the repository root after packing the weights. `make bench-verify`
loads 270 MiB of real projection and expert weights instead of touching all
40 layers. It measures GPU microseconds per operation for batches of 2 through 8,
using disjoint experts for each token. It cannot measure generation
speed or acceptance rates.

For Q4 batches of 5 through 8 the two columns compare inline zero-point
sums with a separate reduction followed by GEMV. Timing includes both
dispatches in the second column. A separate untimed trial uses mixed
exponents and checks that the maximum absolute error stays below 1e-5.
Splitting the reduction can change floating-point rounding. The engine
limits reuse to the final greedy vocabulary projection and repeats that
projection with inline sums if any top-two margin is at most 0.001.
Earlier layers and sampling retain the original reduction.

To compare two shader files, use `make bench-verify CANDIDATE=/path/to/kernels.metal`.
The first column uses the current source and the second uses the candidate,
with the same inline versus precomputed distinction for Q4 batches 5–8.
The harness alternates order, discards the first pair, reports the median of
seven timings and checks the final output of each 16-operation run byte for byte.
The projection uses rows of the output matrix with the same shape as the
GDN input projection.

## Resource limits for experiments

`make bench-verify` runs the test through `build/bench_guard`. To apply the
same limits to a short full-model test when there is enough memory, use

```sh
make all build/bench_guard
./build/bench_guard ./build/qwen4_m5 --bench -n 96 -t 0
```

The wrapper runs the command with nice +10 and polls macOS every 200 ms.
It stops the child at elevated memory pressure, serious thermal state,
system swap growth over 256 MiB, or 30 seconds. A stopped benchmark is
incomplete. The guard reacts to system signals and cannot prevent a brief
pressure spike or guarantee that other applications remain responsive.
The full model still needs around 10.7 GiB of Metal buffers. Avoid full runs
while other applications are using most of the unified memory.

## Layer-by-layer target verification

`make bench-layers` runs all 40 layers with a shared 288 MiB weight buffer.
Each layer reads its large tensors once, prefills a common prefix, then
verifies the same continuation at five batch sizes. The last eight input
tokens are the continuation. It checks the greedy token IDs at all shared
positions against the eight-token pass. To supply your own text (10–256
tokens) and optionally an alternate shader file, run

```sh
./build/bench_guard ./build/bench_layers "A CPU and GPU can share memory. This makes it possible to" src/kernels.metal
```

The test reads about 10 GB from disk in a single sweep. It uses the same
target kernels as the resident engine but omits drafting and state commits.
GPU timings exclude disk reads and include separate submissions per layer.
Use them to diagnose kernel costs only. The profiler shares recurrent
storage across layers and checks each GDN layer twice on the same four-row
input. The final state and residuals must match byte for byte when the
preceding four updates are applied separately or during verification.
The Q4 hyper-connection up projection splits batches of six or more into
groups of two to four rows. The harness also compares that result against
the original single dispatch byte for byte for every size from 6 to 12.
These extra checks are excluded from the reported times.

## Partial acceptance

Run `make bench-recurrent` to measure a partial commit followed by four
rows of delta updates on all 30 GDN layers. It alternates the two schedules
over 16 timed pairs, after three warmups, and checks the final layer state.
It uses synthetic rows and measures elapsed time including command submission
and synchronization. It excludes projections, MoE, draft generation and
sampling. The speed ratio applies only to this part of a rejected draft.

Short prefixes stay in the existing verification buffers. The next fast
verification can replay up to four accepted rows, subject to the 12-row
capacity. Longer prefixes, switching to single-token decode or prefill, and
growing the buffers all trigger a separate state update. Reset discards
pending rows.

## Expert reuse during generation

Add `--bench-routes` to `--bench` or `--bench-suite` to count the experts
selected for each fast verification batch (2–12 rows). For example, when
the Mac has sufficient memory for the resident model, run

```sh
./build/bench_guard ./build/qwen4_m5 --bench -n 96 -t 0 --bench-routes
```

Each layer records its eight choices per input row. A repeated selection
within that layer and batch contributes to the reuse percentage. A distinct
expert counts as discarded only if **all** its rows were rejected. The same
expert in the next batch is counted again. Single-token fallback and larger
copy batches are excluded. The counter reads existing GPU outputs after
verification. Its CPU bookkeeping is included in elapsed decode time, so
omit the flag for speed comparisons.

For batches of 2–12 rows, verification submits a fixed grid of eight
expert slots per row. The bucket kernel packs distinct expert IDs at the
front and marks unused slots with ID 256. Both projections exit before
loading weights for those slots. A repeated expert still processes all its
selected rows. This removes both indirect dispatches per layer. Both Q2
projections unpack the weights once for all rows that use that expert.
The down projection computes eight output rows per SIMD group.

These counts describe the selected weights. Actual memory traffic also
depends on cache hits and how often a kernel reloads a shared expert.

### Hybrid draft length

A suffix match of four or five tokens now proposes at most three tokens
in hybrid mode. This keeps the verification batch at four rows or fewer.
If the copied phrase continues, a match of at least six tokens still
permits seven proposals. Pure n-gram mode and long copy mode retain their
previous caps.

On a staged replay of the 95 decode positions from the open-ended technical
prompt, this reduced the rows verified from 148 to 140 across 45 batches.
Distinct layer-expert pairs used exclusively for rejected rows fell from
7,989 to 7,114. All 95 greedy predictions agreed with the saved v11 IDs
in both runs. This replay used previously captured hidden states for draft
generation and loaded target weights layer by layer. It does not measure
end-to-end throughput.

## Bounded expert cache

For an end-to-end run on a busy machine, start with a small cache.

```sh
make all build/bench_guard
./build/bench_guard ./build/qwen4_m5 --bench -n 96 -t 0 --expert-cache 64 --bench-ids
```

With Q2_G128 weights, `--expert-cache N` keeps N experts per layer
(8–256). Each extra slot across all layers costs 33.75 MiB. After routing,
the CPU loads missing weights with uncached reads and remaps expert IDs
without changing their order or scores. Oversized batches share one overflow buffer across layers. It grows to
fit the distinct experts in the batch, up to 216 MiB. The engine releases
the buffer after batched prefill and allocates it on demand during decode. The cache survives prompt resets.
Omit this option for resident execution. Stage profilers need resident weights.

On the M5 Air, 112 slots used 6.04 GiB of Metal allocations and gave
45.44 tok/s on the technical prompt. All 96 output IDs matched the saved
v11 greedy run. The 95 timed tokens included 510.8 ms of expert reads
(2,191 misses across 29,301 distinct requests summed over layer batches).
The resident v11 reference was 73.57 tok/s. The cache trades throughput
for memory headroom. A 144-slot test triggered the memory guard on the same
machine. Available headroom varies with other applications.
