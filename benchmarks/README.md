# Measuring decode on a shared Mac

Run from the repository root after packing the weights. `make bench-verify`
loads 216 MiB of real projection and expert weights instead of touching all
40 layers. It measures GPU microseconds per dispatch for batches of 2, 3, 4
and 6, using disjoint experts for each token. It cannot measure generation
speed or acceptance rates.

To compare two shader files, use `make bench-verify CANDIDATE=/path/to/kernels.metal`.
The first column is the current source and the second is the candidate.
The harness alternates order, discards the first pair, reports the median of
seven timings and checks the final output of each 16-dispatch run byte for byte.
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
Use them to diagnose kernel costs only. The 0.68 GiB of Metal allocations
observed in this test applies only to the profiler.
