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
