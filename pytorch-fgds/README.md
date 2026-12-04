# pytorch-fgds

This directory contains `fgds_torch.py`, an FGDS checkpoint example, and benchmark scripts for performance comparison.

For a high-level overview and a minimal usage example, see [`../docs/fgds-pytorch.md`](../docs/fgds-pytorch.md).

## Integrating the FGDS API into PyTorch

`torch.cuda.fgds` only requires a loadable `libfgds.so`. `fgds_torch.py` declares the
required entry points with `ctypes` itself and loads the library lazily, so the
separate `fgds` Python package (`fgds.fgds_bind`) does **not** need to be installed.

1. Build and install `libfgds.so` as described in the repo top-level docs, and make sure the dynamic linker can find it (for example, install it into a system library path, or set `LD_LIBRARY_PATH`). `libfgds.so` also needs `liburing` at runtime.

2. Then integrate this directory's `fgds_torch.py` into PyTorch:
    - Copy `fgds_torch.py` from this directory into the PyTorch source tree and **rename** it to `fgds.py`:
        - `torch/cuda/fgds.py`
    - Edit `torch/cuda/__init__.py` in the PyTorch source tree and add the import:
        - `from . import fgds`

After that, you can use the FGDS API from Python via `from torch.cuda import fgds`.
`fgds.is_available()` reports whether `libfgds.so` can be loaded and exports the
expected symbols.

To use the module without modifying a PyTorch source tree, add this directory to
`sys.path` and `import fgds_torch` directly (the checkpoint demo does this as a
fallback).

### Verify the integration

After the two edits, paste this into a terminal to confirm the installed PyTorch (the
wheels) contains the modified code. It can be run from any directory; the only
requirement is that `python3` points to the modified PyTorch and `libfgds.so` is
loadable:

```bash
python3 - <<'PY'
import os, torch
from torch.cuda import fgds

path = os.path.realpath(fgds.__file__)
expected = os.path.join(os.path.dirname(torch.__file__), "cuda", "fgds.py")
assert path == os.path.realpath(expected), f"not loaded from PyTorch install: {path}"
assert fgds.is_available(), "libfgds.so not loadable"
print("OK:", path)
PY
```

The import proves `from . import fgds` was added, and the path check proves
`torch/cuda/fgds.py` exists in the installed PyTorch. `is_available()` only checks
`libfgds.so`; see [`../docs/fgds-pytorch.md`](../docs/fgds-pytorch.md) for a minimal
end-to-end example.

## Design of `fgds_torch.py`

The API mirrors `torch/cuda/gds.py`: `gds_register_buffer`, `gds_deregister_buffer`, and `GdsFile` correspond to `fgds_register_buffer`, `fgds_deregister_buffer`, and `FgdsFile`, and both file objects expose `load_storage` / `save_storage`. Keeping the usage consistent makes migration and comparative testing straightforward. See [`../docs/fgds-pytorch.md`](../docs/fgds-pytorch.md) for the full GDS mapping.

Behavior worth knowing:

- `libfgds.so` is loaded lazily; `is_available()` reports whether it is loadable and ABI-compatible.
- Sessions are per device: the first `FgdsFile` for a `device_id` runs `fgds_open`, the last one runs `fgds_close`. Buffers must be registered after the `FgdsFile` exists and are released when the last one closes.
- Operations on one device are serialized by a per-device lock; different devices run in parallel.
- Registered buffers must be 64 KiB-aligned with a length that is a positive multiple of 64 KiB.

Implementation details, including the binding, session, and threading internals, are documented in the module, class, and method docstrings in `fgds_torch.py`.

## Checkpoint Read/Write Demo

`example/checkpoint_demo.py` is a minimal end-to-end example that:

1. builds a synthetic `state_dict`;
2. serializes it with `torch.save` into standard PyTorch checkpoint bytes;
3. writes those bytes to disk with `FgdsFile.save_storage`;
4. reads them back with `FgdsFile.load_storage`;
5. validates the result byte-for-byte, with sha256, and with native `torch.load`.

Requirements:

- Linux with a loadable `libfgds.so` and the `fgdsfs` kernel module;
- a filesystem that supports `O_DIRECT` (not tmpfs);
- Python >= 3.8 (`fgds_torch.py` uses `from __future__ import annotations`);
- numpy (used when copying read-back bytes from GPU to host).

Run from the repository root:

```bash
python3 pytorch-fgds/example/checkpoint_demo.py \
    --path /data/fgds_checkpoint_demo.pt \
    --size-mb 256 \
    --dtype float16 \
    --device-id 0 \
    --chunk-mb 64
```

The demo uses `torch.save` bytes and therefore serializes on the CPU side. It
proves that the FGDS API can read and write a real PyTorch checkpoint, but it is
not the pure GPU-direct performance path. For direct GPU tensor storage I/O, see
`benchmark/bench_fgds_pytorch.py`.

For the multi-chunk and tail-read path, run the demo again with
`--chunk-mb 1`.

## Benchmark Directory

The `benchmark/` directory compares performance across different I/O paths (default test file size: 10GB):

- `bench_fgds_pytorch.py`
    - Benchmarks file write/read performance of `torch.cuda.fgds`.
    - Each round runs one write + one read, and prints per-round and average latency/bandwidth.

- `bench_gds_pytorch.py`
    - Benchmarks write/read performance of `torch.cuda.gds` (cuFile path).
    - Each round runs one write + one read, and prints per-round and average latency/bandwidth.

- `bench_posix_pytorch.py`
    - Benchmarks two ordinary file paths:
      - `torch.save` / `torch.load` (page-cache path)
      - `direct-io` (`O_DIRECT` raw I/O path)
    - Prints per-round and average latency/bandwidth, and performs read-back consistency checks.

- `bench_checkpoint_io.py`
    - Stage-1 checkpoint I/O comparison: FGDS GPU-direct vs pageable CPU staging (`O_DIRECT`) vs `torch.save`.
    - Uses a single contiguous `uint8` payload (default 2048 MiB) and runs three paths, writing `.fgds`, `.cpu`, and `.torch` files from the `--path` prefix.
    - FGDS and CPU staging are measured in steady state; `torch.save`/`torch.load` is measured cold. Page cache is evicted before reads via `posix_fadvise(DONTNEED)` (best-effort).
    - Reports per-path median/min/max/stdev latency and GiB/s, plus write/read/round-trip speedups versus each baseline.
    - Verifies results (file sha256 for FGDS/CPU, tensor equality for all paths) and can export structured results with `--json`.
    - This is a demo-grade performance proof covering the checkpoint data plane only, not a production benchmark.

- `common.py`
    - Shared configuration and helpers (for example test file path, test size, argument parsing, and chunked consistency checks).

- `run_all_io_tests.sh`
    - Runs `bench_fgds_pytorch.py`, `bench_gds_pytorch.py`, and `bench_posix_pytorch.py` sequentially, with a `sleep 3` between scripts.
    - Does not run `bench_checkpoint_io.py`, which takes flag-style arguments; run it separately as shown below.

## Usage

Before running FGDS-related benchmarks, make sure `libfgds.so` is loadable and `fgds_torch.py` has been integrated into the PyTorch build in use (`torch.cuda.fgds` is importable). The `fgds` Python package is not required.

Enter the benchmark directory first:

```bash
cd benchmark
```

Run a single benchmark (arguments: `GPU_ID` `NUM_ROUNDS`):

```bash
python3 bench_fgds_pytorch.py 0 3
python3 bench_gds_pytorch.py 0 3
python3 bench_posix_pytorch.py 0 3
```

Run all benchmarks:

```bash
./run_all_io_tests.sh 0 3
```

### Checkpoint I/O benchmark

`bench_checkpoint_io.py` uses flag-style arguments instead of the positional `GPU_ID NUM_ROUNDS` form. Run it with all defaults (2048 MiB, 3 rounds, 1 warmup, `--baseline torch,posix`, mode `both`, no JSON):

```bash
python3 bench_checkpoint_io.py
```

Common options:

```bash
python3 bench_checkpoint_io.py \
    --path /data/ckpt_bench_4g \
    --size-mb 4096 \
    --chunk-mb 64 \
    --device-id 0 \
    --mode both \
    --baseline torch,posix \
    --rounds 3 \
    --warmup 1 \
    --evict-cache always \
    --json /tmp/ckpt_bench_4g.json
```

- `--path` is a prefix; the script creates `<prefix>.fgds`, `<prefix>.cpu`, and `<prefix>.torch`.
- `--mode` selects `write`, `read`, or `both`; `--baseline` accepts a comma-separated subset of `torch,posix`.
- `--size-mb` and `--chunk-mb` must be multiples of 64 KiB (the defaults are).
- Files are removed after the run unless `--keep-file` is passed.
