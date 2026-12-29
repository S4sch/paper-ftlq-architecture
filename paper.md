# FTLQ: Sub-Second Ahead-of-Time Circuit Specialization, 64-Amplitude FTL-RAM Tiles, and Dual-Socket NUMA-Sharded 36-Qubit Simulation on Commodity CPUs

**Authors:** Sascha (`S4sch`) & FTLQ Contributors  
**Date:** December 2026  
**Code & Artifacts:** [https://github.com/S4sch/ftlq](https://github.com/S4sch/ftlq) · [https://github.com/S4sch/paper-ftlq-architecture](https://github.com/S4sch/paper-ftlq-architecture)

---

## Abstract

Large-scale full-statevector quantum simulation on CPU servers is fundamentally memory-bandwidth and memory-capacity bound: a 35-qubit statevector in IEEE `fp64` requires 512 GiB (exceeding a single 504 GiB Xeon socket), and 36 qubits requires 1,024 GiB. Furthermore, mainstream simulators pay significant runtime dispatch overhead per gate pass because compiling circuit-specialized native code with GCC or Clang takes 15–26 seconds—far longer than the simulation itself.

We present **FTLQ**, a zero-dependency C++23 AVX-512 quantum simulation framework built around four co-designed systems techniques:
1. **64-Amplitude FTL-RAM Block Floating-Point Tiles (`BFP-32/24/16`) & EVEX Non-Temporal Streaming Stores:** Compressing DRAM statevectors down to `8.125`, `6.125`, or `4.125 B/amp` while decompressing into L1/L2 cache to execute fused gate passes at full `fp64`/`fp32` precision, paired with Pass-0 EVEX `vmovntdq`/`vmovntpd`/`vmovntps` streaming stores (enabled by an upstream codegen fix we contributed to the Faster-Than-Light Compiler, `rysana-os/ftlc#930`, achieving a `6.05×` streaming microbenchmark speedup).
2. **Simultaneous Dual-Socket Top-Qubit NUMA-Local Sharding (`--numa-split`):** Pinning `q_{n-1}=0` to NUMA Node 0 and `q_{n-1}=1` to NUMA Node 1 via `SYS_mbind` across 128 threads, so all intra-half gate passes read and write exclusively from local DDR4 channels with near-zero cross-socket UPI traffic.
3. **Sub-Second Ahead-of-Time (AOT) Circuit Specialization via `FTLC 0.5.3`:** Compiling our entire 9-file C++23 framework in `0.164 s` (`137×–158×` faster than Clang 20 and GCC 14) and generating bespoke per-circuit AVX-512 binaries in `~0.105–0.109 s`.
4. **FTL-ADP Adaptive Dynamic Precision (`ZERO / CONST / BFP16 / HI32`):** Per-tile precision escalation that skips `99.91%` of zero tiles and delivers `84,000×` higher `P1` accuracy than uniform `bfp16` on structured quantum states.

On a single GPU-less HPE ProLiant DL380 Gen10 Plus (2× Intel Xeon Platinum 8352Y, 64C/128T, 1.0 TiB DDR4-3200), FTLQ runs a 32-qubit dense driven spin bath (`--bfp32 --numa-split`, 13-digit `P1`) in **`4.022 s`** (**`12.3×` faster than Qiskit Aer's `49.6 s`**), a 32-qubit variational ring in **`1.72 s`**, and completes a live **36-qubit dense simulation (`68.7` billion amplitudes, `264 GiB`) in `72.80 s`** (`8.22 s` per warm pass, `norm = 1.0000021`). Alongside FTLQ, our stress testing uncovered and fixed real scaling and memory bugs upstream in PennyLane Lightning (`#1506`), PyMatching (`#205`), and Qiskit Aer (`#2562`).

---

## 1. The Four Bottlenecks of CPU Statevector Simulation

A general $n$-qubit pure state $|\psi\rangle \in \mathbb{C}^{2^n}$ stores $2^n$ complex amplitudes. Because single- and two-qubit quantum gates perform only ~6–12 floating-point operations per amplitude loaded and stored, statevector simulation has an arithmetic intensity well below 1 FLOP/byte—placing it deep in the **memory-bandwidth-bound** regime of the roofline model.

```mermaid
flowchart LR
    A["Quantum Circuit (QASM 2/3 or Python)"] --> B["Pass Planner & L1/L2 Gate Fusion"]
    B --> C{"Backend Dispatch"}
    C -->|"Clifford+T"| D["Exact Ring Z[w8, 1/2] (0.0 drift)"]
    C -->|"AOT Mode (0.11s)"| E["FTLC C++23 Codegen -> Bespoke AVX-512 Binary"]
    C -->|"Runtime Mode"| F["FTL-RAM 64-Amp Tiles (BFP-32/24/16, ADP)"]
    E --> G["NUMA Node 0 (q_{n-1}=0, 64T)"]
    E --> H["NUMA Node 1 (q_{n-1}=1, 64T)"]
    F --> G
    F --> H
```

On dual-socket commodity servers (e.g., 2× Xeon Platinum 8352Y, 8 DDR4-3200 channels per socket, 504 GiB usable per NUMA node), four concrete cliffs emerge between 28 and 36 qubits:
1. **DRAM Capacity Cliff:** 35 qubits in `fp64` requires 512 GiB (overflowing a single 504 GiB socket into remote NUMA traffic), and 36 qubits requires 1,024 GiB (exceeding total system RAM).
2. **Simultaneous Multi-Pass DRAM Traffic:** Naively applying 100 gates streams the entire 64–256 GiB statevector across DRAM 100 times; even with basic fusion, cross-socket NUMA traffic halves effective bandwidth.
3. **Read-For-Ownership (RFO) Write Waste on Pass 0:** Initializing or writing a fresh statevector via normal stores (`vmovapd`) forces the CPU cache hierarchy to first *read* every 64-byte zero cache line from DRAM before overwriting it—wasting 33–50% of memory bandwidth.
4. **Slow Compilation Blocking AOT Specialization:** Specializing gate loops at compile time eliminates branch prediction misses and runtime gate dispatch, but GCC 14 (`25.92 s`) and Clang 20 (`22.47 s`) are too slow for interactive per-circuit specialization.

---

## 2. Core Systems Innovations

### 2.1 FTL-RAM: 64-Amplitude Cache-Blocked Tiles (`BFP-32 / BFP-24 / BFP-16`)
Instead of storing independent exponents for every complex scalar in DRAM, FTL-RAM partitions the statevector into contiguous **64-amplitude tiles** (matching AVX-512 8-wide vectors and L1/L2 cache line geometry). Each tile stores a single shared `fp64` block exponent/scale plus quantized mantissas:
- **`--bfp32` (`8.125 B/amp`):** `int32` real/imag mantissas + 1 `fp64` scale per 64 amps. Halves DRAM footprint vs. `fp64` (35q = `260 GiB`, fits on 1 socket!) while preserving **~13 significant digits** of expectation values (`P1`).
- **`--bfp24` (`6.125 B/amp`):** 24-bit packed mantissas + 1 `fp64` scale. Fits **36 qubits on a single 504 GiB socket (`392 GiB`)** with **~10 significant digits** of `P1`.
- **`--bfp16` (`4.125 B/amp`):** `int16` mantissas + 1 `fp64` scale. Fits **36 qubits in `264 GiB`** (4× less RAM than `fp64`) for maximum DRAM throughput.

Crucially, **all gate arithmetic happens inside L2/L1 cache at full `fp64` (or `fp32` for `bfp16`) precision**: a 512 KiB L2 block is decompressed once, has dozens of fused low-qubit gates applied simultaneously inside L1/L2 cache, and is re-quantized back to DRAM only once per pass.

### 2.2 Pass-0 EVEX Non-Temporal Streaming Stores & Upstream FTLC Fix
During Pass 0 (generating the initial populated statevector from $|0\rangle^{\otimes n}$), FTLQ bypasses cache allocation completely using AVX-512 EVEX non-temporal stores (`vmovntdq` / `vmovntpd` / `vmovntps`). While integrating this with `ftlc 0.5.3`, we discovered that FTLC lowered `_mm512_stream_*` intrinsics to regular caching stores; we patched FTLC's x86-64 EVEX backend ([S4sch/ftlc@6792c06](https://github.com/S4sch/ftlc/commit/6792c06), upstream issue [rysana-os/ftlc#930](https://github.com/rysana-os/ftlc/issues/930)), verified bit-identical `stage2 == stage3` bootstrap, and measured a **`6.05×` speedup** on `stream-stores.cpp`.

### 2.3 Simultaneous Dual-Socket NUMA-Local Sharding (`--numa-split`)
To harness both sockets (16 DDR4 channels, 128 hardware threads) without NUMA thrashing, `--numa-split` shards the statevector strictly along the most-significant qubit $q_{n-1}$:
- **Half 0 ($q_{n-1} = 0$):** Allocated and bound via Linux `SYS_mbind` (`MPOL_BIND`) exclusively to **NUMA Node 0** (64 threads pinned to Socket 0).
- **Half 1 ($q_{n-1} = 1$):** Bound exclusively to **NUMA Node 1** (64 threads pinned to Socket 1).

Every gate on qubits $0 \dots n-2$ executes **100% locally** on both sockets in parallel—simultaneously saturating all 16 memory channels with zero cross-socket UPI traffic. Only gates targeting $q_{n-1}$ cross the interconnect, and our pass planner batches those together so cross-socket traffic occurs at most once per entangling sweep. Bit-identical correctness against single-socket execution was verified via byte-for-byte `cmp` at 20 qubits.

### 2.4 Sub-Second AOT Circuit Specialization (`ftlq specialize`)
Using `ftlc 0.5.3`, compiling our entire 9-file modular C++23 AVX-512 framework takes **`0.164 s`** (vs. `22.47 s` Clang 20 and `25.92 s` GCC 14 — **`137×–158×` faster**). This makes per-circuit Ahead-of-Time specialization practical interactively: `ftlq specialize` pre-solves the pass fusion plan (`0.0004 s`), emits a zero-branch C++23 source file with hardcoded gate matrices and qubit masks, and compiles it in **`0.105–0.109 s`** with zero compiler warnings.

### 2.5 FTL-ADP Adaptive Dynamic Precision (`--adp`) & Zero-Copy $\rho_{01}$
FTL-ADP assigns each 64-amplitude tile one of four dynamic modes: `ZERO` (`0 B` stored—skipped completely), `CONST` (`16 B` exact `fp64` scalar when all 64 entries are identical), `BFP16`, or `HI32` (`BFP32` automatic promotion whenever tile dynamic range or phase sensitivity demands high precision). On structured/peaked states, FTL-ADP skips **`99.91%` of zero tiles** and delivers **`84,000×` better `P1` accuracy** than uniform `bfp16`. In addition, `--rho01` computes any 2-qubit $4 \times 4$ reduced density matrix in-place with zero statevector cloning (solving Qiskit Aer PR `#718`) and promotes `float32` probability reductions to AVX-512 `fp64` (solving Qiskit Aer `#2535`).

---

## 3. Experimental Evaluation

All benchmarks were executed on an **HPE ProLiant DL380 Gen10 Plus** (2× Intel Xeon Platinum 8352Y Ice Lake-SP, 64 cores / 128 threads, AVX-512, 1.0 TiB DDR4-3200 split 504 GiB/socket, Linux, zero GPUs) and cross-verified against Qiskit Aer `0.18.4` (`fp64`).

### 3.1 Compiler Build-Time Comparison (9 Modular C++23 AVX-512 Files)
| Compiler | Full Clean Build Time | Speedup vs. GCC 14 | Warnings |
| :--- | :---: | :---: | :---: |
| GCC 14 (`-O3 -march=icelake-server`) | `25.92 s` | `1.0×` | 0 |
| Clang 20 (`-O3 -march=icelake-server`) | `22.47 s` | `1.15×` | 0 |
| **Patched FTLC `0.5.3` (`+ EVEX stream fix`)** | **`0.164 s`** | **`158×`** | **0** |

### 3.2 Large-Scale Statevector Benchmarks (32–36 Qubits)
| Benchmark | Qubits | Amplitudes | Backend / Mode | RAM | Wall Time | Accuracy / Verification |
| :--- | :---: | :---: | :--- | :---: | :---: | :--- |
| Dense Driven Spin Bath | 32 | `4.29B` | Qiskit Aer `fp64` (baseline) | `64 GiB` | `49.6 s` | Reference `fp64` |
| Dense Driven Spin Bath | 32 | `4.29B` | **FTLQ `--bfp32 --numa-split` (128T)** | `32.5 GiB` | **`4.022 s`** (warm) | **~13-digit `P1`** (`12.3×` vs Aer) |
| Dense Driven Spin Bath | 32 | `4.29B` | **FTLQ AOT `--bfp16` (1 socket, 64T)** | `16.5 GiB` | **`4.03 s`** (`+0.11 s` compile) | **`12.3×` vs Aer** |
| Variational Ring (Lightning `#1487`) | 32 | `4.29B` | **FTLQ AOT `--bfp16` (1 socket)** | `16.5 GiB` | **`1.72 s`** | Verified unitarity |
| Variational Ring (Lightning `#1487`) | 32 | `4.29B` | **FTLQ AOT `--bfp24` (1 socket)** | `24.5 GiB` | **`3.45 s`** | ~10-digit `P1` |
| Dense Driven Spin Bath | **35** | **`34.36B`** | **FTLQ `--bfp16` (1 socket, 64T)** | `132 GiB` | **`35.0 s`** | Single-socket 35q |
| **Dense Driven Spin Bath** | **36** | **`68.72B`** | **FTLQ `--bfp16 --numa-split` (128T)** | **`264 GiB`** | **`72.80 s`** (`8.22 s`/warm pass) | **`norm = 1.0000021`** |

### 3.3 Accuracy Verification Against Qiskit Aer (`fp64`)
- **OpenQASM 3.0 QAOA MaxCut:** max amplitude error **`8.18e-17`** vs. Qiskit Aer `fp64`.
- **Zero-copy reduced density matrix (`--rho01`, Aer PR `#718`):** max entry error **`8.88e-16`** vs. Qiskit Aer.
- **Finite-bath trace distance (Aer `#2320`):** Aer MPS truncation bias `2.03e-3` vs. FTLQ **`1.33e-15`**.
- **17q & 23q coherent-noise QEC circuits (`FTLQ-QEC`):** matched Qiskit Aer `fp64` to **`5.31e-20`** and **`1.08e-19`** (`4.7×` faster at 23q).

---

## 4. Real-World Impact: Upstream Open-Source Bug Fixes

Building and stress-testing FTLQ at 32–36 qubits led directly to three verified upstream pull requests across major quantum computing libraries:
1. **[PennyLaneAI/pennylane-lightning#1506](https://github.com/PennyLaneAI/pennylane-lightning/pull/1506)** (fixes `#1487` & `#1489`): Fixed 32-bit `1U << num_qubits` shift overflows across 9 AVX-common gate kernels, `GateImplementationsLM.hpp`, and `LightningSimulator.cpp`, plus clamped OpenMP thread explosion (`32,768` threads at 32q) and promoted `omp_innerProdC` reduction to `std::complex<double>`—verified live at 32 qubits (`64 GiB`) with `3.33e-16` / `0.000e+00` errors.
2. **[oscarhiggott/PyMatching#205](https://github.com/oscarhiggott/PyMatching/pull/205)** (closes `#168`): Added reusable `Mwpm::edges_buffer` eliminating ~9 heap allocations per shot in two-pass correlated MWPM decoding (`~6.0%` faster on `d=13` rotated surface code, `116/116` ASan+UBSan tests passing).
3. **[Qiskit/qiskit-aer#2562](https://github.com/Qiskit/qiskit-aer/pull/2562)** (fixes `#2380`): Propagated `matrix_product_state_max_bond_dimension` into `MPSSizeEstimator` with `uint64_t` overflow guards (fixing false `20,481 MB` / petabyte OOM rejections on capped 40–100q MPS Trotter circuits).

---

## 5. Limitations and Future Work

- **Precision–Memory Tradeoff:** `bfp16` (`4.125 B/amp`) trades mantissa bits (`norm = 1.0000021` at 36q) for 4× memory compression; applications requiring >12 digits of precision should use `--bfp32` (`8.125 B/amp`) or `--fp64`, and Clifford+T circuits should use our lossless exact algebraic ring `--exact` (detailed in our companion paper [S4sch/paper-ftlq-exact-algebraic](https://github.com/S4sch/paper-ftlq-exact-algebraic)).
- **Hardware Scope:** Current SIMD kernels target x86-64 AVX-512; ARM SVE and GPU ports remain future work.
- **Multi-Node Scaling:** Extending top-qubit NUMA sharding to RDMA/MPI clusters is a natural next step toward 38–40 qubits.

---

## References
1. Qiskit Aer (`0.18.4`), IBM Quantum, [https://github.com/Qiskit/qiskit-aer](https://github.com/Qiskit/qiskit-aer).
2. PennyLane Lightning, Xanadu Quantum Technologies, [https://github.com/PennyLaneAI/pennylane-lightning](https://github.com/PennyLaneAI/pennylane-lightning).
3. O. Higgott & C. Gidney, *Sparse Blossom: correcting a million errors per core second with minimum-weight matching*, Quantum 9, 1600 (2025).
4. FTLC (Faster-Than-Light Compiler `0.5.3`), [https://github.com/rysana-os/ftlc](https://github.com/rysana-os/ftlc).
5. Sascha (`S4sch`), *FTLQ: Faster-Than-Light Quantum Simulator*, [https://github.com/S4sch/ftlq](https://github.com/S4sch/ftlq) (2026).
