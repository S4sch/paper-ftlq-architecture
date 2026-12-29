# FTLQ: Sub-Second AOT Circuit Specialization, Tile-Blocked FTL-RAM, and Dual-Socket NUMA-Sharded 36-Qubit Simulation on Commodity CPUs

**Technical Preprint & Reproducibility Repository**  
*Built on [S4sch/ftlq](https://github.com/S4sch/ftlq) and [S4sch/ftlc](https://github.com/S4sch/ftlc) (`ftlc 0.5.3` + EVEX streaming-store patch)*

- **Read directly on GitHub:** [paper.md](paper.md)
- **arXiv-ready LaTeX source:** [paper.tex](paper.tex)
- **BibTeX citation:** [CITATION.bib](CITATION.bib)
- **Reproduce benchmarks:** `./reproduce.sh` (requires [S4sch/ftlq](https://github.com/S4sch/ftlq))

## Key Verified Highlights
| Metric | Baseline | **FTLQ** | Gain |
| :--- | :---: | :---: | :---: |
| 9-file C++23 AVX-512 full build | `22.47 s` Clang 20 / `25.92 s` GCC 14 | **`0.164 s`** (`ftlc 0.5.3`) | **`137×–158×` faster** |
| Per-circuit AOT C++23 compile | `15–19 s` (GCC 14) | **`0.105–0.109 s`** (`ftlc 0.5.3`) | **`~150×` faster** |
| 32q dense driven bath (`--bfp32 --numa-split`, 13-digit `P1`) | `49.6 s` (Qiskit Aer) | **`4.022 s`** (warm, 128T) | **`12.3×` faster** |
| 32q variational ring (`--bfp16` AOT, 1 socket) | Crashes PennyLane `#1487/#1489` | **`1.72 s`** | **Verified live** |
| **36-qubit dense statevector (`68.7B` amps, `264 GiB`)** | Requires `1,024 GiB` in `fp64` | **`72.80 s`** (`8.22 s`/warm pass, `norm=1.0000021`) | **Fits 1 CPU server** |
| Upstream `ftlc` EVEX `vmovntdq/pd/ps` fix (`#930`) | `1×` (RFO cache-line alloc) | **`6.05×`** (`stream-stores.cpp`) | **`6.05×` faster** |

## Related Repositories & Companion Papers
- Core Framework: **[S4sch/ftlq](https://github.com/S4sch/ftlq)**
- Companion Paper 2 (Lossless Exact Algebraic Backend): **[S4sch/paper-ftlq-exact-algebraic](https://github.com/S4sch/paper-ftlq-exact-algebraic)**
- Companion Paper 3 (34q Coherent-Noise QEC & Soft-IQ Decoding): **[S4sch/ftlq-qec](https://github.com/S4sch/ftlq-qec)**
- Upstream Compiler Fix: **[S4sch/ftlc](https://github.com/S4sch/ftlc/tree/fix/evex-stream-stores)** ([rysana-os/ftlc#930](https://github.com/rysana-os/ftlc/issues/930))
