# Lortex

A toy Lance v2.1 file reader built on top of Vortex libraries.

## Benchmark Results

Comparing Lance, Vortex, and Lortex on 1M rows per column type. Each benchmark runs for 10 seconds.
Tested on my Macbook Air M1.

### Full Scan (Sequential Read)

| Data Type  | Lance (ms) | Vortex (ms) | Lortex (ms) | Lortex vs Lance |
|------------|------------|-------------|-------------|-----------------|
| int32      | 3.08       | 0.32        | 0.58        | **5.35x faster** |
| float64    | 4.69       | 1.15        | 2.26        | **2.08x faster** |
| timestamp  | 4.45       | 1.86        | 1.69        | **2.63x faster** |
| str-low    | 7.14       | 0.72        | 1.30        | **5.47x faster** |
| str-high   | 9.70       | 7.41        | 17.77       | 1.83x slower |

### Random Access (Take 7 Rows)

| Data Type  | Lance (ms) | Vortex (ms) | Lortex (ms) | Lortex vs Lance |
|------------|------------|-------------|-------------|-----------------|
| int32      | 0.13       | 0.18        | 0.10        | **1.22x faster** |
| float64    | 0.13       | 0.21        | 0.11        | **1.21x faster** |
| timestamp  | 0.13       | 0.20        | 0.10        | **1.29x faster** |
| str-low    | 0.15       | 0.22        | 0.15        | 1.00x (same) |
| str-high   | 0.16       | 0.21        | 0.16        | **1.03x faster** |

**Notes:**
- **str-low**: Low cardinality strings (~100 unique values, dictionary encoded)
- **str-high**: High cardinality strings (unique per row)
- FSST decoder still needs some additional profiling/optimization to match Lance's performance.

## Running Benchmarks

```sh
# Run full benchmark suite
VORTEX_OPERATORS=1 cargo run --release --features bench --bin full-bench
```
