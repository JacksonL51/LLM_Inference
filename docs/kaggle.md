# Running benchmarks on Kaggle

1. Push your changes to GitHub. The notebook clones `main`; to run a branch that is
   not merged yet, set `BRANCH` in the clone cell to that branch name.
2. On kaggle.com: **Create → New Notebook → File → Import Notebook**, and upload
   `notebooks/kaggle_phase1.ipynb`.
3. Sidebar → **Session options**:
   - Accelerator: **GPU T4 x2**. Avoid P100: Triton (Phase 3 on) doesn't support it.
   - Internet: **On** (requires a phone-verified account).
4. **Run All**. It clones the repo, runs the tests, benchmarks both baselines,
   and shows the charts and latency table inline.
5. Download `phase1_results.zip` from the **Output** panel and unzip it into
   `bench/results/` locally (that folder is gitignored; copy numbers you want to keep
   into `docs/results.md`).

To re-run after pushing new code, just Run All again: the clone cell does a
`fetch` + `reset --hard` to the latest `main`.

## Notes on the numbers

- Only one of the two T4s is used (`cuda:0`).
- L2 is flushed between timed calls, so M=1 results reflect DRAM reads, not cache
  hits. Pass `--no-flush-l2` to compare.
- T4 peak DRAM bandwidth is taken as 320 GB/s for `pct_peak_bw`.
- Kaggle T4s can clock down when hot; if numbers look noisy, re-run and compare
  `p10_ms` / `p90_ms`.
- Baseline B' (`unpack_fp16_compiled`) runs by default on GPU. Its first call per
  layer shape compiles a Triton kernel (a few seconds each), outside the timed runs.
  Use `--no-compile` to skip it.
