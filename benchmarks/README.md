# benchmarks

- `results/`: one JSON file per measured run, named `<date>_<time>_<machine>_<experiment>_<backend>_<precision>.json` and following the format in `docs/BENCHMARKING.md`. These are small and **are committed**, because every number in the README must trace back to one of them.
- `bench.toml`: harness settings (batch sizes, warm-up, minimum calls and seconds, repeats, shuffle seed, threads). Every value is copied into each results file.
- `python -m intent_router.bench.table` builds the README results table from `results/` (newest file per machine, backend and precision); `--check` fails if the README is out of date. Never edit table numbers by hand.
