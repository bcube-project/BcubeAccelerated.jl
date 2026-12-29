# BcubeAccelerated
test test

## CUDA assembly benchmarks

For non-draft pull requests, open the JuliaGPU Buildkite check from GitHub
and look for **CUDA benchmarks vs main**. Approved forks use the existing
`ci/pr-*` relay. Add `[skip benchmarks]` to the commit message to opt out.

To reproduce locally with Julia 1.10, CUDA, Git and tar, run from the repo root:

```sh
git fetch origin main
julia --startup-file=no benchmark/compare.jl
```

Use `--covo-size` and `--transport-size` independently or together. Each
accepts a single integer or a strictly increasing comma-separated list of
integers of at least 2. Each value counts points per direction, so 33 means
33 × 33 points (32 × 32 cells). An omitted option defaults to 129 for that case.

For example, after the fetch, run four COVO meshes and two transport meshes:

```sh
julia --startup-file=no benchmark/compare.jl --covo-size=33,65,129,257 --transport-size=33,65
```

Both versions run each requested case and mesh size once. The report shows
one row per case and size, giving six rows in this example.

The script uses the fetched commit (`FETCH_HEAD`) and the working tree in
separate Julia processes on the same GPU. It clones Bcube.jl once from
GitHub at the tip of `main`, uses that checkout for both runs and prints its
commit in the report. Both runs use the working tree's test
workloads and resolve dependencies from the test project. Each run checks
finite, nonzero and repeatable results before timing the same cases for up to
100 synchronized assemblies with BenchmarkTools. The script compares the COVO
residual and both transport vectors against main using Julia's default `≈`
tolerance before publishing timings. Positive changes in median time mean slower
assembly. Timing differences are informational.

- COVO uses a quadrilateral mesh with volume, interior and periodic fluxes,
  including allocation of the residual.
- Linear transport uses a fixed state and inflow,
  including buffer resets and all volume and face contributions.

Mesh setup, compilation, mass matrices, solves and time integration are
outside the timings. GPU model and package versions appear in the job log.
