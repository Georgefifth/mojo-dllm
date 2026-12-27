# Contributing

Thanks for looking. mojo-dllm is small on purpose: a dLLM inference core, not
a serving framework. Changes that make a forward pass faster, a format better
supported, or a number better verified are the ones that land.

## Finding something to work on

Task issues carry one difficulty label and one or more area labels. The
[roadmap](https://github.com/dllm-labs/mojo-dllm/issues/45) lists the open
work and what blocks what.

| Label | What it means |
|---|---|
| `easy` | A small change with the lines and the commands named, such as a text fix or two flags. |
| `medium` | The code is short and the work is in the tests, a fixture or a measurement. |
| `hard` | A new kernel or protocol, or a measurement that decides whether the change stays. |
| `good first issue` | A newcomer can finish it on a CPU with the pinned toolchain. |
| `help wanted` | I would like an outside contributor to take it. |
| `blocked` | It waits for another issue, and the body names which. |

The area labels are `gpu`, `cpu`, `sampler`, `cli`, `models`, `perf`, `tests`,
`ci` and `docs`.

## Claiming an issue

Comment `claimed` on the issue to take it. I offer an issue with a
`for:<handle>` label or a `Proposed owner` line at the bottom to the person it
names. That person replies `claimed` or `pass`, so ask before you take it
yourself. Comment `pass` to give an issue back, and I will move it. Taking an
issue is optional. Read the issue's comments first, since someone may have
claimed it already.

## Platforms

mojo-dllm builds and runs on Linux x86-64 with AVX2 and glibc 2.34 or newer.
`./mojo-dllm doctor` reports any other platform as a failure, and
`pyproject.toml` limits the pinned toolchain to that platform. The GPU backend
needs an NVIDIA GPU with compute capability 8.0 or newer. Most issues finish
without one; "Before you open a pull request" says what to do when the GPU
tests skip.

## Set up

```bash
./mojo-dllm setup                     # pinned Mojo 1.1.0, build/mojo-dllm, a model
scripts/ci-local.sh --install-hooks   # gates on commit and push
```

## Before you open a pull request

Run `scripts/ci-local.sh`. It runs the CI gates: hygiene scan, `mojo format`,
a `-Werror` build, the tests with their pinned count, the no-GPU and
visual-option checks, the launcher tests, the pinned Python benchmark-tool
tests, lint, the benchmark-table check with the eval and weight-checker
self-tests, the docs build and the action-pin check. It runs the GPU tests when
`nvidia-smi` lists a GPU and skips them otherwise; CI only builds them.
[Development](docs/development.md) explains each one and lists the tools the
script needs. A missing tool shows as `FAIL`.

- **Paste the summary.** Copy what the script printed, from `==> summary` to
  the last line, into the pull request description.
- **Stage files by name.** Name each file, for example
  `git add src/foo.mojo tests/test_foo.mojo`. `mojo format`,
  `UPDATE_TEST_COUNT=1` and `scripts/bench_table.py --write` each rewrite
  tracked files, and `git add -A` stages whatever they rewrote.
- **Report only what you ran.** If you ran part of a gate (one test file,
  `pytest -k name`), name the part. List each command you did not run.
- **Check `main` before you call a failure pre-existing.** Run the same step
  on a clean checkout of `main` and paste what it printed.
- **No NVIDIA GPU?** `scripts/ci-local.sh` prints a `SKIP` line for the GPU
  tests and goes on, and CI builds the GPU suite without running it. If you
  changed a GPU kernel or the dispatch code, name the kernels or functions in
  the pull request. I run the GPU suite on `main` right after I merge, and I
  update `tests/gpu/test-count.txt` if the count moved (without a GPU,
  `UPDATE_TEST_COUNT=1 scripts/run-gpu-tests.sh` exits 1, so you cannot).
- **Your first pull request.** GitHub may hold CI on a first-time
  contributor's pull request until I approve the run. The checks then show as
  waiting, and a pull request with no check results has not passed CI. If the
  checks have not started, say so in a comment and I will approve the run.

## How changes here are made

- **Test first.** Write the failing test, watch it fail, then write the code.
  Fixtures come from scripts in `scripts/`, never from hand-edited bytes.
- **Prove that a check bites.** For a new kernel or guard, break the code on
  purpose and confirm the test fails, then restore it.
- **No hand-typed benchmark numbers.** Tables come from `bench/results/`,
  `bench/parity/`, `bench/quality/` and `bench/eval/` through
  `scripts/bench_table.py`. A change that moves
  performance should come with a new result file from `bench/run_bench.py`.
- **Errors name the thing.** User-facing failures say which key, tensor or
  type is wrong; no assertion-only paths.
- **Toolchain bumps stand alone.** Moving Mojo or max-core in `pyproject.toml`
  (and `uv.lock`) is its own commit with a green run.
- **Say how to migrate a breaking change.** Before 1.0 a minor version may
  break things (the header of `CHANGELOG.md` says so), so say in the pull
  request what users do instead. A renamed flag or command works under its
  old spelling in the next minor release too, and prints one warning line that
  names the new spelling: renamed in 0.3.0, it still works in 0.4.x and may go
  in 0.5.0. Open an issue before you change the format of a file the launcher
  keeps between runs; `verified.json` in the cache directory is the only one
  today.

## Parity on other hardware

The DiffusionGemma-26B parity needs about 26 GiB per pass and a 16.8 GB model, which rules out most laptops.
[Cloud parity runs](docs/cloud-parity.md) describes `scripts/ec2/`: it runs the protocol on one temporary EC2
instance, prints the worst-case cost before it launches, and terminates the instance when the result is in. A result
from a CPU the calibration did not cover is welcome as a pull request that adds the file under `bench/parity/`. I
review `bench/` myself, so expect questions about the CPU and the commit. When `compare` refuses, open an issue with
its lines.

## Review

I review a pull request at a named head, and if you push after my review I
review the new commits before I merge. On each one I rerun the CI steps from
your branch in a [container with no network](docs/development.md#reviewing-a-pull-request-in-a-container), and check the numbers in the
description against the repo. The rest depends on what the change touches:

| The change | What I add |
|---|---|
| A guard: a bounds, type or format check, or a refusal | I break each clause and expect a named test to fail. |
| A bug fix | I revert the fix and expect the new test to fail. |
| Tests only | I break the code that one or two of the new tests cover. |
| Docs or CI configuration only | Nothing beyond the checks above. |

I can merge your branch once it is up to date with `main`. If it trails `main`
and merges cleanly, I press Update branch and wait for CI to pass again. If it
conflicts, I'll ask you to merge `main` into your branch and resolve the
conflict yourself, since you know the change better than I do. The usual
conflict is `tests/test-count.txt` (or `tests/test-counts.txt`, the same
pin for each file): take either side, then run
`UPDATE_TEST_COUNT=1 scripts/run-tests.sh` on the merged tree to pin the new
total and the count of each file.

## Commit messages

An imperative subject under 72 characters, and a body that says why.

## Reporting bugs

Open an issue with the command you ran, the model file (name and sha256), the
output, and `./mojo-dllm doctor` and `lscpu | head -20`. For security issues, see
[SECURITY.md](SECURITY.md).
