#!/usr/bin/env bash
# ci-local.sh: run the gates of .github/workflows/ci.yml on your machine (the GPU
# suite runs here when a GPU is present; CI only builds it).
#
#   scripts/ci-local.sh                 everything
#   scripts/ci-local.sh --fast          hygiene + format + build (the pre-commit set)
#   scripts/ci-local.sh --install-hooks point git at .githooks and exit
#   scripts/ci-local.sh --list          print the step ids, one per line
#   scripts/ci-local.sh --only ID[,ID]   run only those steps (ids from --list)
#
# Every step runs even after an earlier one fails, and the summary lists all
# of them. A required tool that is missing is a FAIL, never a skip: a gate that
# did not run and a gate that passed must not look the same.
set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root" || exit 1

STEP_IDS=(hygiene format build build-id tests no-gpu visual env gpu-test-count gpu-tests gpu-build shellcheck yamllint markdownlint launcher-tests script-lock extra-tests ec2-selftest claims python-tool-tests fixtures docs action-pins versions)

mode=full
only_requested=false
only_arg=""
fast_requested=false
ONLY_IDS=()
while [ "$#" -gt 0 ]; do
    case "$1" in
        --fast)
            mode=fast
            fast_requested=true
            ;;
        --only)
            if [ "$#" -lt 2 ] || [[ "$2" == -* ]]; then
                echo "ci-local: --only needs a comma-separated list of step ids" >&2
                exit 2
            fi
            if [ "$only_requested" = true ]; then
                echo "ci-local: --only may be specified only once" >&2
                exit 2
            fi
            only_requested=true
            only_arg="$2"
            shift
            ;;
        --install-hooks)
            git config core.hooksPath .githooks
            echo "ci-local: hooks enabled (pre-commit: --fast, pre-push: full)."
            echo "ci-local: disable with: git config --unset core.hooksPath"
            exit 0
            ;;
        --list)
            printf '%s\n' "${STEP_IDS[@]}"
            exit 0
            ;;
        -h | --help)
            sed -n '1d;/^#/!q;p' "$0"
            exit 0
            ;;
        *)
            echo "ci-local: unknown flag $1" >&2
            exit 2
            ;;
    esac
    shift
done

if [ "$only_requested" = true ] && [ "$fast_requested" = true ]; then
    echo "ci-local: --only cannot be combined with --fast" >&2
    exit 2
fi
if [ "$only_requested" = true ]; then
    if [ -z "$only_arg" ]; then
        echo "ci-local: --only needs a comma-separated list of step ids" >&2
        exit 2
    fi
    if [[ "$only_arg" == *$'\n'* || "$only_arg" == *$'\r'* ]]; then
        echo "ci-local: --only step ids cannot contain line breaks" >&2
        exit 2
    fi
    if [[ "$only_arg" == ,* || "$only_arg" == *, || "$only_arg" == *,,* ]]; then
        printf "ci-local: unknown step id ''. Run scripts/ci-local.sh --list for the ids.\n" >&2
        exit 2
    fi
    IFS=',' read -r -a ONLY_IDS <<<"$only_arg"
    for requested_id in "${ONLY_IDS[@]}"; do
        valid_id=false
        for known_id in "${STEP_IDS[@]}"; do
            if [ "$requested_id" = "$known_id" ]; then
                valid_id=true
                break
            fi
        done
        if [ "$valid_id" != true ]; then
            printf "ci-local: unknown step id '%s'. Run scripts/ci-local.sh --list for the ids.\n" "$requested_id" >&2
            exit 2
        fi
    done
fi

# uv's installer puts it in ~/.local/bin, which may not be on PATH in a git hook
# or a shell whose rc file the installer was told not to edit.
if ! command -v uv >/dev/null 2>&1 && [ -x "$HOME/.local/bin/uv" ]; then
    PATH="$HOME/.local/bin:$PATH"
fi
# The compiler is the one uv.lock pins; MOJO replaces it (see scripts/build.sh).
MOJO="${MOJO:-uv run --frozen mojo}"
export MOJO

RESULTS=()
failures=0
ran=0
selected_step() {
    local candidate="$1"
    local requested_id
    if [ "$only_requested" != true ]; then
        return 0
    fi
    for requested_id in "${ONLY_IDS[@]}"; do
        if [ "$candidate" = "$requested_id" ]; then
            return 0
        fi
    done
    return 1
}
step() {
    if [ "$#" -lt 3 ]; then
        echo "ci-local: step needs an id, label, and command" >&2
        RESULTS+=("FAIL  malformed step call")
        failures=$((failures + 1))
        return 1
    fi
    local id="$1"
    local label="$2"
    local valid_id=false
    local known_id
    for known_id in "${STEP_IDS[@]}"; do
        if [ "$id" = "$known_id" ]; then
            valid_id=true
            break
        fi
    done
    if [ "$valid_id" != true ]; then
        printf "ci-local: invalid step id '%s'\n" "$id" >&2
        RESULTS+=("FAIL  invalid step id '$id'")
        failures=$((failures + 1))
        return 1
    fi
    if ! selected_step "$id"; then
        return 0
    fi
    ran=$((ran + 1))
    shift 2
    printf '\n==> %s\n' "$label"
    if "$@"; then
        RESULTS+=("PASS  $label")
    else
        RESULTS+=("FAIL  $label")
        failures=$((failures + 1))
    fi
}
run_gpu_tests_step() {
    step gpu-tests "GPU tests (count pinned)" bash scripts/run-gpu-tests.sh
}
run_gpu_build_step() {
    step gpu-build "GPU test suite builds" bash scripts/build.sh tests/gpu/test_gpu.mojo build/tests/test_gpu
}
need() {
    command -v "$1" >/dev/null 2>&1 || {
        echo "missing tool: $1" >&2
        [ "$1" = uv ] && echo "install it with: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
        return 1
    }
}

hygiene() {
    if [ "$mode" = fast ]; then
        bash scripts/check_hygiene.sh --staged
    else
        bash scripts/check_hygiene.sh --tracked
    fi
}
fmt_check() {
    # scripts/check_format.sh compares file contents before and after formatting, so untracked files count.
    bash scripts/check_format.sh
}
build() {
    need "${MOJO%% *}" || return 1
    bash scripts/build.sh
}
check_build_id() {
    bash scripts/check_build_id.sh
}
shell_lint() {
    need shellcheck && shellcheck --severity=warning scripts/*.sh scripts/ec2/*.sh scripts/review/*.sh .githooks/*
}
yaml_lint() {
    need uv && uv run --frozen --only-group lint yamllint --strict .github
}
md_lint() {
    need markdownlint-cli2 && markdownlint-cli2 "*.md" "docs/**/*.md" "assets/*.md" ".github/*.md" "#node_modules"
}
launcher_tests() {
    need uv && uv run --locked --only-group test pytest tests/python -q
}
script_lock() {
    # The lock `uv run --script` uses; fails when it is missing or does not match the script header.
    need uv && uv lock --script mojo-dllm --check
}
claims() {
    need uv && uv run --no-project python scripts/bench_table.py --check &&
        uv run --no-project python bench/eval_gsm8k.py --self-test &&
        timeout 300 uv run --frozen --only-group fixtures python scripts/check_weights.py --self-test
}
python_tool_tests() {
    need uv && uv run --frozen --only-group fixtures bash scripts/run-py-tests.sh
}
versions() { need uv && uv run --no-project python scripts/check_versions.py; }
ec2_selftest() {
    # A stub `aws`: no account, no network. The fixtures group gives its contract check numpy.
    need uv && uv run --frozen --only-group fixtures bash scripts/ec2/selftest.sh
}
fixtures_match() {
    # Regenerates every fixture a script makes into a scratch directory and compares the bytes.
    need uv && uv run --frozen --only-group fixtures python scripts/check_fixtures.py
}
action_pins() {
    # Resolves each pinned SHA's tag through the GitHub API, so it needs gh.
    need gh && bash scripts/verify-action-pins.sh
}
docs_build() {
    need mdbook && mdbook build && python3 scripts/check_links.py
}

step hygiene "hygiene (secrets, employer name)" hygiene
step format "mojo format" fmt_check
step build "build -Werror" build
if [ "$mode" = full ]; then
    step build-id "embedded build commit" check_build_id
    step tests "tests (count pinned)" bash scripts/run-tests.sh
    step no-gpu "--device gpu without a GPU fails cleanly" bash scripts/check_no_gpu.sh
    step visual "--visual-interval errors before model loading" bash scripts/check_visual.sh
    step env "MOJO_DLLM_* variables reach run" bash scripts/check_env.sh
    step gpu-test-count "GPU test count matches its pin" bash scripts/check_gpu_test_count.sh
    if [ "$only_requested" = true ]; then
        if selected_step gpu-tests; then
            gpus="$(nvidia-smi -L 2>/dev/null)"
            if grep -q '^GPU ' <<<"$gpus"; then
                run_gpu_tests_step
            else
                RESULTS+=("SKIP  GPU tests (no NVIDIA GPU on this machine; nothing was checked)")
            fi
        fi
        if selected_step gpu-build; then
            run_gpu_build_step
        fi
    else
        gpus="$(nvidia-smi -L 2>/dev/null)"
        if grep -q '^GPU ' <<<"$gpus"; then
            run_gpu_tests_step
        else
            # CI builds the suite on its GPU-less runner; so does a machine without a GPU.
            run_gpu_build_step
            RESULTS+=("SKIP  GPU tests (no NVIDIA GPU on this machine; nothing was checked)")
        fi
    fi
    step shellcheck "shellcheck" shell_lint
    step yamllint "yamllint" yaml_lint
    step markdownlint "markdownlint" md_lint
    step launcher-tests "launcher tests" launcher_tests
    step script-lock "launcher script lock is current" script_lock
    step extra-tests "tests that need the fixtures and lint groups" bash scripts/run_extra_group_tests.sh
    step ec2-selftest "EC2 scripts self-test (stub aws, no account)" ec2_selftest
    step claims "published numbers match their evidence (tables, GSM8K and checker self-tests)" claims
    step python-tool-tests "Python benchmark tool tests (count pinned)" python_tool_tests
    step fixtures "fixtures match their generators" fixtures_match
    step docs "docs build + links" docs_build
    step action-pins "action pins match their tags" action_pins
    step versions "version numbers agree" versions
fi

if [ "$only_requested" = true ]; then
    summary_mode="partial run: $only_arg"
else
    summary_mode="$mode"
fi
printf '\n==> summary (%s)\n' "$summary_mode"
printf '  %s\n' "${RESULTS[@]}"
if [ "$only_requested" = true ] && [ "$ran" -eq 0 ]; then
    echo "ci-local: no selected step ran" >&2
    exit 1
fi
if [ "$failures" -gt 0 ]; then
    if [ "$only_requested" = true ]; then
        printf 'ci-local: %d step(s) failed (partial run)\n' "$failures"
    else
        printf 'ci-local: %d step(s) failed\n' "$failures"
    fi
    exit 1
fi
skipped=0
for r in "${RESULTS[@]}"; do
    [[ "$r" == SKIP* ]] && skipped=$((skipped + 1))
done
if [ "$only_requested" = true ]; then
    echo "ci-local: $((${#RESULTS[@]} - skipped)) steps passed, $skipped skipped (partial run)"
else
    echo "ci-local: $((${#RESULTS[@]} - skipped)) steps passed, $skipped skipped"
fi
