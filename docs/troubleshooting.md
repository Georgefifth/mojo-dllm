# Troubleshooting

## Run `./mojo-dllm doctor` first

`./mojo-dllm doctor` reads the machine and changes nothing. It prints one line
per check and, under every line that is not `ok`, how to fix it. A `fail` makes
`doctor` exit 1. A `warn` leaves the exit status at 0. `setup` stops on a `fail`
in its first three checks (platform, glibc, cpu).

Find the line `doctor` printed for you below. Each heading copies the text
`doctor` prints; a word in capitals stands for a value from your machine.

## platform

### SYSTEM MACHINE; mojo-dllm needs Linux x86_64

`doctor` passes this check only when Python reports the system as `Linux` and
the machine as `x86_64`. The fix `doctor` prints: `run it on a Linux x86_64
machine or in a container`.

## glibc

### not found; the Mojo wheels need glibc 2.34 or newer

This means `platform.libc_ver()` did not identify glibc. The fix `doctor`
prints: `use a glibc distribution such as Ubuntu 22.04 or newer`.

### VERSION; the Mojo wheels need 2.34 or newer

This means the glibc version is below 2.34. The fix `doctor` prints:
`upgrade the distribution (Ubuntu 22.04 or newer ships glibc 2.35)`.

## cpu

### no AVX2 in /proc/cpuinfo; the CPU kernels need it

This means no `flags` line in `/proc/cpuinfo` lists `avx2`. The fix `doctor`
prints: `run it on a CPU with AVX2 (Intel Haswell or AMD Excavator and newer)`.
If `/proc/cpuinfo` cannot be read, `doctor` instead warns with
`cannot read /proc/cpuinfo: REASON; AVX2 was not checked` and prints that the
CPU kernels need AVX2.

## memory

### MemAvailable not readable from /proc/meminfo

This means `/proc/meminfo` has no `MemAvailable` line. The fix `doctor`
prints: `make sure about 6 GiB are free before you run a model`. If the file
cannot be read at all, the warning says
`cannot read /proc/meminfo: REASON` and prints the same fix.

### N GiB available; a Q4_K_M 8B model needs about 6

This means `MemAvailable` is below 6 GiB. The fix `doctor` prints:
`close other programs before you run a model`.

## toolchain

### uv not found

This means `shutil.which("uv")` finds nothing. The fix `doctor` prints:
`curl -LsSf https://astral.sh/uv/install.sh | sh`.

### mojo PIN is not installed in .venv

This means `uv run --frozen --no-sync mojo --version` produced no version. PIN
is the `mojo==` version in `pyproject.toml`. The fix `doctor` prints:
`./mojo-dllm setup`. If the command failed with a reason, `doctor` includes
it as `mojo PIN could not be run in .venv: REASON`.

### mojo FOUND found, pyproject.toml pins PIN

This means the version reported by the command does not match the pin in
`pyproject.toml`. The fix `doctor` prints: `uv sync --frozen`.

## binary

### build/mojo-dllm does not exist

This means the binary file is missing. The fix `doctor` prints:
`./mojo-dllm setup`.

### build/mojo-dllm is older than its sources (src/, pyproject.toml, uv.lock, scripts/build.sh)

This means one of the listed build inputs is newer than the binary. The fix
`doctor` prints: `./mojo-dllm setup`. If there are no Mojo sources under
`src/`, `doctor` reports `no sources found under src/, so the binary cannot be
compared with them` and prints `restore src/ from git`. A missing build stamp
is reported as `build/mojo-dllm has no stamp, so its Mojo version and GPU
architecture are unknown`. A different stamp is reported as
`build/mojo-dllm was built for a different setup (DETAILS)`; DETAILS names a
changed Mojo version or GPU architecture. Both stamp cases print the same fix.
For errors from the binary itself, see [Errors](cli.md#errors).

## gpu

### nvidia-smi failed: REASON

This means `nvidia-smi` is missing or its query failed. The fallback heading
when no GPU probe reason is available is
`no NVIDIA GPU found (nvidia-smi missing or failed)`. The fix `doctor` prints:
`device: cpu will be used`. With `--device auto`, `run` and `setup` continue
on the CPU when no usable GPU is found.

### nvidia-smi output is unreadable: nvidia-smi printed a line the launcher cannot read: 'LINE'

This means a line of the `nvidia-smi` query is not a GPU name, compute
capability and free-memory value. The fix `doctor` prints:
`run nvidia-smi and check the driver; device: cpu will be used`. With
`--device auto`, `run` and `setup` continue on the CPU for this case.

### nvidia-smi lists no device

This means the query returned no GPU lines. The fix `doctor` prints:
`device: cpu will be used`.

### NAME, compute X.Y is below 8.0, driver VERSION

This means no listed GPU has compute capability 8.0 or newer. NAME and VERSION
come from the first GPU and its driver; the driver part is omitted if no driver
version was returned. The fix `doctor` prints:
`device: cpu will be used (the GPU kernels need compute 8.0 or newer)`.

## model

### llada-8b (Q4_K_M) is not in the Hugging Face cache

This means the default model is not in the cache. The fix `doctor` prints:
`./mojo-dllm pull`. If a cached file has not passed its sha256 check,
`doctor` shows its path followed by `(not verified against its sha256)`. If
the cache cannot be read, it reports `cannot look for llada-8b in the Hugging Face cache: REASON`.
All three cases print the same fix.

## Model and download errors

The sections from here on cover messages from `./mojo-dllm` itself. Each heading
copies the start of a message, which the launcher prints after `error:` unless
the entry says otherwise.

### no such file: PATH

The model argument ends in `.gguf` and is not an existing file. Check the path,
or use `llada-8b` to download the default model.

### unknown model 'TEXT'

The model argument is not an existing file, does not end in `.gguf`, is not
`llada-8b` and does not have the form `owner/repo[:QUANT]`. Pass a path to a
`.gguf` file, the alias `llada-8b`, or `owner/repo[:QUANT]`.

### the repo has no .gguf file (split shards are not supported)

The repo lists no `.gguf` file once split shards (names like
`-00001-of-00002`) and `mmproj` files are left out. The message prints no
command.

### no GGUF file matches quant QUANT

No file name in the repo contains the quant you asked for, as in
`owner/repo:QUANT`; `llada-8b` asks for `Q4_K_M`. With `--offline`, only the
files in the cache count. The message lists the available GGUF files, one name
per line, and prints no command.

### REPO (QUANT) has no GGUF file in the local cache (DIR), and offline mode is on

`--offline` or `HF_HUB_OFFLINE=1` is set and the cache holds no `.gguf` file
for the repo. QUANT reads `default quant` when you gave none. On a connected
machine run `./mojo-dllm pull REPO[:QUANT]`, then copy the cache over or run
again without `--offline`.

### Hugging Face reported no sha256 for LABEL, so the download cannot be verified

The hub reports no LFS hash for the file. LABEL is the repo and the file name.
The launcher deletes the file from the cache before it prints this, although
the message does not say so. It prints no command.

### sha256 of LABEL does not match the hub's

The file's sha256 differs from the one the hub reports. This can follow a new
download or the first check of a file that was already in the cache. The
launcher has deleted the file. Run the command again to download it fresh.

### REPO is gated

Hugging Face refused access because the repo is gated. Accept its terms on
huggingface.co, then set `HF_TOKEN` to a token that can read it.

### REPO was not found on Hugging Face, or it is private

The hub reported that it cannot find the repo. Check the name, or set
`HF_TOKEN` for a private repo.

### could not reach Hugging Face for REPO: REASON

The connection to the hub failed while the launcher listed, downloaded or
checked the file. Check the network, or add `--offline` to use files already in
the cache.

### the repo has no Q4_K_M, Q4_K_S or Q6_K file, the quants mojo-dllm can load

You named no quant, and no file name in the repo contains one of these three.
With `--offline`, only the files in the cache count. The message lists the
available GGUF files. Pick one with `owner/repo:QUANT`, for example
`owner/repo:Q4_K_M`.

### Hugging Face has no file FILENAME in REPO

The hub returned no entry for this file when the launcher asked for its
sha256, so the file cannot be verified. The message adds `at revision` and the
start of the commit hash when the cached file belongs to one. It prints no
command.

### Hugging Face answered HTTP STATUS for REPO: REASON

The hub answered with an HTTP error that the entries for a gated or a missing
repo do not cover. Check the repo name and `HF_TOKEN`, or try again later.

### cannot write to DIR for REPO: REASON

The operating system returned an error while the launcher talked to the hub or
stored the file. DIR is the model cache. Free space or fix the permissions
there, or set `HF_HOME` to a writable directory. `HF_HUB_CACHE`, when set,
names the cache instead of `HF_HOME`. The same message appears when the request
for the file fails after the repo listing worked, for example on a timeout or a
server error. REASON then starts with `An error happened while trying to locate
the file on the Hub`, so check the network.

### cannot record the check of NAME in PATH: REASON

The file matched its sha256, but the launcher could not write that result to
PATH, its `verified.json`. It keeps the model file and checks it again on the
next run. Make the directory that holds PATH writable, or set `XDG_CACHE_HOME`
to a directory that is.

## setup errors

### MESSAGE. Usage: ./mojo-dllm setup [--model MODEL] [--yes] [--no-model] [--offline]

`setup` got an argument it does not accept, and the exit status is 2. MESSAGE
says which, for example `unrecognized arguments: extra` or
`argument --model: expected one argument`. Run `setup` with the options in the
usage line.

### uv sync --frozen failed

`uv sync --frozen` exited with an error. Check the network, then run
`./mojo-dllm setup` again.

### the smoke test failed

The short `run` that ends `setup` exited with an error. It asks the binary for
16 tokens in 8 steps. Run `./mojo-dllm doctor` to see what is wrong.

### this machine does not meet the requirements above

The platform, glibc or cpu check failed, and the lines above the message show
which one. Fix it, then run `./mojo-dllm setup` again. See the
[platform](#platform), [glibc](#glibc) and [cpu](#cpu) entries above.

### the smoke test did not finish within 300 s

The smoke test was still running after 300 seconds. Run `./mojo-dllm doctor` to
see what is wrong.

### the smoke test printed nothing

The smoke test exited with status 0 and wrote no text. Run `./mojo-dllm doctor`
to see what is wrong.

### the build finished but build/mojo-dllm does not exist

The build step of `setup` ended without an error, and the binary is not there.
Run `bash scripts/build.sh` and read its output.

## run errors

All of these exit with status 2, except the prompt file error, which exits
with status 1. Where the message ends with an example, it is
`./mojo-dllm run "Explain speculative decoding in two sentences."`.

### unexpected argument 'WORD': quote the prompt

`run` got a second word after the prompt, also when the words follow `--`. Put
the prompt in quotes. The message prints the example.

### pass the prompt as the first word, without --prompt

You gave `--prompt` to `./mojo-dllm run`. Pass the prompt as the first word, as
in the example.

### FLAG needs a value

A flag that takes a value is the last argument. Add the value after the flag.
The message prints the example.

### --device must be auto, cpu or gpu, not 'VALUE'

The value of `--device` is none of the three. The message prints no command.

### run needs a prompt or --prompt-file PATH

`run` got no prompt word and no `--prompt-file`. Add one of them. The message
prints the example.

### unknown flag 'FLAG'

`run` does not know the flag. When a known flag is close, the message names it.
Otherwise it says that a prompt that starts with a dash goes after `--`. It
ends with the example.

### ARG is not supported

You wrote a known flag with `=`, for example `--steps=8`. Write what the
message shows: the flag and its value as two arguments, or the flag alone when
it takes no value.

### --prompt-file and a prompt word cannot be combined

`run` got both a prompt word and `--prompt-file`. Give the prompt one way. The
message prints the example.

### cannot read prompt file PATH: no such file, or it is a directory

The `--prompt-file` path does not exist or names a directory. The launcher
checks this before it builds or downloads anything. The message prints no
command.

## pull errors

### unknown option FLAG for pull

`pull` got an argument that starts with `-` and is not `--offline`. The exit
status is 2. The usage is `./mojo-dllm pull [MODEL] [--offline]`.

### pull takes one model

`pull` got two or more words that are not flags. The exit status is 2. The
usage is `./mojo-dllm pull [MODEL] [--offline]`.

## doctor errors

### unknown option FLAG for doctor

`doctor` got an argument that starts with `-` and is not `--json`, `-h` or
`--help`. The exit status is 2. The usage is `./mojo-dllm doctor [--json]`.

### unexpected argument 'WORD' for doctor

`doctor` got a word that is not a flag, and it takes none. The exit status is 2.
The usage is `./mojo-dllm doctor [--json]`.

## Build and GPU detection errors

### cannot start PATH: REASON

The operating system could not start the binary. Run `./mojo-dllm doctor` to
check the build.

### the build failed (bash scripts/build.sh); last 20 lines

`bash scripts/build.sh` exited with an error. The message shows the last 20
lines of its output. Run `./mojo-dllm doctor` to check the toolchain.

### nvidia-smi printed a line the launcher cannot read: 'LINE'

`run` and `setup` do not stop on this. `setup`, and `run` with `--device auto`
(the default), continue on the CPU and give the reason in the `device:` line.
`run --device gpu` passes your choice to the binary and warns that it could not
be checked. `doctor` shows the same line as a warning, see [gpu](#gpu).

### cannot start bash scripts/build.sh: REASON

The operating system could not start the build script. Install bash, then run
`./mojo-dllm setup` again.
