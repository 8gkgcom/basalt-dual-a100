#!/usr/bin/env bash
# Build a fresh, pinned source tree outside this repository.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
work=${BASALT_WORK:-"$HOME/.local/share/basalt-dual-a100"}
ref=9a30b30f1e92aab65a26e5ed4dce06ebca285dc2
digest=e0c7f908b8506a4541daddf66b4f714a454b5c0086c9ba5f5a16c8ea289f5cf7
archive=${BASALT_ARCHIVE:-"$work/$ref.tar.gz"}
[[ $work = /* ]] || { echo 'BASALT_WORK must be an absolute path' >&2; exit 1; }
mkdir -p "$work"
exec 9>"$work/build.lock"
flock -n 9 || { echo 'Build already running' >&2; exit 1; }
src="$work/basalt"
for tool in git sha256sum tar cmake ninja nvcc; do command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }; done
if [[ ${1:-} == --resume ]]; then
    cd "$src"
    grep -qF "$here/stq-sm80.patch" "$work/source.sha256" || { echo 'Use a new BASALT_WORK for this patch version.' >&2; exit 1; }
    sha256sum --check --status "$work/source.sha256" || { echo 'Source or patch changed. Build in a new BASALT_WORK.' >&2; exit 1; }
elif [[ $# -eq 0 ]]; then
    if [[ -e $src || -e $work/build ]]; then
        echo 'Work directory already used. Set a new BASALT_WORK or use --resume.' >&2
        exit 1
    fi
    if [[ ! -f $archive ]]; then
        [[ -z ${BASALT_ARCHIVE:-} ]] || { echo 'Local archive missing' >&2; exit 1; }
        curl -fLsS --retry 3 -o "$archive.part" "https://codeload.github.com/aesoteric-labs/basalt/tar.gz/$ref"
        mv -- "$archive.part" "$archive"
    fi
    [[ $(sha256sum < "$archive" | cut -d' ' -f1) == "$digest" ]] || { echo 'Upstream SHA-256 mismatch' >&2; exit 1; }
    mkdir "$src"
    tar -xzf "$archive" --strip-components=1 -C "$src"
    cd "$src"
    git apply --check "$here/basalt-sm80.patch"
    git apply "$here/basalt-sm80.patch"
    git apply --check "$here/stq-sm80.patch"
    git apply "$here/stq-sm80.patch"
    sha256sum "$here/basalt-sm80.patch" "$here/stq-sm80.patch" > "$work/source.sha256"
    find cmake src include serve tests -type f -print0 | sort -z | xargs -0 sha256sum >> "$work/source.sha256"
else
    echo 'Usage: bash build.sh [--resume]' >&2
    exit 1
fi
if [[ ${BASALT_NATIVE_ONLY:-0} != 1 ]]; then
    if [[ -n ${BASALT_WHEELS:-} ]]; then
        [[ -d $BASALT_WHEELS && $BASALT_WHEELS = /* ]] || { echo 'Set an absolute wheel directory' >&2; exit 2; }
        if [[ ! -x .venv/bin/python ]]; then uv venv --offline --python 3.12 .venv; fi
        uv pip install --offline --no-index --find-links "$BASALT_WHEELS" --python .venv/bin/python -r pyproject.toml
    else
        uv sync --frozen --python 3.12 --no-dev
    fi
fi
cmake -S "$src" -B "$work/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=80 \
    -DBASALT_MODELS=deepseek41 -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=ON
cmake --build "$work/build" --parallel "${JOBS:-8}" --target basalt prefill_plan_test gpu_select_test
ctest --test-dir "$work/build" -R '^(prefill_plan_test|gpu_select_test)$' --no-tests=error --output-on-failure
if [[ ${BASALT_NATIVE_ONLY:-0} != 1 ]]; then
    .venv/bin/python -B -m unittest serve.tests.test_deepseek41_encoding
fi
printf 'Built %s\n' "$src/bin/basalt"
