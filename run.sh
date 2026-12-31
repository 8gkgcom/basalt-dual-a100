#!/usr/bin/env bash
set -euo pipefail
work=${BASALT_WORK:-"$HOME/.local/share/basalt-dual-a100"}
[[ $work = /* ]] || { echo 'Use an absolute BASALT_WORK path' >&2; exit 1; }
src="$work/basalt"
exe="$src/bin/basalt"
[[ -x $exe && -x $src/.venv/bin/python ]] || { echo 'Build Basalt with its Python environment first' >&2; exit 1; }
model=$(realpath -e -- "${MODEL:?Set MODEL to the 1214 STQ 3.250-bpw pack}")
[[ -f $model && $(stat -c %s "$model") == 402015327451 ]] || { echo "Wrong pack size" >&2; exit 1; }
exec 8>"$src/bin/serve.lock"
flock -n 8 || { echo "This installation is already in use" >&2; exit 1; }
python3 - "$src" "$model" <<'PY'
import json, sys
from pathlib import Path
root, model = map(Path, sys.argv[1:])
status, link = root/'cache-state.json', Path(str(model)+'.engram')
conf = root/'bin/weight-cache.conf'
if status.exists():
    rows = json.loads(status.read_text())
    if len(rows) not in (2,4) or rows[0][0] != str(model) or link.resolve(strict=True) != Path(rows[1][0]):
        sys.exit("Cache identity changed. Run cache.py to verify.")
    for path, size, stamp, device, inode in rows:
        st = Path(path).stat()
        if (st.st_size, st.st_mtime_ns, st.st_dev, st.st_ino) != (size,stamp,device,inode):
            sys.exit("Cache metadata changed. Revalidate with cache.py.")
    if len(rows)==4:
        expected = ['stripes-v1 80530636800 221532651520 382818320384'] + [
            ' '.join(map(str, row)) for row in [rows[0],*rows[2:]]]
        if conf.read_text().splitlines() != expected:
            sys.exit("Stripe map changed. Revalidate with cache.py.")
    elif conf.exists():
        sys.exit("Unexpected stripe map. Check your cache configuration.")
elif link.exists() or link.is_symlink() or conf.exists():
    sys.exit("Unverified external cache. Use cache.py to validate it first.")
PY
context=${CONTEXT:-1048576}
port=${PORT:-8080}
[[ $context =~ ^[1-9][0-9]{3,6}$ && $context -ge 1024 && $context -le 1048576 ]] || { echo 'Invalid context' >&2; exit 2; }
[[ $port =~ ^[1-9][0-9]{0,4}$ && $port -le 65535 ]] || { echo 'Invalid port' >&2; exit 2; }
export BASALT_DS41_CPU_MIN=2
args=(serve "$model" --alias deepseek-1214-stq --host 127.0.0.1 --port "$port"
      --gpu 0,1 --gpu-mode split --max-running 1 --kv fp8 --kv-pool full
      --max-context "$context" --spec 8 --draft-experts 128 --diag-drafter-gpu 1
      --ple-io direct --temperature 1.0 --top-p 1.0 --reasoning-effort max)
# Keep image sources restricted even when a local proxy forwards client requests.
case ${VISION:-1} in
  1) args+=(--vision dynamic --image-remote-only);;
  0) ;;
  *) echo 'Set VISION to 0 or 1' >&2; exit 2;;
esac
case ${PROJECTION:-1} in
  1) edit=$(realpath -e -- "${EDIT_FILE:-$work/abliteration-edit.npz}")
     [[ $(sha256sum < "$edit" | cut -d' ' -f1) == e87d7e146be0a6ef1d380fdc4f2e86f3f0599d5d4113c7ae8de460234b549346 ]] || { echo 'Projection checksum mismatch' >&2; exit 1; }
     args+=(--proj-edit "$edit");;
  0) ;;
  *) echo 'Set PROJECTION to 0 or 1' >&2; exit 2;;
esac
if [[ -n ${API_KEY_FILE:-} ]]; then
    keyfile=$(realpath -e -- "$API_KEY_FILE")
    [[ -r $keyfile && -s $keyfile && -f $keyfile ]] || { echo 'Missing API key file' >&2; exit 1; }
    args+=(--api-key-file "$keyfile")
fi
case ${1:-serve} in
    serve) exec "$exe" "${args[@]}";;
    plan) exec "$exe" "${args[@]}" --gpu-plan;;
    check) echo "Local checks passed (VISION=${VISION:-1}, PROJECTION=${PROJECTION:-1}). No GPU work submitted.";;
    *) echo 'Usage: bash run.sh [check|plan|serve]' >&2; exit 2;;
esac
