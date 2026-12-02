#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

bench_home=$(cd -- "$(dirname -- "$0")" && pwd)
cd -- "$bench_home"

export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TZ=Asia/Shanghai

mode=${1:-}
case "$mode" in
    prepare|pilot|full) ;;
    *) echo "Usage: $0 {prepare|pilot|full} [new output directory]" >&2; exit 2 ;;
esac

bench_python=${DUALMATCH_BENCH_PYTHON:-python3.11}
archive_dir=$(realpath -e -- "${DUALMATCH_ARCHIVE:?Set DUALMATCH_ARCHIVE to the frozen run directory before running this script.}")
export DUALMATCH_ARCHIVE="$archive_dir"
mapfile -t bench_config < <("$bench_python" -c 'import json; v = json.load(open("config.json")); print(v["sensitivity_cpu"], *v["server_cpus"], sep="\n")')
audit_cpu=${bench_config[0]}
server_cpus=("${bench_config[@]:1}")

exec 9>"$bench_home/run.lock"
flock -n 9

if [[ "$mode" == prepare ]]; then
    "$bench_python" benchmark.py prepare --output "$bench_home/case-plan.json"
    exit 0
fi

dest=$(realpath -m -- "${2:-$bench_home/$mode}")
mkdir -- "$dest"
phase=initializing

status() {
    "$bench_python" - "$dest" "$mode" "$phase" "$1" <<'PY'
from datetime import datetime
import json
import os
from pathlib import Path
import sys
dest, mode, phase, status = sys.argv[1:]
path = Path(dest) / "status.json"
tmp = path.with_suffix(".tmp")
tmp.write_text(json.dumps({"mode": mode, "phase": phase, "status": status,
                          "supervisor_pid": os.getppid(), "updated_at": datetime.now().astimezone().isoformat()},
                         indent=2) + "\n")
tmp.replace(path)
PY
}

failed() {
    local exit_status=$?
    if (( exit_status != 0 )); then
        status failed || true
        echo "Run stopped during $phase (exit $exit_status)." >&2
    fi
}
trap failed EXIT

"$bench_python" -c 'import json; print(json.load(open("config.json"))["manuscript_commit"])' > "$dest/manuscript_commit.txt"
if replay_commit=$(git -C "$bench_home" rev-parse --verify HEAD 2>/dev/null); then
    printf '%s\n' "$replay_commit" > "$dest/replay_commit.txt"
fi
sha256sum benchmark.py replay.py summarize.py checker.cpp crossings.cpp config.json run.sh case-plan.json build/build.json \
    > "$dest/software.sha256"
lscpu > "$dest/lscpu.txt"

flags=()
if [[ "$mode" == pilot ]]; then
    flags+=(--pilot)
fi

phase=integer_audit
status running
taskset -c "$audit_cpu" "$bench_python" benchmark.py audit --output "$dest/audit" --cpu "$audit_cpu" "${flags[@]}"

for cpu in "${server_cpus[@]}"; do
    phase="p0_cpu_$cpu"
    status running
    taskset -c "$cpu" "$bench_python" benchmark.py p0 --output "$dest/p0-cpu-$cpu" --cpu "$cpu" "${flags[@]}"
done

phase="p1_cpu_$audit_cpu"
status running
taskset -c "$audit_cpu" "$bench_python" benchmark.py p1 --output "$dest/p1" --cpu "$audit_cpu" "${flags[@]}"

phase=export_tables
status running
"$bench_python" summarize.py "$dest" "${flags[@]}"

phase=done
status complete

