#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$root"
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
python="${G7_PYTHON:-python3}"
if [[ -z "${G7_PYTHON:-}" && -x "$root/.venv/bin/python" ]]; then
  python="$root/.venv/bin/python"
fi
case "${1:-status}" in
  status|storage-check|runtime-check|run) exec "$python" -B -u src/worker_trial.py "${1:-status}" ;;
  check) exec "$python" -B src/preflight.py --pure ;;
  verify) exec "$python" -B src/preflight.py ;;
  restart-check) shift; exec "$python" -B src/restart_check.py "$@" ;;
  *) echo 'Usage: ./g7.sh [status|check|runtime-check|storage-check|restart-check|verify|run]' >&2; exit 2 ;;
esac
