#!/usr/bin/env bash
# Run only in a fresh, extracted source tree on Linux/WSL.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
sources=$(realpath "${1:?path to the two native source archives}")
[[ ! -e var && ! -e .pydeps ]] || { echo "Use a fresh extraction" >&2; exit 2; }
unset PYTHONHOME PYTHONPATH FRREACT_PYTHON FRREACT_ROOT FRREACT_PYDEPS
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3.12 -m venv var/runtime/analysis/venv
python_bin="$root/var/runtime/analysis/venv/bin/python"
"$python_bin" -I -m pip install -r requirements-desktop.txt -r requirements-native.txt
"$python_bin" -I -m pip check
"$python_bin" -I -B tools/build_native_example.py "$sources" var/pair-runtime
"$python_bin" -I -B examples/quickstart/check_native_pair.py --runtime var/pair-runtime --database var/pair-runtime/phreeqc.dat
bin/frreact verify
bin/frreact test
QT_QPA_PLATFORM=offscreen "$python_bin" -I -B tools/check_manual.py
QT_QPA_PLATFORM=offscreen "$python_bin" -I -B tools/check_qt_workflow.py
echo "Record platform, dependency versions, logs and interactive display checks separately."
