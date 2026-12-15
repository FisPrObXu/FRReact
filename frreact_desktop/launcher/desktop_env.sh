#!/usr/bin/env bash
# Shared desktop runtime environment. Source this file (do not execute it).
# Resolves the already-validated research Python + private PySide6 directory.
# The desktop package is part of the main FRReact checkout: HOME is the repo root.
FRREACT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
FRREACT_HERE="$FRREACT_ROOT"
FRREACT_SYSROOT="${FRREACT_SYSROOT:-$FRREACT_ROOT/var/sysroot}"
FRREACT_PYDEPS="${FRREACT_PYDEPS:-$FRREACT_ROOT/.pydeps}"

_resolve_python() {
  local candidate
  for candidate in \
    "${FRREACT_PYTHON:-}" \
    "$FRREACT_ROOT/.venv-desktop/bin/python" \
    "$FRREACT_ROOT/var/runtime/analysis/venv/bin/python" \
    "$FRREACT_ROOT/.venv/bin/python"; do
    [[ -n "$candidate" && -x "$candidate" ]] || continue
    if PYTHONPATH="$FRREACT_ROOT:$FRREACT_PYDEPS${PYTHONPATH:+:$PYTHONPATH}" \
       "$candidate" - <<'PY' >/dev/null 2>&1
import importlib.util
for name in ("vtk", "numpy", "matplotlib", "PySide6", "PIL"):
    if importlib.util.find_spec(name) is None:
        raise SystemExit(1)
PY
    then
      echo "$candidate"
      return 0
    fi
  done
  return 1
}

FRREACT_PYTHON="$(_resolve_python || true)"
if [[ -z "$FRREACT_PYTHON" ]]; then
  echo "找不到可用的桌面 Python 环境。" >&2
  echo "请确认科研 venv（VTK/NumPy/Matplotlib）与 .pydeps（PySide6）存在。" >&2
  return 1 2>/dev/null || exit 1
fi
export FRREACT_PYTHON
PYTHON="$FRREACT_PYTHON"
export PYTHON
export FRREACT_PYDEPS
export FRREACT_SYSROOT
export FRREACT_DESKTOP_HOME="$FRREACT_ROOT"
export FRREACT_RESEARCH_ROOT="${FRREACT_RESEARCH_ROOT-$FRREACT_ROOT/research}"
# Registered legacy stores are only read through the current project's manifest.
export FRREACT_LOCAL_STORES="${FRREACT_LOCAL_STORES-$FRREACT_RESEARCH_ROOT}"
export FRREACT_EXTERNAL_STORES="${FRREACT_EXTERNAL_STORES-}"
export PYTHONPATH="$FRREACT_ROOT:$FRREACT_PYDEPS${PYTHONPATH:+:$PYTHONPATH}"
if [[ -d "$FRREACT_SYSROOT/usr/lib/x86_64-linux-gnu" ]]; then
  export LD_LIBRARY_PATH="$FRREACT_SYSROOT/usr/lib/x86_64-linux-gnu:$FRREACT_SYSROOT/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
