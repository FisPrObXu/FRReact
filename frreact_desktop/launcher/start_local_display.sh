#!/usr/bin/env bash
# Start (or reuse) a local X11 display for desktop development.
#
# Executed:  starts Xvfb and prints how to export DISPLAY.
# Sourced:   exports DISPLAY/LD_LIBRARY_PATH/LIBGL_ALWAYS_SOFTWARE into the
#            current shell:  source scripts/start_local_display.sh
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SYSROOT="$HERE/var/sysroot"
DISPLAY_NUM="${FRREACT_DISPLAY_NUM:-99}"
SOURCED=0
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  SOURCED=1
fi
if [[ "$SOURCED" == 0 ]]; then
  set -uo pipefail
fi

export_display_env() {
  export DISPLAY=":${DISPLAY_NUM}"
  export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"
  export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
  if [[ -d "$SYSROOT/usr/lib/x86_64-linux-gnu" ]]; then
    export LD_LIBRARY_PATH="$SYSROOT/usr/lib/x86_64-linux-gnu:$SYSROOT/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
  export XKB_CONFIG_ROOT="$SYSROOT/usr/share/X11/xkb"
}

main() {
  if [[ -n "${DISPLAY:-}" && -S "/tmp/.X11-unix/X${DISPLAY#*:}" ]]; then
    echo "使用现有显示：DISPLAY=$DISPLAY"
    return 0
  fi
  if [[ -n "${WAYLAND_DISPLAY:-}" ]]; then
    echo "检测到 Wayland（WSLg）：WAYLAND_DISPLAY=$WAYLAND_DISPLAY"
    return 0
  fi
  if [[ -S "/tmp/.X11-unix/X${DISPLAY_NUM}" ]]; then
    echo "复用已运行的本地显示 :${DISPLAY_NUM}"
    export_display_env
    if [[ "$SOURCED" == 0 ]]; then
      echo "当前 shell 不会自动继承；请使用：source scripts/start_local_display.sh"
      echo "export DISPLAY=:${DISPLAY_NUM}"
    fi
    return 0
  fi
  if [[ ! -x "$SYSROOT/bin/Xvfb" ]]; then
    echo "未找到本地 Xvfb；先运行 scripts/bootstrap_local_display.sh" >&2
    return 1
  fi
  mkdir -p /tmp/.X11-unix /tmp/xkb
  chmod 1777 /tmp/.X11-unix 2>/dev/null || true
  export LD_LIBRARY_PATH="$SYSROOT/usr/lib/x86_64-linux-gnu:$SYSROOT/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export XKB_CONFIG_ROOT="$SYSROOT/usr/share/X11/xkb"
  export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"
  nohup "$SYSROOT/bin/Xvfb" ":${DISPLAY_NUM}" -screen 0 1680x1050x24 \
    -xkbdir "$SYSROOT/usr/share/X11/xkb" -listen tcp -nolisten local -noreset \
    > "$HERE/var/log/xvfb.log" 2>&1 &
  echo $! > "$HERE/var/xvfb.pid"
  for _ in $(seq 1 40); do
    [[ -S "/tmp/.X11-unix/X${DISPLAY_NUM}" ]] && break
    sleep 0.25
  done
  if [[ ! -S "/tmp/.X11-unix/X${DISPLAY_NUM}" ]]; then
    echo "本地显示启动失败，见 var/log/xvfb.log" >&2
    return 1
  fi
  echo "本地显示已启动：DISPLAY=:${DISPLAY_NUM}"
  export_display_env
  if [[ "$SOURCED" == 0 ]]; then
    echo "当前 shell 不会自动继承；请使用：source scripts/start_local_display.sh"
    echo "export DISPLAY=:${DISPLAY_NUM}"
  fi
  return 0
}

main "$@"
status=$?
if [[ "$SOURCED" == 1 ]]; then
  return "$status"
else
  exit "$status"
fi
