#!/usr/bin/env python3
"""Local-only MJPEG web viewer + XTEST input bridge for FRReact Desktop.

Used only when WSLg is unavailable.  It captures the private Xvfb display and
lets a browser on the same machine send pointer/keyboard events through XTEST.
Binds to 127.0.0.1 by default and requires a random token in every URL.
No external assets, no network listener beyond the requested local port.
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import io
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

from PIL import ImageGrab

LOG_PATH = Path(__file__).resolve().parents[1] / "var" / "log" / "x11_web_viewer.log"
ICON_PATH = Path(__file__).resolve().parents[1] / "assets" / "FRReact.ico"


def log(message: str) -> None:
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {message}\n")
    except OSError:
        pass


class XTestBridge:
    SPECIAL = {
        "Enter": "Return", " ": "space", "Backspace": "BackSpace",
        "Tab": "Tab", "Escape": "Escape", "Delete": "Delete",
        "Home": "Home", "End": "End", "PageUp": "Prior", "PageDown": "Next",
        "ArrowLeft": "Left", "ArrowRight": "Right", "ArrowUp": "Up",
        "ArrowDown": "Down", "Insert": "Insert",
    }
    MODIFIERS = {"Shift": "Shift_L", "Control": "Control_L",
                 "Alt": "Alt_L", "Meta": "Super_L"}

    def __init__(self, display: str):
        os.environ["DISPLAY"] = display
        x11_name = ctypes.util.find_library("X11")
        xtst_name = ctypes.util.find_library("Xtst")
        if not x11_name or not xtst_name:
            raise RuntimeError("libX11 / libXtst 不可用，无法发送鼠标键盘事件")
        self.xlib = ctypes.CDLL(x11_name)
        self.xtst = ctypes.CDLL(xtst_name)
        self.xlib.XOpenDisplay.argtypes = [ctypes.c_char_p]
        self.xlib.XOpenDisplay.restype = ctypes.c_void_p
        self.xlib.XDefaultScreen.argtypes = [ctypes.c_void_p]
        self.xlib.XDefaultScreen.restype = ctypes.c_int
        self.xlib.XRootWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.xlib.XRootWindow.restype = ctypes.c_ulong
        self.xlib.XFlush.argtypes = [ctypes.c_void_p]
        self.xlib.XStringToKeysym.argtypes = [ctypes.c_char_p]
        self.xlib.XStringToKeysym.restype = ctypes.c_ulong
        self.xlib.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        self.xlib.XKeysymToKeycode.restype = ctypes.c_ubyte
        self.xlib.XSetInputFocus.argtypes = [ctypes.c_void_p, ctypes.c_ulong,
                                             ctypes.c_int, ctypes.c_ulong]
        self.xlib.XSetErrorHandler.argtypes = [ctypes.c_void_p]
        self.xlib.XSetErrorHandler.restype = ctypes.c_void_p
        self.xlib.XRaiseWindow.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        self.xtst.XTestFakeMotionEvent.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_ulong]
        self.xtst.XTestFakeButtonEvent.argtypes = [
            ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong]
        self.xtst.XTestFakeKeyEvent.argtypes = [
            ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong]
        # Keep an Xlib error handler installed: focusing a helper/unmapped window
        # must not terminate this long-running viewer process.
        self._error_handler = ctypes.CFUNCTYPE(
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)(
                lambda _display, _event: 0)
        self.xlib.XSetErrorHandler(self._error_handler)
        self.display = self.xlib.XOpenDisplay(None)
        if not self.display:
            raise RuntimeError(f"无法打开 X display：{display}")
        self.screen = self.xlib.XDefaultScreen(self.display)
        self.lock = threading.RLock()
        self.xkb = getattr(self.xlib, "XkbKeycodeToKeysym", None)
        if self.xkb is not None:
            self.xkb.argtypes = [ctypes.c_void_p, ctypes.c_ubyte, ctypes.c_int,
                                 ctypes.c_int]
            self.xkb.restype = ctypes.c_ulong

    def _flush(self) -> None:
        self.xlib.XFlush(self.display)

    def motion(self, x: int, y: int) -> None:
        with self.lock:
            self.xtst.XTestFakeMotionEvent(self.display, self.screen, int(x), int(y), 0)
            self._flush()

    def button(self, number: int, down: bool) -> None:
        with self.lock:
            self.xtst.XTestFakeButtonEvent(self.display, int(number), 1 if down else 0, 0)
            self._flush()

    def wheel(self, direction: int) -> None:
        button = 4 if direction > 0 else 5
        self.button(button, True)
        self.button(button, False)

    def _keysym(self, key: str) -> int:
        name = self.MODIFIERS.get(key) or self.SPECIAL.get(key)
        if name is None:
            if len(key) != 1:
                return 0
            name = key
        return int(self.xlib.XStringToKeysym(name.encode("utf-8")))

    def _code_and_shift(self, keysym: int) -> tuple[int, bool]:
        code = int(self.xlib.XKeysymToKeycode(self.display, keysym))
        shift = False
        if code and self.xkb is not None:
            try:
                low = int(self.xkb(self.display, code, 0, 0))
                high = int(self.xkb(self.display, code, 0, 1))
                shift = (high == keysym and low != keysym)
            except Exception:  # noqa: BLE001
                shift = False
        return code, shift

    def key(self, key: str, down: bool) -> None:
        keysym = self._keysym(key)
        if not keysym:
            return
        code, shift = self._code_and_shift(keysym)
        if not code:
            return
        with self.lock:
            if shift and down:
                self.xtst.XTestFakeKeyEvent(
                    self.display, int(self.xlib.XKeysymToKeycode(
                        self.display, self.xlib.XStringToKeysym(b"Shift_L"))), 1, 0)
            self.xtst.XTestFakeKeyEvent(self.display, code, 1 if down else 0, 0)
            if shift and not down:
                self.xtst.XTestFakeKeyEvent(
                    self.display, int(self.xlib.XKeysymToKeycode(
                        self.display, self.xlib.XStringToKeysym(b"Shift_L"))), 0, 0)
            self._flush()

    def focus(self, title: str = "FRReact") -> dict:
        try:
            out = subprocess.check_output(
                ["xwininfo", "-root", "-tree"], text=True, timeout=5,
                env={**os.environ, "DISPLAY": os.environ.get("DISPLAY", ":99")})
        except (OSError, subprocess.SubprocessError) as exc:
            return {"ok": False, "error": str(exc)}
        candidates: list[tuple[int, str, str, int, int]] = []
        for line in out.splitlines():
            match = re.match(r'\s*(0x[0-9a-fA-F]+)\s+"([^"]*)"', line)
            if not match:
                continue
            size = re.search(r'(\d+)x(\d+)\+(?:-?\d+)\+(?:-?\d+)', line)
            if not size:
                continue
            width, height = int(size.group(1)), int(size.group(2))
            if width < 120 or height < 60:
                continue
            window_id, name = int(match.group(1), 16), match.group(2)
            # The default title "FRReact" is a namespace, not a literal filter:
            # include dialogs (e.g. "无法创建演示项目") whose own title does not
            # contain FRReact.  The Xvfb display is private to this app.
            if title.lower() in ("frreact", "") or title.lower() in name.lower():
                candidates.append((window_id, match.group(1), name, width, height))
        if not candidates:
            return {"ok": False, "error": f"未找到标题包含 {title!r} 的可见窗口"}

        def is_main(candidate) -> bool:
            name = candidate[2]
            return "科研工作台" in name or name.strip().startswith("FRReact Desktop")

        # Prefer a dialog/modal over the main window.  The local Xvfb has no
        # window manager, so raising the main window would hide a blocking
        # QMessageBox behind it (making the whole UI appear unclickable).
        dialogs = [item for item in candidates if not is_main(item)]
        chosen = max(dialogs or candidates, key=lambda item: item[3] * item[4])
        window_id, hex_id, name, width, height = chosen
        with self.lock:
            if dialogs:
                self.xlib.XRaiseWindow(self.display, window_id)
            self.xlib.XSetInputFocus(self.display, window_id, 2, 0)
            self._flush()
        return {"ok": True, "window": hex_id, "title": name,
                "size": f"{width}x{height}", "dialog": bool(dialogs)}


class Viewer:
    def __init__(self, display: str, token: str, host: str, port: int,
                 title: str, quality: int = 72):
        self.token = token
        self.host = host
        self.port = port
        self.title = title
        self.quality = quality
        self.bridge = XTestBridge(display)
        self.started = time.time()
        self.frame_count = 0
        self.last_frame = b""
        self.lock = threading.Lock()

    def frame(self) -> bytes:
        image = ImageGrab.grab()
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, "JPEG", quality=self.quality, optimize=False)
        data = buffer.getvalue()
        with self.lock:
            self.frame_count += 1
            self.last_frame = data
        return data

    def dispatch(self, payload: dict) -> dict:
        kind = str(payload.get("type") or "")
        try:
            if kind == "motion":
                self.bridge.motion(int(payload.get("x", 0)), int(payload.get("y", 0)))
            elif kind == "button":
                self.bridge.button(int(payload.get("button", 1)),
                                   bool(payload.get("down")))
            elif kind == "wheel":
                self.bridge.wheel(int(payload.get("direction", -1)))
            elif kind == "key":
                self.bridge.key(str(payload.get("key") or ""),
                                bool(payload.get("down")))
            elif kind == "focus":
                return self.bridge.focus(str(payload.get("title") or self.title))
            else:
                return {"ok": False, "error": f"未知事件：{kind}"}
            return {"ok": True}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": str(exc)}


HTML = """<!doctype html>
<html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FRReact Desktop 本地显示</title>
<link rel="icon" href="/favicon.ico?token=__ICON_TOKEN__" type="image/x-icon">
<style>
 html,body{margin:0;height:100%;background:#111827;color:#e5e7eb;font:13px system-ui,sans-serif}
 #bar{display:flex;gap:10px;align-items:center;padding:6px 10px;background:#1f2937}
 #bar b{font-size:14px} #status{color:#9ca3af} #hint{position:absolute;left:50%;top:50%;
 transform:translate(-50%,-50%);background:rgba(17,24,39,.82);padding:10px 16px;border-radius:6px;
 pointer-events:none;transition:opacity .25s}
 #wrap{position:relative;height:calc(100% - 34px);overflow:auto;background:#000}
 #screen{display:block;max-width:100%;height:auto;margin:0 auto;outline:0;cursor:default}
 button{background:#374151;color:#e5e7eb;border:1px solid #4b5563;border-radius:4px;padding:4px 10px;cursor:pointer}
 button:hover{background:#4b5563}
</style></head><body>
<div id="bar"><b>FRReact Desktop · 临时本地显示</b><span id="status">连接中…</span>
<button id="focus">聚焦窗口</button><button id="reload">刷新画面</button>
<span style="color:#9ca3af">仅本机 127.0.0.1；WSLg 可用后请改用正式显示</span></div>
<div id="wrap"><img id="screen" tabindex="0" alt="FRReact Desktop">
<div id="hint">点击画面后即可用鼠标和键盘操作</div></div>
<script>
const TOKEN=__TOKEN__;
const img=document.getElementById('screen'), status=document.getElementById('status'), hint=document.getElementById('hint');
let moving=false, pending=null, delay=300, focused=false;
function post(payload){
  fetch('/event?token='+encodeURIComponent(TOKEN),{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify(payload),keepalive:true}).then(r=>r.json()).then(d=>{
      if(d.ok && payload.type==='focus'){ focused=true; hint.style.opacity='0'; }
    }).catch(()=>{});
}
function focusWindow(){ post({type:'focus',title:'FRReact'}); }
setInterval(focusWindow, 1500);
function refresh(){ img.src='/frame?token='+encodeURIComponent(TOKEN)+'&t='+Date.now(); }
function coords(ev){
  const r=img.getBoundingClientRect();
  const nw=img.naturalWidth||r.width, nh=img.naturalHeight||r.height;
  return {x:Math.round((ev.clientX-r.left)*nw/r.width), y:Math.round((ev.clientY-r.top)*nh/r.height)};
}
img.addEventListener('load',()=>{ status.textContent='已连接 · '+img.naturalWidth+'×'+img.naturalHeight;
  if(!focused) focusWindow(); setTimeout(refresh, delay); });
img.addEventListener('error',()=>{ status.textContent='等待桌面窗口…'; setTimeout(refresh,1000); });
img.addEventListener('click',()=>{ img.focus(); focusWindow(); });
img.addEventListener('mousedown',ev=>{ ev.preventDefault(); img.focus(); focusWindow();
  const p=coords(ev); post({type:'button',button:ev.button+1,down:true}); });
img.addEventListener('mouseup',ev=>{ ev.preventDefault();
  post({type:'button',button:ev.button+1,down:false}); });
img.addEventListener('contextmenu',ev=>ev.preventDefault());
img.addEventListener('mousemove',ev=>{ if(moving) return; moving=true;
  const p=coords(ev); setTimeout(()=>{ post({type:'motion',x:p.x,y:p.y}); moving=false; },40); });
img.addEventListener('wheel',ev=>{ ev.preventDefault();
  post({type:'wheel',direction:ev.deltaY<0?1:-1}); },{passive:false});
img.addEventListener('keydown',ev=>{ ev.preventDefault(); img.focus();
  post({type:'key',key:ev.key,down:true}); });
img.addEventListener('keyup',ev=>{ ev.preventDefault();
  post({type:'key',key:ev.key,down:false}); });
document.getElementById('focus').addEventListener('click',focusWindow);
document.getElementById('reload').addEventListener('click',refresh);
refresh();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    viewer: Viewer | None = None
    server_version = "FRReactLocalViewer/1"

    def log_message(self, fmt, *args):  # noqa: A003
        log(f"{self.address_string()} {fmt % args}")

    def _token_ok(self, parsed) -> bool:
        supplied = (parse_qs(parsed.query).get("token") or [""])[0]
        return secrets.compare_digest(supplied, self.viewer.token)

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store, max-age=0")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            body = json.dumps({"ok": True, "frames": self.viewer.frame_count,
                               "uptime_s": round(time.time() - self.viewer.started, 1)}).encode()
            return self._send(200, body, "application/json")
        if not self._token_ok(parsed):
            return self._send(403, b"forbidden", "text/plain")
        if parsed.path == "/":
            page = HTML.replace("__ICON_TOKEN__", quote(self.viewer.token, safe=""))
            return self._send(200, page.replace("__TOKEN__", json.dumps(self.viewer.token)).encode(),
                              "text/html; charset=utf-8")
        if parsed.path == "/favicon.ico":
            return self._send(200, ICON_PATH.read_bytes(), "image/x-icon")
        if parsed.path == "/frame":
            try:
                data = self.viewer.frame()
            except Exception as exc:  # noqa: BLE001
                log(f"frame error: {exc}")
                return self._send(503, b"frame unavailable", "text/plain")
            return self._send(200, data, "image/jpeg")
        return self._send(404, b"not found", "text/plain")

    def do_POST(self):  # noqa: N802
        parsed = urlparse(self.path)
        if not self._token_ok(parsed):
            return self._send(403, b"forbidden", "text/plain")
        if parsed.path != "/event":
            return self._send(404, b"not found", "text/plain")
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        except (ValueError, OSError):
            return self._send(400, b"bad json", "text/plain")
        result = self.viewer.dispatch(payload)
        return self._send(200, json.dumps(result).encode(), "application/json")


def main() -> int:
    parser = argparse.ArgumentParser(description="FRReact local X11 web viewer")
    parser.add_argument("--display", default=os.environ.get("DISPLAY", ":99"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6088)
    parser.add_argument("--token", default="")
    parser.add_argument("--title", default="FRReact")
    parser.add_argument("--quality", type=int, default=72)
    args = parser.parse_args()
    token = args.token or secrets.token_urlsafe(18)
    viewer = Viewer(args.display, token, args.host, args.port, args.title, args.quality)
    Handler.viewer = viewer
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    log(f"listening on {args.host}:{args.port} display={args.display}")
    print(json.dumps({"ok": True, "url": f"http://{args.host}:{args.port}/?token={token}",
                      "host": args.host, "port": args.port, "token": token}), flush=True)

    def stop(_signum, _frame):
        log("signal received, shutting down")
        # shutdown() must not run on the serve_forever() thread.
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        server.server_close()
        log("server closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
