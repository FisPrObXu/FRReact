"""Exercise real Qt shutdown in a child process so native aborts fail the test."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from PySide6.QtCore import QEvent, QThread, QTimer, qWarning
from PySide6.QtWidgets import QApplication

from frreact_desktop.ui.task_manager import TaskManager


def run_desktop(mode):
    from frreact_desktop.ui.app import main
    from frreact_desktop.ui.mainwindow import MainWindow

    original_show = MainWindow.show
    events = []

    def slow_task(progress, cancelled):
        # The first paint can take seconds on Windows. Start the slow part
        # only after the event loop has actually received the close request.
        deadline = time.monotonic() + 15
        while not cancelled() and time.monotonic() < deadline:
            time.sleep(.01)
        # Outlive the former 1.5 s wait. A CT import cannot always stop mid-read.
        time.sleep(1.9)
        progress(95, "still reading")
        events.append("cancelled" if cancelled() else "completed")

    def show(window):
        original_show(window)
        qWarning("desktop shutdown test")
        window.tasks.run("reader", slow_task, on_result=lambda _: events.append("late callback"))
        if mode == "close":
            QTimer.singleShot(10, window.close)
            QTimer.singleShot(100, lambda: events.append("responsive"))
        else:
            QTimer.singleShot(10, QApplication.exit)

    MainWindow.show = show
    result = main(["--no-auto-scan"])
    expected = (["responsive"] if mode == "close" else []) + ["cancelled"]
    if events != expected:
        raise AssertionError(events)
    return result


class DesktopShutdownTests(unittest.TestCase):
    def test_close_and_forced_event_loop_exit(self):
        for mode in ("close", "exit"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                env = dict(os.environ, QT_QPA_PLATFORM="offscreen",
                           XDG_CONFIG_HOME=str(root / "settings"),
                           FRREACT_DESKTOP_VAR=str(root / "var"),
                           FRREACT_DESKTOP_CATALOG=str(root / "var/catalog/check.sqlite"),
                           FRREACT_RESEARCH_ROOT=str(root / "research"),
                           FRREACT_DESKTOP_PROJECTS=str(root / "research"),
                           FRREACT_LOCAL_STORES="", FRREACT_EXTERNAL_STORES="")
                run = subprocess.run([sys.executable, "-B", "-m",
                                      "tests.desktop.test_desktop_shutdown", mode],
                                     capture_output=True, timeout=40, env=env)
                log = (root / "var/log/desktop.log").read_text(encoding="utf-8")
                self.assertEqual(run.returncode, 0, (run.stderr, log))
                self.assertIn("desktop shutdown test", log)
                self.assertIn("desktop exit code=0", log)
                self.assertNotIn("Unhandled desktop exception", log)

    def test_callbacks_run_on_gui_thread_and_duplicate_names_keep_distinct_rows(self):
        app = QApplication.instance() or QApplication([])
        replies = []

        def reply(value):
            replies.append((QThread.currentThread(), value))

        class Context:
            def changed(self):
                pass

        manager = TaskManager(Context())
        gate = threading.Event()

        def task(progress, cancelled):
            progress(50, "loading grids")
            gate.wait(5)
            return 42

        def failure(progress, cancelled):
            gate.wait(5)
            raise ValueError("test rejection")

        try:
            a = manager.run("same", task, on_result=reply)
            b = manager.run("same", failure, on_error=reply)
            manager._clear_finished()
            self.assertEqual(manager._rows, {a: 0, b: 1})
            gate.set()
            deadline = time.monotonic() + 5
            while manager._workers and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(.005)
            self.assertFalse(manager._workers)
            self.assertEqual([thread for thread, _ in replies], [app.thread()] * 2)
            self.assertIn((app.thread(), 42), replies)
            self.assertIn("test rejection", str(replies))
            self.assertEqual(manager.log.toPlainText().count("loading grids"), 1)
            manager._clear_finished()
            self.assertEqual(manager.table.rowCount(), 0)
        finally:
            gate.set()
            manager.request_shutdown()
            for thread in manager.findChildren(QThread):
                thread.wait()
            manager.deleteLater()
            app.sendPostedEvents(None, QEvent.DeferredDelete)


if __name__ == "__main__":
    raise SystemExit(run_desktop(sys.argv[1]))
