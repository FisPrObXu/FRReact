"""Native installation checks, independent of any registered project or runtime."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


@unittest.skipUnless(sys.platform == "win32", "native Windows only")
class WindowsRuntimeTests(unittest.TestCase):
    def test_shared_and_exclusive_locks(self):
        import fcntl
        from frreact_core.native_status import lock_held

        with TemporaryDirectory() as directory:
            target = Path(directory) / "空 白.lock"
            with target.open("a+b") as owner, target.open("rb") as reader:
                fcntl.flock(owner.fileno(), fcntl.LOCK_EX)
                self.assertTrue(lock_held(target))
                fcntl.flock(owner, fcntl.LOCK_UN)
                fcntl.flock(reader, fcntl.LOCK_SH)
                self.assertFalse(lock_held(target))
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertFalse(lock_held(target))
            self.assertEqual(target.read_bytes(), b"")

    def test_real_process_and_system_memory(self):
        import resource
        from frreact_desktop.core.governance import ResourceProbe

        self.assertGreater(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, 0)
        budget = ResourceProbe([]).budget()
        self.assertGreater(budget.memory_available_gb, 0)
        self.assertGreaterEqual(budget.memory_total_gb, budget.memory_available_gb)

    def test_installed_entry_from_qt(self):
        from PySide6.QtCore import QProcess
        from PySide6.QtWidgets import QApplication
        from frreact_desktop.paths import entry_point
        from frreact_desktop.ui.continuous_ht import MineralDialog
        from geochemistry import component_ht

        if not entry_point().is_file():
            self.skipTest("Build the Windows entry to test its child processes")
        app = QApplication.instance() or QApplication([])
        child = QProcess()
        msg = '中文 含 空格 "试验" \\'
        child.start(str(entry_point()), ["python", "-c",
                    "import sys; sys.stdout.write(sys.argv[-1]*50000)", msg])
        self.assertTrue(child.waitForFinished(60000), child.errorString())
        self.assertEqual(child.exitCode(), 0, bytes(child.readAllStandardError()))
        self.assertEqual(bytes(child.readAllStandardOutput()), msg.encode("utf-8") * 50000)
        expected = component_ht.query(component_ht.SPEQ, 300., 18.6)
        dialog = MineralDialog(source=component_ht.SPEQ)
        try:
            dialog.show()
            app.processEvents()
            dialog.search.click()
            self.assertTrue(dialog.proc.waitForFinished(60000), dialog.proc.errorString())
            app.processEvents()
            self.assertEqual(dialog.table.rowCount(), len(expected), dialog.status.text())
            self.assertTrue(dialog.export.isEnabled())
            self.assertEqual(dialog.rows, expected)
        finally:
            dialog.close()
            dialog.deleteLater()

    def test_ht_loader_does_not_receive_unicode_profile_path(self):
        from contextlib import chdir
        from unittest.mock import patch
        from frreact_desktop.tools import continuous_ht

        def inspect(source, rows, *, database_override):
            path, digest = database_override
            self.assertTrue(str(path).isascii())
            self.assertEqual(path.read_bytes(), b"test")
            return {}

        with TemporaryDirectory(prefix="中文 目录") as directory, chdir(directory), \
                patch.object(continuous_ht.ht, "slice_bytes", return_value=b"test"), \
                patch.object(continuous_ht.ht, "catalogue",
                             return_value={"phreeqc_HT": {"sha256": "test"}}), \
                patch("geochemistry.rc3.fluids.bind_recipes", side_effect=inspect) as loader:
            continuous_ht.calculate("phreeqc_HT", 300, 18.6)
            loader.assert_called_once()
            self.assertFalse(list(Path.cwd().iterdir()))

    def test_start_and_close_with_empty_profile(self):
        from frreact_desktop.paths import FRREACT_HOME
        with TemporaryDirectory() as directory:
            profile = Path(directory) / "中文 路径"
            env = {k: v for k, v in os.environ.items() if not k.startswith("FRREACT_")}
            env.update(FRREACT_DESKTOP_VAR=str(profile / "var"),
                       FRREACT_RESEARCH_ROOT=str(profile / "research"),
                       FRREACT_DESKTOP_TEMPLATES=str(profile / "templates"),
                       QT_QPA_PLATFORM="offscreen")
            proc = subprocess.run(
                [sys.executable, "-s", "-X", "utf8", "-B", "-m", "frreact_desktop",
                 "desktop", "--no-auto-scan", "--quit-after", "0.3"],
                cwd=FRREACT_HOME, env=env, capture_output=True, timeout=90,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr.decode(errors="replace"))
            self.assertTrue((profile / "var/catalog/frreact_catalog.sqlite").is_file())
            self.assertIn("desktop exit code=0",
                          (profile / "var/log/desktop.log").read_text(encoding="utf-8"))
