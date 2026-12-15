"""Run unittest discovery with a single Qt application and ordered destruction."""
import gc
import sys
import unittest

from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication


def main():
    app = QApplication.instance() or QApplication([])
    try:
        # Use unittest's CLI parser and exit status, including filters and errors.
        unittest.main(module=None, argv=[sys.argv[0], "discover", "-s", "tests/desktop",
                                         "-p", "test_*.py", *sys.argv[1:]])
    finally:
        # Destroy widgets (including VTK render windows) while Qt is still alive.
        for window in app.topLevelWidgets():
            window.close()
            window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()
        gc.collect()
        app.shutdown()


if __name__ == "__main__":
    main()
