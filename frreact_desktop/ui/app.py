"""Application entry point for FRReact Desktop."""
from __future__ import annotations

import argparse
import faulthandler
import json
import logging
import os
import sys
import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QtMsgType, qInstallMessageHandler
from PySide6.QtGui import QColor, QFont, QIcon, QPalette
from PySide6.QtWidgets import QApplication

from .. import paths
from ..core.catalog import Catalog
from ..core.version import APP_VERSION
from ..core.discovery import DiscoveryService


def configure_application(app: QApplication) -> None:
    app.setApplicationName("FRReact Desktop")
    app.setDesktopFileName("frreact-desktop")
    assets = Path(__file__).resolve().parents[1] / "assets"
    icon = QIcon(str(assets / "FRReact.ico"))
    if not icon.availableSizes():
        icon = QIcon(str(assets / "FRReact.png"))
    app.setWindowIcon(icon)
    app.setOrganizationName("FRReact")
    app.setApplicationVersion(APP_VERSION)
    app.setStyle("Fusion")
    font = QFont()
    font.setFamilies(["DejaVu Sans", "Droid Sans Fallback", "Noto Sans CJK SC"])
    font.setPointSize(10)
    app.setFont(font)
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor("#f7fafc"))
    palette.setColor(QPalette.WindowText, QColor("#1a202c"))
    palette.setColor(QPalette.Base, QColor("#ffffff"))
    palette.setColor(QPalette.AlternateBase, QColor("#f1f5f9"))
    palette.setColor(QPalette.Text, QColor("#1a202c"))
    palette.setColor(QPalette.Button, QColor("#edf2f7"))
    palette.setColor(QPalette.ButtonText, QColor("#1a202c"))
    palette.setColor(QPalette.Highlight, QColor("#2b6cb0"))
    palette.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    palette.setColor(QPalette.ToolTipBase, QColor("#ffffff"))
    palette.setColor(QPalette.ToolTipText, QColor("#1a202c"))
    app.setPalette(palette)


def setup_logging() -> None:
    paths.ensure_dirs()
    desktop_log = logging.FileHandler(paths.LOG_DIR / "desktop.log", encoding="utf-8")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s pid=%(process)d %(levelname)s %(name)s: %(message)s",
        handlers=[desktop_log],
        force=True,
    )
    # Menu shortcuts and pythonw do not necessarily have a console. Keep the
    # descriptor open through interpreter teardown, including native failures.
    faulthandler.enable(file=desktop_log.stream, all_threads=True)
    previous_hook = sys.excepthook

    def exception_hook(exc_type, value, tb):
        logging.error("Unhandled desktop exception", exc_info=(exc_type, value, tb))
        if sys.stderr is not None:
            previous_hook(exc_type, value, tb)

    def qt_message(kind, context, message):
        if kind in (QtMsgType.QtCriticalMsg, QtMsgType.QtFatalMsg, QtMsgType.QtWarningMsg):
            logging.warning("Qt %s: %s", kind.name, message)
        if previous_handler:
            previous_handler(kind, context, message)
        elif sys.stderr is not None:
            print(message, file=sys.stderr)

    sys.excepthook = exception_hook
    previous_handler = qInstallMessageHandler(qt_message)
    logging.info("desktop start %s", APP_VERSION)


def _capture(window, path: Path) -> None:
    """Capture the widget tree synchronously.

    ``QWidget.grab`` is used instead of an X11 root grab so that Qt-rendered
    content (including the offscreen VTK canvas) is always in the captured
    frame, with no server-side lag from the previous tab.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    pixmap = window.grab()
    if pixmap.isNull():
        screen = QApplication.primaryScreen()
        if screen is not None:
            pixmap = screen.grabWindow(0)
    pixmap.save(str(path))
    logging.info("screenshot saved: %s (%sx%s)", path, pixmap.width(), pixmap.height())


def _save_vtk_page(window, path: Path) -> None:
    page = window._pages.get("view3d")
    if page is None:
        return
    try:
        import vtk

        filter_ = vtk.vtkWindowToImageFilter()
        filter_.SetInput(page.render_window)
        filter_.SetScale(2)
        filter_.Update()
        writer = vtk.vtkPNGWriter()
        writer.SetFileName(str(path))
        writer.SetInputConnection(filter_.GetOutputPort())
        writer.Write()
        logging.info("vtk screenshot saved: %s", path)
    except Exception:  # noqa: BLE001
        logging.exception("vtk screenshot failed")


def _run_tour(window, out_dir: Path) -> None:
    """Deterministic screenshot tour used by the WSL acceptance record."""
    out_dir.mkdir(parents=True, exist_ok=True)
    catalog = window.context.catalog
    ph_row = None
    preferred = catalog.query(
        "SELECT f.* FROM field_sets f JOIN variables v ON v.field_set_id=f.id"
        " WHERE v.key='pH' AND f.format='vti' AND f.path LIKE '%::cells.vti'"
        " AND f.path LIKE '%/campaigns/%/milestones/%'"
        " AND EXISTS(SELECT 1 FROM artifacts a WHERE a.run_id=f.run_id"
        " AND a.path LIKE '%streamlines.vtp')"
        " ORDER BY f.time_s LIMIT 1")
    if preferred:
        ph_row = preferred[0]
    else:
        for candidate in catalog.query(
                "SELECT f.* FROM field_sets f JOIN variables v ON v.field_set_id=f.id"
                " WHERE v.key='pH' AND f.format='vti'"
                " AND f.path LIKE '%/campaigns/%/milestones/%'"
                " AND f.path LIKE '%::cells.vti' ORDER BY f.time_s LIMIT 20"):
            ph_row = candidate
            if "::" in candidate["path"]:
                break
    steps: list[tuple[str, callable]] = []

    def capture(name: str):
        def action():
            # No nested event processing here: processEvents would run overdue
            # tour timers recursively and capture a later tab than requested.
            window.repaint()
            _capture(window, out_dir / f"{name}.png")
        return action

    steps.append(("01_welcome", capture("01_welcome")))
    steps.append(("02_results", lambda: (window.open_tab("results", {}),
                                        window._pages["results"].refresh(),
                                        capture("02_results")())))
    if ph_row:
        run_id = str(ph_row["run_id"])
        field_id = str(ph_row["id"])
        steps.append(("03_run_detail", lambda: (window.open_tab("run", {"run_id": run_id}),
                                                capture("03_run_detail")())))
        steps.append(("04_view3d", lambda: (window.open_tab("view3d", {"field_set_id": field_id}),
                                            capture("04_view3d")())))
        steps.append(("04b_view3d_volume", lambda: (_save_vtk_page(
            window, out_dir / "04b_view3d_vtk.png"))))
        steps.append(("04c_streamlines", lambda: (_streamline_tour(window),
                                                  capture("04c_streamlines")())))
        steps.append(("04d_compare", lambda: (_compare_3d_tour(window, catalog),
                                              capture("04d_compare")())))
        steps.append(("05_analysis", lambda: _analysis_tour(window, out_dir, run_id, field_id)))
        steps.append(("05b_compare_series", lambda: (_series_compare_tour(window, catalog),
                                                    capture("05b_compare_series")())))
        steps.append(("05c_cross_plot", lambda: (_cross_plot_tour(window, catalog),
                                                 capture("05c_cross_plot")())))
    steps.append(("06_model", lambda: (_model_tour(window), capture("06_model")())))
    steps.append(("07_databases", lambda: (window.open_tab("databases", {}),
                                           capture("07_databases")())))
    steps.append(("08_experiments", lambda: (_experiment_tour(window),
                                             capture("08_experiments")())))
    demo = catalog.query(
        "SELECT r.id, f.id AS field_id FROM runs r"
        " JOIN projects p ON p.id=r.project_id"
        " JOIN field_sets f ON f.run_id=r.id"
        " WHERE p.kind='synthetic' AND r.status='COMPLETED'"
        " AND r.kind='synthetic' AND f.format='vti'"
        " ORDER BY r.created DESC, f.stage LIMIT 1")
    if demo:
        demo_run = str(demo[0]["id"])
        demo_vti = {"id": str(demo[0]["field_id"])}
        steps.append(("11_demo_run", lambda: (
            window.open_tab("run", {"run_id": demo_run}), capture("11_demo_run")())))
        if demo_vti:
            steps.append(("12_demo_3d", lambda: (
                window.open_tab("view3d", {"field_set_id": demo_vti["id"]}),
                capture("12_demo_3d")())))
        steps.append(("13_ct_package", lambda: (_ct_package_tour(window, catalog),
                                               capture("13_ct_package")())))
        steps.append(("14_ct_class", lambda: (_ct_class_tour(window, catalog),
                                              capture("14_ct_class")())))
    steps.append(("09_compute", lambda: (window.open_tab("compute", {}),
                                         capture("09_compute")())))
    steps.append(("15_templates", lambda: (window.open_tab("templates", {}),
                                           capture("15_templates")())))
    steps.append(("16_chemistry", lambda: (_chemistry_tour(window, catalog),
                                           capture("16_chemistry")())))
    steps.append(("17_samples", lambda: (window.open_tab("samples", {}),
                                         capture("17_samples")())))
    steps.append(("10_results_full", lambda: (window.open_tab("results", {}),
                                              capture("10_results")())))
    delay = 1200
    for index, (name, action) in enumerate(steps):
        def runner(action=action, name=name):
            try:
                action()
            except Exception:  # noqa: BLE001
                logging.exception("tour step failed: %s", name)
        QTimer.singleShot(delay * (index + 1), runner)
    QTimer.singleShot(delay * (len(steps) + 2), lambda: QApplication.quit())


def _ct_package_tour(window, catalog) -> None:
    """Import the optional structure package and show its labels in 3D."""
    from ..core.ct_package import import_ct_package

    project = _synthetic_project(window)
    if project is None:
        return
    package = paths.VAR_DIR/'optional/structure.zip'
    if not package.is_file():
        return
    try:
        run_id, field_set_id = import_ct_package(
            catalog, project["id"], package)
        window.context.changed()
        window.open_tab("view3d", {"field_set_id": field_set_id})
        page = window._pages.get("view3d")
        if page is not None:
            index = page.variable_combo.findData("rock_phase_labels")
            if index >= 0:
                page.variable_combo.setCurrentIndex(index)
                page._render_current()
    except Exception:  # noqa: BLE001
        logging.exception("CT package tour failed")


def _chemistry_tour(window, catalog) -> None:
    window.open_tab("chemistry", {})
    page = window._pages.get("chemistry")
    if page is None:
        return
    row = catalog.query(
        "SELECT id FROM projects WHERE kind='synthetic' LIMIT 1")
    if not row:
        return
    index = page.project_combo.findData(row[0]["id"])
    if index >= 0:
        page.project_combo.setCurrentIndex(index)
    if page.revision_combo.count():
        page.revision_combo.setCurrentIndex(0)


def _ct_class_tour(window, catalog) -> None:
    """Show only one material class of the imported 300^3 CT package."""
    rows = catalog.query(
        "SELECT f.id FROM field_sets f JOIN runs r ON r.id=f.run_id"
        " WHERE f.format='raw' AND r.title LIKE 'CT 结构包%'"
        " ORDER BY f.created DESC LIMIT 1")
    if not rows:
        return
    window.open_tab("view3d", {"field_set_id": rows[0]["id"]})
    page = window._pages.get("view3d")
    if page is None:
        return
    try:
        index = page.variable_combo.findData("rock_phase_labels")
        if index >= 0:
            page.variable_combo.setCurrentIndex(index)
        page._render_current()
        class_index = page.class_combo.findData(2.0)
        if class_index >= 0:
            page.class_combo.setCurrentIndex(class_index)
            page._render_current()
    except Exception:  # noqa: BLE001
        logging.exception("CT class tour failed")


def _compare_3d_tour(window, catalog) -> None:
    rows = catalog.query(
        "SELECT f.* FROM field_sets f JOIN variables v ON v.field_set_id=f.id"
        " WHERE v.key='pH' AND f.format='vti' AND f.path LIKE '%::cells.vti'"
        " AND f.path LIKE '%/campaigns/%/milestones/%'"
        " ORDER BY f.time_s DESC LIMIT 2")
    if len(rows) >= 2:
        window.open_tab("compare3d", {"field_a": rows[0]["id"], "field_b": rows[1]["id"]})


def _streamline_tour(window) -> None:
    page = window._pages.get("view3d")
    if page is None:
        return
    if page.streamlines_check.isEnabled():
        page.streamlines_check.setChecked(True)
        page._render_current()


def _synthetic_project(window):
    catalog = window.context.catalog
    rows = catalog.query("SELECT * FROM projects WHERE kind='synthetic' ORDER BY updated DESC")
    return rows[0] if rows else None


def _model_tour(window) -> None:
    window.open_tab("model", {})
    page = window._pages.get("model")
    project = _synthetic_project(window)
    if page is None or project is None:
        return
    index = page.project_combo.findData(project["id"])
    if index >= 0:
        page.project_combo.setCurrentIndex(index)
        page._load_revision_list()


def _experiment_tour(window) -> None:
    window.open_tab("experiments", {})
    page = window._pages.get("experiments")
    project = _synthetic_project(window)
    if page is None or project is None:
        return
    index = page.project_combo.findData(project["id"])
    if index >= 0:
        page.project_combo.setCurrentIndex(index)
        page._reload_revisions()
    try:
        page.build_preview()
    except Exception:  # noqa: BLE001
        logging.exception("experiment preview tour failed")


def _cross_plot_tour(window, catalog) -> None:
    window.open_tab("analysis", {})
    page = window._pages.get("analysis")
    if page is None:
        return
    row = catalog.query(
        "SELECT f.id, f.run_id, r.project_id FROM field_sets f"
        " JOIN variables v ON v.field_set_id=f.id"
        " JOIN runs r ON r.id=f.run_id JOIN projects p ON p.id=r.project_id"
        " WHERE v.key='pH' AND f.format='vti' AND p.kind='synthetic'"
        " ORDER BY f.time_s LIMIT 1")
    if not row:
        return
    try:
        page.project_combo.setCurrentIndex(
            max(0, page.project_combo.findData(row[0]["project_id"])))
        page.run_combo.setCurrentIndex(max(0, page.run_combo.findData(row[0]["run_id"])))
        index = page.field_combo.findData(row[0]["id"])
        if index >= 0:
            page.field_combo.setCurrentIndex(index)
        index = page.operation_combo.findData("cross")
        if index >= 0:
            page.operation_combo.setCurrentIndex(index)
        for combo, key in ((page.variable_combo, "pH"),
                           (page.variable2_combo, "pressure_Pa"),
                           (page.color_combo, "temperature_C")):
            idx = combo.findData(key)
            if idx >= 0:
                combo.setCurrentIndex(idx)
        page.execute()
    except Exception:  # noqa: BLE001
        logging.exception("cross plot tour failed")


def _series_compare_tour(window, catalog) -> None:
    window.open_tab("analysis", {})
    page = window._pages.get("analysis")
    if page is None:
        return
    runs = catalog.query(
        "SELECT r.id AS run_id, r.project_id,"
        " COUNT(DISTINCT f.time_s) AS nodes"
        " FROM runs r JOIN field_sets f ON f.run_id=r.id"
        " JOIN variables v ON v.field_set_id=f.id"
        " WHERE v.key='pH' AND f.format='vti' AND f.path LIKE '%::cells.vti'"
        " AND f.path LIKE '%/campaigns/%/milestones/%'"
        " AND f.time_s IS NOT NULL AND r.scenario_id<>''"
        " GROUP BY r.scenario_id"
        " HAVING COUNT(DISTINCT f.time_s) > 1"
        " ORDER BY nodes DESC LIMIT 2")
    if len(runs) < 2:
        return
    try:
        page.project_combo.setCurrentIndex(
            max(0, page.project_combo.findData(runs[0]["project_id"])))
        page.run_combo.setCurrentIndex(max(0, page.run_combo.findData(runs[0]["run_id"])))
        page.run2_combo.setCurrentIndex(max(0, page.run2_combo.findData(runs[1]["run_id"])))
        index = page.operation_combo.findData("series_compare")
        if index >= 0:
            page.operation_combo.setCurrentIndex(index)
        ph_index = page.variable_combo.findData("pH")
        if ph_index >= 0:
            page.variable_combo.setCurrentIndex(ph_index)
        page.execute()
    except Exception:  # noqa: BLE001
        logging.exception("series comparison tour failed")


def _analysis_tour(window, out_dir: Path, run_id: str = "", field_set_id: str = "") -> None:
    page = window._pages.get("analysis")
    if page is None:
        window.open_tab("analysis", {})
        page = window._pages.get("analysis")
    try:
        catalog = window.context.catalog
        field_row = catalog.get_field_set(field_set_id) if field_set_id else None
        run_row = catalog.get_run(run_id) if run_id else None
        if field_row is not None:
            run_row = catalog.get_run(field_row["run_id"]) or run_row
            run_id = field_row["run_id"]
        if run_row is not None:
            p_index = page.project_combo.findData(run_row["project_id"])
            if p_index >= 0:
                page.project_combo.setCurrentIndex(p_index)
            r_index = page.run_combo.findData(run_id)
            if r_index >= 0:
                page.run_combo.setCurrentIndex(r_index)
            page._run_changed()
        index = page.field_combo.findData(field_set_id)
        if index >= 0:
            page.field_combo.setCurrentIndex(index)
        else:
            for candidate in range(page.field_combo.count()):
                label = page.field_combo.itemText(candidate)
                if "VTI" in label:
                    page.field_combo.setCurrentIndex(candidate)
                    break
        ph_index = page.variable_combo.findData("pH")
        if ph_index >= 0:
            page.variable_combo.setCurrentIndex(ph_index)
        op = page.operation_combo.findData("whole")
        if op >= 0:
            page.operation_combo.setCurrentIndex(op)
        page.execute()
    except Exception:  # noqa: BLE001
        logging.exception("analysis tour failed")
    _capture(window, out_dir / "05_analysis.png")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FRReact Desktop")
    parser.add_argument("--scan", action="store_true", help="扫描本地科研存储后启动")
    parser.add_argument("--scan-external", action="store_true", help="扫描外部 /mnt/e 存储")
    parser.add_argument("--only-scan", action="store_true", help="只执行扫描并退出")
    parser.add_argument("--tour", metavar="DIR", help="运行截图验收流程并退出")
    parser.add_argument("--screenshot", metavar="PATH", help="窗口截图后退出")
    parser.add_argument("--quit-after", type=float, default=0.0, help="N 秒后退出")
    parser.add_argument("--catalog", metavar="PATH", help="覆盖 SQLite 目录路径")
    parser.add_argument("--no-auto-scan", action="store_true")
    parser.add_argument("--version", action="store_true", help="打印版本与目录 schema 后退出")
    args = parser.parse_args(argv)

    if args.version:
        from ..core.version import describe

        print(json.dumps(describe(), ensure_ascii=False, indent=2))
        return 0
    setup_logging()
    paths.ensure_dirs()

    catalog = Catalog(args.catalog)
    if args.only_scan:
        def progress(message: str, fraction: float) -> None:
            print(f"[{fraction * 100:5.1f}%] {message}", flush=True)

        budget = int(os.environ.get(
            "FRREACT_SCAN_BUDGET_S", 600 if args.scan_external else 180))
        service = DiscoveryService(catalog, progress=progress, with_fields=True,
                                   budget_s=budget)
        if not args.scan_external:
            os.environ["FRREACT_EXTERNAL_STORES"] = ""
        report = service.scan()
        print(report.as_text())
        print(json.dumps(catalog.summaries(), ensure_ascii=False, indent=2))
        return 0

    from .context import AppContext
    from .mainwindow import MainWindow

    QApplication.setAttribute(Qt.AA_ShareOpenGLContexts, True)
    app = QApplication(sys.argv[:1])
    configure_application(app)
    context = AppContext(catalog)
    window = MainWindow(context, auto_scan=args.scan or args.scan_external,
                        scan_external=args.scan_external)
    # Destroy the parent tree while Qt still processes DeferredDelete. Leaving
    # individual button wrappers to PySide's interpreter shutdown is unordered.
    app.aboutToQuit.connect(window.finish_workers)
    app.aboutToQuit.connect(window.deleteLater)
    window.show()
    if os.environ.get("FRREACT_REMOTE_VIEW") == "1":
        # The local Xvfb has no window manager; pin the window at the root origin
        # so the browser viewer sees a stable, fully visible frame.
        window.move(0, 0)
    if not args.no_auto_scan and not (args.scan or args.scan_external):
        if catalog.scalar("SELECT COUNT(*) FROM runs", default=0) == 0:
            QTimer.singleShot(600, window.scan_stores)
        elif DiscoveryService.has_unindexed_project(catalog):
            QTimer.singleShot(600, window.refresh_registered_results)
    if args.screenshot:
        target = Path(args.screenshot)
        QTimer.singleShot(4000, lambda: (_capture(window, target),
                                         window.context.notify("截图完成")))
        QTimer.singleShot(4600, app.quit)
    if args.tour:
        _run_tour(window, Path(args.tour))
    if args.quit_after:
        QTimer.singleShot(int(args.quit_after * 1000), app.quit)
    started = time.time()
    code = app.exec()
    catalog.close()
    logging.info("desktop exit code=%s after %.1fs", code, time.time() - started)
    return code
