"""Native Qt main window: menus, docks, tabbed workspace, safety status."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PySide6.QtCore import QSettings, QThread, QThreadPool, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence, QWindow
from PySide6.QtWidgets import (
    QApplication, QDialog, QDockWidget, QFileDialog, QInputDialog, QLabel,
    QMainWindow, QMessageBox, QTabWidget, QWidget,
)

from .. import paths
from .analysis_studio import AnalysisStudio
from .compare3d import Compare3DPage
from .compute_manager import ComputeManagerPage, NewRunDialog
from .native_window import NativeQueueDialog, NativeWindowDialog
from .a0_build import A0BuildDialog
from .manual import ManualDialog, PAGE_TOPICS
from .chemistry_system import ChemistrySystemPage
from .database_manager import DatabaseManagerPage
from .dispatch_center import DispatchCenterPage
from .experiment_designer import ExperimentDesignerPage
from .model_builder import ModelBuilderPage
from .model_compare import ModelCompareDialog
from .model_copy_wizard import ModelCopyWizard
from .model_windows import ModelWindowManager, OpenModelDialog
from .properties import PropertiesPanel
from .project_explorer import ProjectExplorer
from .results_explorer import ResultsExplorer, RunDetailPage
from .task_manager import TaskManager
from .template_manager import TemplateManagerPage
from .view3d import View3DPage
from .welcome import WelcomePage

TAB_TITLES = {
    "welcome": "欢迎",
    "results": "结果浏览器",
    "run": "运行结果",
    "view3d": "三维工作区",
    "analysis": "Analysis Studio",
    "model": "模型编辑器",
    "databases": "数据库管理器",
    "experiments": "实验设计器",
    "compute": "计算管理器",
    "compare3d": "三维比较",
    "templates": "模板管理",
    "dispatch": "调度工单",
    "chemistry": "化学体系",
    "samples": "样品管理",
}


class MainWindow(QMainWindow):
    def __init__(self, context, *, auto_scan: bool = False, scan_external: bool = False):
        super().__init__()
        self.context = context
        self.model_windows = ModelWindowManager(context, self)
        context.model_windows = self.model_windows
        # Per-install preferences keep portable Windows runs out of the registry.
        self.settings = (QSettings(str(paths.VAR_DIR / "desktop.ini"), QSettings.IniFormat)
                         if sys.platform == "win32" else QSettings("FRReact", "Desktop"))
        from .language import install
        self.language = install(QApplication.instance(), self.settings)
        self._pages: dict[str, QWidget] = {}
        self._refreshing_results = False
        self._closing = False
        from ..core.version import APP_VERSION
        self.setWindowTitle(f"FRReact Desktop {APP_VERSION} · 科研工作台")
        available=self.screen().availableGeometry()
        self.resize(min(1560,int(available.width()*.95)),min(960,int(available.height()*.93)))
        self._build_docks()
        self._build_workspace()
        self._build_menus()
        self._build_statusbar()
        self._wire()
        self.restoreGeometry(self.settings.value("geometry", b""))
        self.restoreState(self.settings.value("windowState", b""))
        self._restore_dock_layout()
        if not self.settings.value("windowState"):
            if available.width()<1360:
                self.properties_dock.hide()
            if available.height()<820:
                self.tasks_dock.hide()
            if available.width()<960:
                self.explorer_dock.hide()
        self._fit_screen()
        self.context.open_tab("welcome", {})
        if auto_scan:
            self.scan_stores(include_external=scan_external)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh_status)
        self._timer.start(3000)
        self._retry_close = QTimer(self, interval=100, singleShot=True)
        self._retry_close.timeout.connect(self.close)
        self._refresh_status()
        if self.language.code == "en":
            self.language.refresh(self)

    def _fit_screen(self,*args):
        if self.isMaximized() or self.isFullScreen():
            return
        bounds=self.screen().availableGeometry().adjusted(6,6,-6,-32)
        self.resize(self.size().boundedTo(bounds.size()))
        self.move(max(bounds.left(),min(self.x(),bounds.right()-self.width()+1)),
                  max(bounds.top(),min(self.y(),bounds.bottom()-self.height()+1)))

    def showEvent(self,event):
        super().showEvent(event)
        # Windows may still be creating the native surface during showEvent.
        # Keep the wrapper alive between the type check and signal connection.
        handle = self.windowHandle()
        if isinstance(handle, QWindow) and handle is not getattr(self, "_screen_hook", None):
            handle.screenChanged.connect(self._fit_screen)
            self._screen_hook = handle
        QTimer.singleShot(0, self, self._fit_screen)

    # ------------------------------------------------------------------ docks
    def _build_docks(self) -> None:
        self.explorer = ProjectExplorer(self.context, self)
        self.properties = PropertiesPanel(self.context, self)
        self.tasks = TaskManager(self.context, self)
        self.context.tasks = self.tasks

        self.explorer_dock = QDockWidget("项目浏览器", self)
        self.explorer_dock.setObjectName("dock_explorer")
        self.explorer_dock.setWidget(self.explorer)
        self.explorer_dock.setMinimumWidth(216)
        self.explorer_dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        self.addDockWidget(Qt.LeftDockWidgetArea, self.explorer_dock)

        self.properties_dock = QDockWidget("属性", self)
        self.properties_dock.setObjectName("dock_properties")
        self.properties_dock.setWidget(self.properties)
        self.properties_dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        self.addDockWidget(Qt.RightDockWidgetArea, self.properties_dock)

        self.tasks_dock = QDockWidget("任务管理器", self)
        self.tasks_dock.setObjectName("dock_tasks")
        self.tasks_dock.setWidget(self.tasks)
        self.tasks_dock.setAllowedAreas(Qt.BottomDockWidgetArea | Qt.TopDockWidgetArea)
        self.addDockWidget(Qt.BottomDockWidgetArea, self.tasks_dock)
        self.resizeDocks([self.explorer_dock, self.properties_dock], [300, 360], Qt.Horizontal)
        self.resizeDocks([self.tasks_dock], [220], Qt.Vertical)
        for dock in (self.explorer_dock, self.properties_dock, self.tasks_dock):
            dock.installEventFilter(self)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        # Floating dock: pressing the window "minimize" button returns it to the
        # main window instead of leaving it in the task bar.  Dragging the title
        # bar keeps working normally (native floating-window behaviour).
        from PySide6.QtCore import QEvent

        if (isinstance(obj, QDockWidget)
                and event.type() == QEvent.WindowStateChange
                and bool(obj.windowState() & Qt.WindowMinimized)):
            obj.setWindowState(obj.windowState() & ~Qt.WindowMinimized)
            area = self._dock_area(obj)
            self.addDockWidget(area, obj)
            obj.setFloating(False)
            obj.show()
            self._save_dock_state()
            self.context.notify(f"{obj.windowTitle()}已停靠回主窗口")
            return True
        return super().eventFilter(obj, event)

    def _dock_area(self, dock: "QDockWidget"):
        if dock is self.properties_dock:
            return Qt.RightDockWidgetArea
        if dock is self.tasks_dock:
            return Qt.BottomDockWidgetArea
        return Qt.LeftDockWidgetArea

    # --------------------------------------------------------------- dock layout
    def _restore_dock_layout(self) -> None:
        """Fix layouts restored as floating/off-screen windows (WSLg/small screens)."""
        force = str(self.settings.value("forceDocked", "") or "") == "1"
        changed = []
        for dock, area in ((self.explorer_dock, Qt.LeftDockWidgetArea),
                           (self.properties_dock, Qt.RightDockWidgetArea),
                           (self.tasks_dock, Qt.BottomDockWidgetArea)):
            floating = dock.isFloating()
            off_screen = False
            if floating:
                screen = self.screen().availableGeometry() if self.screen() else None
                if screen is not None:
                    rect = dock.frameGeometry()
                    off_screen = not screen.intersects(rect)
            if floating and (force or dock is self.explorer_dock or off_screen):
                self.addDockWidget(area, dock)
                dock.setFloating(False)
                dock.show()
                changed.append(dock.windowTitle())
        if changed:
            self.resizeDocks([self.explorer_dock, self.properties_dock], [300, 360],
                             Qt.Horizontal)
            self.resizeDocks([self.tasks_dock], [220], Qt.Vertical)
            self.context.notify("已把悬浮的窗口面板停靠回主窗口：" + "、".join(changed))
        if force:
            self.settings.setValue("forceDocked", "")

    def _expand_workspace(self) -> None:
        if self.expand_workspace.isChecked():
            self._collapsed = [d for d in (self.properties_dock,self.tasks_dock) if not d.isHidden()]
            for dock in self._collapsed:
                dock.hide()
            self.expand_workspace.setText("恢复面板")
        else:
            for dock in self._collapsed:
                dock.show()
            self._collapsed = []
            self.expand_workspace.setText("展开工作区")

    def reset_dock_layout(self) -> None:
        if self.expand_workspace.isChecked():
            self.expand_workspace.trigger()
        self.addDockWidget(Qt.LeftDockWidgetArea, self.explorer_dock)
        self.addDockWidget(Qt.RightDockWidgetArea, self.properties_dock)
        self.addDockWidget(Qt.BottomDockWidgetArea, self.tasks_dock)
        for dock in (self.explorer_dock, self.properties_dock, self.tasks_dock):
            dock.setFloating(False)
            dock.show()
        self.resizeDocks([self.explorer_dock, self.properties_dock], [300, 360],
                         Qt.Horizontal)
        self.resizeDocks([self.tasks_dock], [220], Qt.Vertical)
        self._save_dock_state()
        self.context.notify("窗口布局已重置：项目浏览器在左侧、属性在右侧、任务管理器在底部")

    def _save_dock_state(self) -> None:
        self.settings.setValue("windowState", self.saveState())
        self.settings.setValue("forceDocked", "1")

    def _build_workspace(self) -> None:
        self.tabs = QTabWidget()
        self.tabs.setTabsClosable(True)
        self.tabs.setMovable(True)
        self.tabs.setDocumentMode(True)
        self.tabs.tabCloseRequested.connect(self._close_tab)
        self.tabs.currentChanged.connect(self._sync_result_sidebar)
        self.setCentralWidget(self.tabs)

    def _sync_result_sidebar(self) -> None:
        current = self.tabs.currentWidget()
        if isinstance(current, ResultsExplorer):
            current.publish_visible_rows()
        else:
            self.explorer.set_result_rows()

    def _show_result_rows(self, rows, include_archive: bool) -> None:
        if isinstance(self.tabs.currentWidget(), ResultsExplorer):
            self.explorer.set_result_rows(rows, include_archive)

    # ------------------------------------------------------------------ menus
    def _build_menus(self) -> None:
        bar = self.menuBar()
        self._toolbar = self.addToolBar("主工具栏")
        self._toolbar.setObjectName("main_toolbar")
        self._toolbar.setMovable(False)

        file_menu = bar.addMenu("文件(&F)")
        self._action(file_menu, "扫描本地科研存储…", self.scan_stores,
                     shortcut="Ctrl+R", toolbar=True)
        self._action(file_menu, "扫描外部科研存储 (/mnt/e)…",
                     lambda: self.scan_stores(include_external=True))
        file_menu.addSeparator()
        self._action(file_menu, "新建项目…", self.new_project)
        self._action(file_menu, "新建合成演示项目", self.new_synthetic_project,
                     toolbar=True)
        self._action(file_menu, "导入数据库文件…", self.import_database)
        file_menu.addSeparator()
        self._action(file_menu, "导入项目包…", self.import_project_bundle)
        self._action(file_menu, "导出当前项目…", self.export_project)
        file_menu.addSeparator()
        self._action(file_menu, "关闭当前标签页", self._close_current, shortcut="Ctrl+W")
        self._action(file_menu, "退出", self.close, shortcut="Ctrl+Q")

        project_menu = bar.addMenu("项目(&P)")
        self._action(project_menu, "导入 A 端 CT 结构包…", self.import_ct_package)
        self._action(project_menu, "导入 CT/空间数据文件…", self.import_spatial_data)
        self._action(project_menu, "项目浏览器", lambda: self.open_tab("welcome", {}))
        self._action(project_menu, "样品管理…", lambda: self.open_tab("samples", {}))
        self._action(project_menu, "结果浏览器", lambda: self.open_tab("results", {}))
        project_menu.addSeparator()
        self._action(project_menu, "导出项目…", self.export_project)
        from .remove_dialog import restore_entry
        self._action(project_menu, "恢复已移除的项目、实验或计算…", lambda: restore_entry(self,self.context))

        model_menu = bar.addMenu("模型(&M)")
        self._action(model_menu, "打开模型编辑器", lambda: self.open_tab("model", {}),
                     toolbar=True)
        self._action(model_menu, "校验模型", self._model_validate)
        self._action(model_menu, "保存模型…", self._model_save)
        self._action(model_menu, "保存模型模板…", self._model_template)
        self._action(model_menu, "载入模型模板…", self._model_load_template)
        self._action(model_menu, "模板管理…", lambda: self.open_tab("templates", {}))
        self._action(model_menu, "在新窗口打开当前模型", self.open_model_window)
        self._action(model_menu, "打开模型窗口…", self.open_model_window_dialog)
        self._action(model_menu, "跨项目复制模型参数…", self.open_model_copy)
        self._action(model_menu, "与其他模型比较…", self.open_model_compare)
        model_menu.addSeparator()
        self._action(model_menu, "并排排列（网格）", self.model_windows.tile)
        self._action(model_menu, "左右并排", self.model_windows.tile_vertical)
        self._action(model_menu, "上下排列", self.model_windows.tile_horizontal)
        self._action(model_menu, "关闭全部模型窗口", self.model_windows.close_all)
        self._action(model_menu, "恢复上次模型窗口", self.model_windows.restore)
        self._action(model_menu, "最大化当前模型窗口", self.model_windows.maximize_current)
        self._action(model_menu, "切换到模型窗口…", self.model_windows.switch_dialog)
        model_menu.addSeparator()
        self._action(model_menu, "撤销", self._undo, shortcut=QKeySequence.Undo)
        self._action(model_menu, "重做", self._redo, shortcut=QKeySequence.Redo)

        database_menu = bar.addMenu("数据库(&D)")
        self._action(database_menu, "数据库管理器", lambda: self.open_tab("databases", {}),
                     toolbar=True)
        self._action(database_menu, "登记数据库文件…", self.import_database)

        experiment_menu = bar.addMenu("实验(&E)")
        self._action(experiment_menu, "实验设计器", lambda: self.open_tab("experiments", {}),
                     toolbar=True)

        compute_menu = bar.addMenu("计算(&C)")
        self._action(compute_menu, "计算管理器", lambda: self.open_tab("compute", {}), toolbar=True)
        self._action(compute_menu, "新建计算请求…", self.new_run)
        self._action(compute_menu, "调度器状态…", self.show_scheduler_status)
        self._action(compute_menu, "原生窗口（真实计算）…", self.open_native_window)
        self._action(compute_menu, "原生计算队列…", self.open_native_queue)
        self._action(compute_menu, "构建 A0 原生包（实验性）…", self.open_a0_build)
        self._action(compute_menu, "调度工单队列…", lambda: self.open_tab("dispatch", {}))

        results_menu = bar.addMenu("结果(&R)")
        self._action(results_menu, "结果浏览器", lambda: self.open_tab("results", {}), toolbar=True)
        self._action(results_menu, "三维工作区", lambda: self.open_tab("view3d", {}),
                     toolbar=True)
        self._action(results_menu, "三维并排比较…", self.compare_3d_default)
        self._action(results_menu, "最近一次运行", self._open_latest_run)

        analysis_menu = bar.addMenu("分析(&A)")
        self._action(analysis_menu, "Analysis Studio", lambda: self.open_tab("analysis", {}),
                     toolbar=True)
        self._action(analysis_menu, "保存分析模板…", self._analysis_template)

        view_menu = bar.addMenu("视图(&V)")
        explorer_action = self.explorer_dock.toggleViewAction()
        explorer_action.setText("项目浏览器")
        explorer_action.setShortcut("Ctrl+B")
        view_menu.addAction(explorer_action)
        properties_action = self.properties_dock.toggleViewAction()
        properties_action.setText("属性面板")
        view_menu.addAction(properties_action)
        tasks_action = self.tasks_dock.toggleViewAction()
        tasks_action.setText("任务管理器")
        view_menu.addAction(tasks_action)
        view_menu.addSeparator()
        self.expand_workspace = self._action(view_menu, "展开工作区", self._expand_workspace,
                                              shortcut="F11", toolbar=True)
        self.expand_workspace.setCheckable(True)
        self.expand_workspace.setToolTip("临时收起属性和任务面板，再次点击恢复 (F11)")
        self._action(view_menu, "保存窗口布局", self.save_layout)
        self._action(view_menu, "重置窗口布局（全部停靠）", self.reset_dock_layout)

        help_menu = bar.addMenu("帮助(&H)")
        self.language_menu = self.language.add_menu(help_menu)
        help_menu.addSeparator()
        from .pinyin import install
        ime = install(QApplication.instance())
        self.pinyin_action = help_menu.addAction("内置中文拼音输入  Ctrl+Shift+P")
        self.pinyin_action.setCheckable(True)
        self.pinyin_action.setChecked(ime.enabled)
        self.pinyin_action.triggered.connect(ime.enable)
        ime.toggled.connect(self.pinyin_action.setChecked)
        ime.toggled.connect(self._pinyin_status)
        help_menu.addSeparator()
        self._action(help_menu, "FRReact 科研操作手册", self.open_manual, shortcut="F1")
        self._action(help_menu, "本页帮助", self.open_context_help, shortcut="Shift+F1")
        self._action(help_menu, "环境与版本检查…", self.show_environment)
        self._action(help_menu, "科研索引健康检查…", self.show_index_health)
        self._action(help_menu, "数据布局", self.show_layout)
        self._action(help_menu, "关于 FRReact Desktop", self.show_about)

    def _pinyin_status(self, enabled):
        self.context.notify("中文拼音已开启。空格或数字选字，方括号翻页，回车输入原文。Ctrl+Shift+P 切换。"
                            if enabled else "已切回系统输入法")

    def _action(self, menu, text: str, callback, *, shortcut: str | None = None,
                toolbar: bool = False) -> QAction:
        action = QAction(text, self)
        action.triggered.connect(lambda _=False: callback())
        if shortcut:
            action.setShortcut(shortcut)
        menu.addAction(action)
        if toolbar:
            self.addAction(action)
            self._toolbar.addAction(action)
        return action

    def _build_statusbar(self) -> None:
        bar = self.statusBar()
        self.safety_label = QLabel("")
        self.counts_label = QLabel("")
        from PySide6.QtWidgets import QSizePolicy
        for label in (self.safety_label,self.counts_label):
            label.setMinimumWidth(0)
            label.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
        bar.addWidget(self.safety_label, 1)
        bar.addPermanentWidget(self.counts_label,1)

    def _wire(self) -> None:
        self.explorer.selectionChanged.connect(self._on_explorer_selection)
        self.context.openWorkspace.connect(self.open_tab)
        self.context.statusMessage.connect(self._status)
        self.context.catalogChanged.connect(self._refresh_counts)
        self.context.catalogChanged.connect(self._close_deleted_results)
        self.context.runActivated.connect(lambda run_id: self.properties.show_run(run_id))

    # ---------------------------------------------------------------- actions
    def _status(self, message: str) -> None:
        from .language import tr
        self.statusBar().showMessage(tr(message), 8000)
        if message:
            self.tasks.append_log(message)

    def _refresh_status(self) -> None:
        try:
            budget = self.context.probe.budget()
        except Exception:  # noqa: BLE001
            return
        from ..core.gem_progress import current_label
        current = current_label(self.context.catalog)
        self.safety_label.setText(current or (
            f"运行中 · {budget.campaign_note}" if budget.campaign_active else ""))
        self.safety_label.setToolTip(self.safety_label.text())
        self._refresh_counts()
        self.tasks.update_resources()

    def _refresh_counts(self) -> None:
        summary = self.context.catalog.summaries()
        self.counts_label.setText(
            f"当前项目 {len(self.context.catalog.list_projects())} · 总运行 {summary['runs']} · "
            f"已完成 {summary['completed']} · 变量 {summary['variables']}")

    def _on_explorer_selection(self, kind: str, object_id: str) -> None:
        if kind!="gem_systems":
            self.properties.show(kind, object_id)
        if kind in ("database","gem_systems"):
            self.open_tab("databases", {"database_id": object_id})
        elif kind == "revision":
            self.open_tab("model", {"revision_id": object_id})
        elif kind == "prepared_design":
            self.open_tab("experiments", {"revision_id":object_id})
        elif kind in ("experiment","scenario"):
            sql = ("SELECT project_id FROM experiments WHERE id=?" if kind == "experiment" else
                   "SELECT e.project_id FROM experiments e JOIN scenarios s ON s.experiment_id=e.id WHERE s.id=?")
            project = self.context.catalog.scalar(sql, (object_id,))
            if project:
                self.context.set_project(project)
                experiment = object_id if kind == "experiment" else self.context.catalog.scalar(
                    "SELECT experiment_id FROM scenarios WHERE id=?", (object_id,))
                self.open_tab("experiments", {"project_id": project, "experiment_id": experiment,
                                              "scenario_id": object_id if kind == "scenario" else ""})

    # -------------------------------------------------------------- workspace
    def open_tab(self, key: str, payload: dict | None = None) -> None:
        payload = payload or {}
        if key=="results" and payload.get("archive_id")=="*":
            self.explorer_dock.show()
            self.explorer.filter.clear()
            tree = self.explorer.tree
            for i in range(tree.topLevelItemCount()):
                root = tree.topLevelItem(i)
                if root.data(0, Qt.UserRole)==("group","archives"):
                    root.setExpanded(True)
                    tree.scrollToItem(root)
                    tree.setCurrentItem(root)
            return
        if key in ("model","experiments") and payload.get("revision_id"):
            project = self.context.catalog.scalar(
                "SELECT m.project_id FROM model_revisions r JOIN models m ON r.model_id=m.id WHERE r.id=?",
                (payload["revision_id"],))
            if project:
                payload = dict(payload,project_id=project)
                self.context.set_project(project)
        try:
            if key == "run":
                run_id = str(payload.get("run_id") or self.context.current_run_id)
                if not run_id:
                    return
                page_key = f"run:{run_id}"
                widget = self._pages.get(page_key)
                if widget is None:
                    widget = RunDetailPage(self.context, run_id, self)
                    self._pages[page_key] = widget
                self._add_tab(page_key, widget, TAB_TITLES["run"])
            else:
                widget = self._pages.get(key)
                if widget is None:
                    widget = self._create_page(key)
                    if widget is None:
                        return
                    self._pages[key] = widget
                self._add_tab(key, widget, TAB_TITLES.get(key, key))
            self._apply_payload(key, widget, payload)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "打开工作区失败", f"{type(exc).__name__}: {exc}")
            self.tasks.append_log(f"打开工作区失败：{exc}")

    def _create_page(self, key: str) -> QWidget | None:
        pages = {
            "welcome": lambda: WelcomePage(self.context, self),
            "results": lambda: ResultsExplorer(self.context, self),
            "view3d": lambda: View3DPage(self.context, self),
            "analysis": lambda: AnalysisStudio(self.context, self),
            "model": lambda: ModelBuilderPage(self.context, self),
            "databases": lambda: DatabaseManagerPage(self.context, self),
            "experiments": lambda: ExperimentDesignerPage(self.context, self),
            "compute": lambda: ComputeManagerPage(self.context, self),
            "compare3d": lambda: Compare3DPage(self.context, self),
            "templates": lambda: TemplateManagerPage(self.context, self),
            "dispatch": lambda: DispatchCenterPage(self.context, self),
            "chemistry": lambda: ChemistrySystemPage(self.context, self),
            "samples": lambda: SampleManagerPage(self.context, self),
        }
        factory = pages.get(key)
        page = factory() if factory else None
        if isinstance(page, ResultsExplorer):
            page.refresh_requested.connect(self.refresh_registered_results)
            page.results_changed.connect(self._show_result_rows)
        return page

    def _add_tab(self, key: str, widget: QWidget, title: str) -> None:
        widget.setProperty("page_key", key.split(":", 1)[0])
        for index in range(self.tabs.count()):
            if self.tabs.widget(index) is widget:
                self.tabs.setCurrentIndex(index)
                return
        if (widget.layout() is not None and not isinstance(widget,View3DPage)
                and not widget.property("adaptivePage")
                and not isinstance(widget,QMainWindow)):
            from .responsive import scroll_content
            scroll_content(widget)
            widget.setProperty("adaptivePage",True)
        self.tabs.addTab(widget, title)
        self.tabs.setCurrentWidget(widget)

    def _apply_payload(self, key: str, widget: QWidget, payload: dict) -> None:
        if key == "compute" and payload.get("run_id"):
            widget.select_runs([payload["run_id"]])
        if key == "experiments":
            widget.select_project(payload.get("project_id") or self.context.current_project_id)
            if payload.get("revision_id"):
                widget.select_revision(payload["revision_id"])
            if payload.get("gem_run_id"):
                widget.restore_gem(payload["gem_run_id"])
            if payload.get("experiment_id"):
                widget.restore_experiment(payload["experiment_id"], payload.get("scenario_id", ""))
        elif key=="results" and payload.get("archive_id"):
            widget.scope.setCurrentIndex(widget.scope.findData("archive"))
            widget.project_combo.setCurrentIndex(widget.project_combo.findData(payload["archive_id"]))
        elif key == "analysis":
            if payload.get("compare"):
                widget.set_compare(list(payload["compare"]))
            elif payload.get("run_id"):
                widget.open_source(payload["run_id"], payload.get("field_set_id"), payload.get("variable"))
        elif key == "view3d":
            if payload.get("field_set_id"):
                widget.load_field_set(str(payload["field_set_id"]), str(payload.get("variable", "")))
            elif payload.get("run_id"):
                widget.set_run(str(payload["run_id"]))
            elif payload.get("sample_id"):
                sample_id = str(payload["sample_id"])
                rows = self.context.catalog.query(
                    "SELECT f.id FROM field_sets f JOIN runs r ON r.id=f.run_id"
                    " WHERE r.sample_id=? AND f.format='raw'"
                    " ORDER BY CASE WHEN f.stage='CT' THEN 0 ELSE 1 END, f.created"
                    " LIMIT 1", (sample_id,))
                if rows:
                    widget.load_field_set(str(rows[0]["id"]))
                else:
                    rows = self.context.catalog.query(
                        "SELECT f.id FROM field_sets f JOIN runs r ON r.id=f.run_id"
                        " WHERE r.sample_id=? ORDER BY f.created LIMIT 1", (sample_id,))
                    if rows:
                        widget.load_field_set(str(rows[0]["id"]))
        elif key == "databases" and payload.get("database_id"):
            widget.select_database(str(payload["database_id"]))
        elif key == "compare3d":
            widget.set_pair(payload.get("field_a", ""), payload.get("field_b", ""),
                            variable=payload.get("variable", "pH"), runs=payload.get("runs") or [])
        elif key == "model" and payload.get("revision_id"):
            widget._reload_projects()
            index = widget.revision_combo.findData(payload["revision_id"])
            if index >= 0:
                widget.revision_combo.setCurrentIndex(index)

    def _close_deleted_results(self) -> None:
        # A fresh calculation can reuse the same request ID. Discard stale pages
        # even when the 3D page was previously detached from the visible tabs.
        for key, page in list(self._pages.items()):
            run_id = (key[4:] if key.startswith("run:") else
                      getattr(page, "_run_id", "") if key == "view3d" else "")
            if not run_id or self.context.catalog.get_run(run_id):
                continue
            index = self.tabs.indexOf(page)
            if index >= 0:
                self.tabs.removeTab(index)
            self._pages.pop(key, None)
            page.deleteLater()

    def _close_tab(self, index: int) -> None:
        widget = self.tabs.widget(index)
        if widget is None:
            return
        self.tabs.removeTab(index)
        for key, page in list(self._pages.items()):
            if page is widget and key.startswith("run:"):
                self._pages.pop(key, None)
                widget.deleteLater()

    def _close_current(self) -> None:
        index = self.tabs.currentIndex()
        if index >= 0:
            self._close_tab(index)

    # ---------------------------------------------------------------- scans
    def refresh_registered_results(self, project_id: str = "") -> None:
        from ..core.discovery import DiscoveryService

        if self._closing or self._refreshing_results:
            return
        self._refreshing_results = True

        def work(progress, cancelled):
            service = DiscoveryService(
                self.context.catalog,
                progress=lambda message, fraction: progress(int(fraction * 100), message),
                cancelled=cancelled,
            )
            return service.refresh_registered_projects(project_id)

        def done(report):
            self._refreshing_results = False
            self.context.notify("；".join(report.errors) if report.errors else "已读回最新完成发布的结果")

        def failed(message):
            self._refreshing_results = False
            self.context.notify(message.splitlines()[0])

        self.tasks.run("刷新已发布结果", work, on_result=done, on_error=failed)

    def scan_stores(self, include_external: bool = False) -> None:
        from ..core.discovery import DiscoveryService

        if self._closing:
            return
        if include_external:
            answer = QMessageBox.question(
                self, "扫描外部科研存储",
                "将只读遍历 /mnt/e 上的科研存储（9p 挂载，可能较慢）。\n"
                "不会修改任何文件。是否继续？")
            if answer != QMessageBox.Yes:
                return

        def work(progress, cancelled):
            import os

            budget = int(os.environ.get(
                "FRREACT_SCAN_BUDGET_S", 420 if include_external else 120))
            service = DiscoveryService(
                self.context.catalog,
                progress=lambda message, fraction: progress(int(fraction * 100), message),
                cancelled=cancelled,
                with_fields=True,
                budget_s=budget,
            )
            if not include_external:
                import os

                original = os.environ.get("FRREACT_EXTERNAL_STORES")
                os.environ["FRREACT_EXTERNAL_STORES"] = ""
                try:
                    return service.scan()
                finally:
                    if original is None:
                        os.environ.pop("FRREACT_EXTERNAL_STORES", None)
                    else:
                        os.environ["FRREACT_EXTERNAL_STORES"] = original
            return service.scan()

        def done(report):
            self.context.last_scan_summary = report.as_text()
            self.context.notify(report.as_text())

        self.tasks.run("扫描科研存储" + ("（含外部）" if include_external else ""),
                       work, on_result=done,
                       detail="只读索引既有项目、运行、里程碑快照与变量")

    def new_project(self) -> None:
        name, ok = QInputDialog.getText(self, "新建项目", "项目名称：")
        if not ok or not name.strip():
            return
        description, _ = QInputDialog.getText(self, "项目说明", "描述（可空）：")
        try:
            project = self.context.project_service.create_project(
                name.strip(), title=name.strip(), description=description or "")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "无法创建项目", str(exc))
            return
        self.context.set_project(project.id)
        self.context.changed()
        self.context.notify(f"已创建项目：{project.title}")
        self.open_tab("model", {})

    def new_synthetic_project(self) -> None:
        # Idempotent: repeated clicks should reopen the existing demo instead of
        # creating a hidden blocking modal on FileExistsError.
        existing = [row for row in self.context.catalog.list_projects()
                    if row["kind"] == "synthetic" or row["name"] == "合成演示项目"]
        if existing:
            project_id = existing[0]["id"]
            self.context.set_project(project_id)
            self.context.changed()
            self.context.notify("已打开合成演示项目")
            self.open_tab("model", {})
            return
        try:
            project, _sample = self.context.project_service.create_synthetic_project()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "无法创建演示项目", str(exc))
            return
        self.context.set_project(project.id)
        self.context.changed()
        self.context.notify("已创建合成演示项目")
        self.open_tab("model", {})

    def import_spatial_data(self) -> None:
        projects = self.context.catalog.list_projects()
        if not projects:
            QMessageBox.information(self, "缺少项目", "请先新建或导入一个项目。")
            return
        if self.context.current_project_id:
            project_id = self.context.current_project_id
        elif len(projects) == 1:
            project_id = projects[0]["id"]
        else:
            names = [row["title"] or row["name"] for row in projects]
            choice, ok = QInputDialog.getItem(self, "选择项目", "导入到项目：", names, 0, False)
            if not ok:
                return
            project_id = projects[names.index(choice)]["id"]
        path, _ = QFileDialog.getOpenFileName(
            self, "选择 CT/空间数据文件", "",
            "空间数据 (*.npz *.vti *.vtk);;所有文件 (*)")
        if not path:
            return
        spacing_um, ok = QInputDialog.getDouble(
            self, "体元尺寸", "体元尺寸（µm，三轴相同）：", 100.0, 0.001, 1_000_000.0, 4)
        if not ok:
            return
        try:
            run_id, field_set_id = self.context.project_service.import_spatial_data(
                project_id, path,
                spacing_m=(spacing_um * 1e-6,) * 3, origin_m=(0.0, 0.0, 0.0),
                title=f"导入空间数据 · {Path(path).name}")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "导入失败", str(exc))
            return
        self.context.set_project(project_id)
        self.context.changed()
        self.context.notify(f"已导入空间数据：{Path(path).name}")
        self.context.set_field_set(field_set_id)
        self.open_tab("view3d", {"field_set_id": field_set_id})
        self.tasks.append_log(f"空间数据导入：run={run_id} field_set={field_set_id}")

    def import_ct_package(self) -> None:
        projects = [row for row in self.context.catalog.list_projects()
                    if row["kind"] == "research" and Path(row["store_path"]).resolve().is_relative_to(
                        self.context.project_service.projects_dir.resolve())]
        if not projects:
            QMessageBox.information(self, "缺少桌面科研项目", "请使用「文件 → 新建项目」。")
            return
        if self.context.current_project_id in {row["id"] for row in projects}:
            project_id = self.context.current_project_id
        elif len(projects) == 1:
            project_id = projects[0]["id"]
        else:
            names = [f"{row['title'] or row['name']} · {row['name']}" for row in projects]
            choice, ok = QInputDialog.getItem(self, "选择项目", "导入到项目：", names, 0, False)
            if not ok:
                return
            project_id = projects[names.index(choice)]["id"]
        path, _ = QFileDialog.getOpenFileName(
            self, "选择 A 端 CT 结构包", "", "结构数据包 (*.zip)")
        if not path:
            return
        from ..core.ct_archive import InvalidStructurePackage, IncompatibleStructurePackage
        from ..core.ct_package import import_ct_package

        def work(progress, cancelled):
            progress(1, "读取 ZIP 与外部校验文件…")
            try:
                return import_ct_package(self.context.catalog, project_id, path,
                                         progress=progress, cancelled=cancelled)
            except IncompatibleStructurePackage as exc:
                raise ValueError(f"格式不兼容：{exc}") from exc
            except InvalidStructurePackage as exc:
                raise ValueError(f"完整性校验失败：{exc}") from exc

        def done(result):
            run_id, field_set_id = result
            field = self.context.catalog.get_field_set(field_set_id)
            meta = json.loads(field["meta_json"])
            from ..core.ct_archive import current_receipt
            receipt = current_receipt(meta["structure_import"])
            self.context.set_project(project_id)
            self.context.changed()
            self.context.set_run(run_id)
            self.context.set_field_set(field_set_id)
            run = self.context.catalog.get_run(run_id)
            revisions = self.context.project_service.list_revisions(project_id)
            baseline = next((item for item in revisions if item["id"] == run["model_revision_id"]), None)
            if baseline:
                current = max((item for item in revisions if item["model_id"] == baseline["model_id"]),
                              key=lambda item: item["revision"])
                self.open_tab("model", {"revision_id": current["id"]})
            counts = meta["arrays"].get("rock_phase_labels", {}).get("counts", {})
            checked = receipt["checks"]
            label_counts = "、".join(f"{label}：{value:,}" for label, value in list(counts.items())[:12])
            detail = [
                f"已核对 {checked['verified_members']} 个文件和 {checked['raw_arrays']} 个原生数组。",
                f"已登记观测：{field['title']}、CT 几何与 ROI。",
                "候选层：" + "、".join(receipt["candidate_layers"]),
                "待赋值：" + "、".join(receipt["model_assignments_required"]),
            ]
            if label_counts:
                detail.append("ROI 内候选标签体素数：" + label_counts)
            if receipt["missing_structure"]:
                detail.append("结构数据缺项：" + "、".join(receipt["missing_structure"]))
            detail.extend(receipt["warnings"])
            title = "部分导入 · 请核对缺项" if receipt["status"] == "partial" else "A 端结构包已登记"
            self.context.notify(title)
            QMessageBox.information(self, title, "\n\n".join(detail))

        self.tasks.run("导入 A 端 CT 结构包", work, on_result=done,
                       on_error=lambda message: QMessageBox.warning(self, "A 端包导入失败", message),
                       detail="从源 ZIP 核对文件、原生数组与 ROI 坐标")

    def import_database(self) -> None:
        self.open_tab("databases", {})
        page = self._pages.get("databases")
        if isinstance(page, DatabaseManagerPage):
            page._register()

    def import_project_bundle(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "导入项目包", str(self.context.project_service.projects_dir),
            "FRReact 项目包 (*.zip)")
        if not path:
            return
        try:
            project = self.context.project_service.import_project_bundle(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "导入失败", str(exc))
            return
        self.context.set_project(project.id)
        self.context.changed()
        runs = self.context.catalog.list_runs(project_id=project.id)
        fields = self.context.catalog.scalar(
            "SELECT COUNT(*) FROM field_sets f JOIN runs r ON r.id=f.run_id"
            " WHERE r.project_id=?", (project.id,))
        QMessageBox.information(
            self, "项目已导入",
            f"项目：{project.title}\n运行：{len(runs)} 次\n场数据集：{int(fields)} 个\n\n"
            f"目录：{project.store_path}")
        self.context.notify(f"项目包已导入：{project.title}")

    def export_project(self) -> None:
        project_id = self.context.current_project_id
        if not project_id:
            projects = self.context.catalog.list_projects()
            if not projects:
                return
            project_id = projects[0]["id"]
        try:
            path = self.context.project_service.export_project(project_id)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "导出失败", str(exc))
            return
        self.context.notify(f"项目已导出：{path}")

    def compare_3d_default(self) -> None:
        catalog = self.context.catalog
        active = self.context.current_run_id
        chosen = [active] if active and catalog.field_sets(active) else []
        if not chosen:
            chosen = [r["id"] for r in catalog.list_runs(has_fields=True, limit=2)]
        if not chosen:
            self.context.notify("没有可用的场数据")
            return
        self.open_tab("compare3d", {"runs": chosen})

    def new_run(self) -> None:
        self.open_tab("compute", {})
        dialog = NewRunDialog(self.context, self)
        if dialog.exec() == dialog.Accepted:
            self.context.changed()

    def open_model_window(self) -> None:
        project_id = self.context.current_project_id or ""
        if not project_id:
            self.context.notify("请先选择一个项目")
            return
        page = self._model_page()
        revision_id = str(page.revision_combo.currentData() or "") if page else ""
        self.model_windows.open(project_id, revision_id)

    def open_model_window_dialog(self) -> None:
        dialog = OpenModelDialog(self.context, self)
        if dialog.exec() == QDialog.Accepted:
            project_id, revision_id = dialog.selection()
            if project_id:
                self.model_windows.open(project_id, revision_id)

    def open_model_compare(self) -> None:
        page = self._model_page()
        revision_id = str(page.revision_combo.currentData() or "") if page else ""
        ModelCompareDialog(self.context, self, left_revision=revision_id).exec()

    def open_model_copy(self) -> None:
        wizard = ModelCopyWizard(
            self.context, self,
            default_target_project=self.context.current_project_id or "")
        if wizard.exec() and wizard.result:
            revision = wizard.result["revision"]
            self.context.notify(f"跨项目复制已生成目标版本 {revision.name}")
            if hasattr(self.context, "model_windows"):
                project_id = str(wizard.result["provenance"]["target_project"])
                page = self._model_page()
                if page is not None:
                    page._reload_projects()
                self.context.model_windows.open(project_id, revision.id)

    def open_a0_build(self) -> None:
        dialog = A0BuildDialog(self.context, self)
        dialog.exec()
        self.context.changed()

    def open_native_queue(self) -> None:
        dialog = NativeQueueDialog(self.context, self)
        dialog.exec()
        self.context.changed()

    def open_native_window(self) -> None:
        """Open the real native-window submission dialog (isolated acceptance window)."""
        dialog = NativeWindowDialog(self.context, self)
        dialog.exec()
        self.context.changed()

    def show_scheduler_status(self) -> None:
        text = self.context.production.campaign_summary_text()
        tickets = self.context.production.list_tickets()
        lines = [text, "", f"桌面调度工单：{len(tickets)} 个"]
        for ticket in tickets[:10]:
            lines.append(f"  · {ticket.get('run_id')} · {ticket.get('created')} · "
                         f"{ticket.get('ticket_id')}")
        lines.append("")
        lines.append("桌面端不执行生产计算；工单需由生产调度器/值班人员提交。")
        QMessageBox.information(self, "生产调度状态", "\n".join(lines))

    def _open_latest_run(self) -> None:
        runs = self.context.catalog.list_runs(limit=1)
        if runs:
            self.context.set_run(runs[0]["id"])
            self.open_tab("run", {"run_id": runs[0]["id"]})

    # ------------------------------------------------------------- model page
    def _model_page(self) -> ModelBuilderPage | None:
        self.open_tab("model", {})
        page = self._pages.get("model")
        return page if isinstance(page, ModelBuilderPage) else None

    def _model_validate(self) -> None:
        page = self._model_page()
        if page:
            page.validate()

    def _model_save(self) -> None:
        page = self._model_page()
        if page:
            page.save_revision()

    def _model_load_template(self) -> None:
        page = self._model_page()
        if page:
            page.load_template()

    def _model_template(self) -> None:
        page = self._model_page()
        if page:
            page.save_template()

    def _undo(self) -> None:
        page = self._pages.get("model")
        if isinstance(page, ModelBuilderPage):
            page.undo()

    def _redo(self) -> None:
        page = self._pages.get("model")
        if isinstance(page, ModelBuilderPage):
            page.redo()

    def _analysis_template(self) -> None:
        self.open_tab("analysis", {})
        page = self._pages.get("analysis")
        if isinstance(page, AnalysisStudio):
            page._save_template()

    # ---------------------------------------------------------------- layout
    def _toggle_explorer(self) -> None:
        self.explorer_dock.setVisible(not self.explorer_dock.isVisible())

    def _toggle_properties(self) -> None:
        self.properties_dock.setVisible(not self.properties_dock.isVisible())

    def _toggle_tasks(self) -> None:
        self.tasks_dock.setVisible(not self.tasks_dock.isVisible())

    def save_layout(self) -> None:
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue("windowState", self.saveState())
        self.context.notify("窗口布局已保存")

    def reset_layout(self) -> None:
        self.settings.remove("geometry")
        self.settings.remove("windowState")
        self.addDockWidget(Qt.LeftDockWidgetArea, self.explorer_dock)
        self.addDockWidget(Qt.RightDockWidgetArea, self.properties_dock)
        self.addDockWidget(Qt.BottomDockWidgetArea, self.tasks_dock)
        for dock in (self.explorer_dock, self.properties_dock, self.tasks_dock):
            dock.setFloating(False)
            dock.setVisible(True)
        self.context.notify("已恢复默认布局")

    # ------------------------------------------------------------------ help
    def show_index_health(self) -> None:
        from ..core.index_health import health_report, report_text
        try:
            report = health_report(self.context.catalog, deep_paths=False)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "检查失败", str(exc))
            return
        dialog = QMessageBox(self)
        dialog.setWindowTitle("科研索引健康检查（只读）")
        dialog.setText(report_text(report))
        dialog.exec()

    def open_manual(self) -> None:
        dialog = ManualDialog(self)
        dialog.exec()

    def open_context_help(self) -> None:
        key = ""
        widget = self.tabs.currentWidget()
        if widget is not None:
            key = str(widget.property("page_key") or "")
        dialog = ManualDialog(self, topic_id=PAGE_TOPICS.get(key, "start"))
        dialog.exec()

    def show_environment(self) -> None:
        import os
        import sys
        from pathlib import Path as _Path

        from PySide6.QtCore import qVersion

        from ..core.version import APP_VERSION, CATALOG_SCHEMA_VERSION
        lines = [f"FRReact Desktop {APP_VERSION}", ""]
        lines.append(f"Python：{sys.version.split()[0]}")
        lines.append(f"Qt / PySide6：{qVersion()} / {__import__('PySide6').__version__}")
        try:
            import vtk
            lines.append(f"VTK：{vtk.vtkVersion.GetVTKVersion()}")
        except Exception:  # noqa: BLE001
            lines.append("VTK：未安装")
        for module in ("numpy", "matplotlib", "sqlite3"):
            try:
                lines.append(f"{module}：{__import__(module).__version__}")
            except Exception:  # noqa: BLE001
                pass
        lines.append("")
        lines.append(f"WSLg：{'可用' if _Path('/mnt/wslg').exists() else '不可用（当前环境使用 X11/Xvfb 回退）'}")
        lines.append(f"DISPLAY：{os.environ.get('DISPLAY') or '未设置'}")
        lines.append(f"QT_QPA_PLATFORM：{os.environ.get('QT_QPA_PLATFORM') or '默认'}")
        lines.append(f"当前用户：{os.environ.get('USER') or '—'}")
        lines.append("")
        paths = self.context.project_service
        lines.append(f"桌面目录：{self.context.catalog.path.parent}")
        lines.append(f"项目目录：{paths.projects_dir}")
        try:
            user_version = self.context.catalog.scalar("PRAGMA user_version", (), 0)
        except Exception:  # noqa: BLE001
            user_version = "?"
        lines.append(f"目录 schema：{user_version}（程序期望 {CATALOG_SCHEMA_VERSION}）")
        lines.append(f"项目/运行/场数据集："
                     f"{len(self.context.catalog.list_projects())} / "
                     f"{self.context.catalog.scalar('SELECT COUNT(*) FROM runs')} / "
                     f"{self.context.catalog.scalar('SELECT COUNT(*) FROM field_sets')}")
        lines.append(f"数据库：{len(self.context.catalog.list_databases())}")
        lines.append("")
        lines.append("生产调度状态：")
        lines.append(self.context.production.campaign_summary_text())
        dialog = QMessageBox(self)
        dialog.setWindowTitle("环境与版本检查")
        dialog.setText("\n".join(lines))
        dialog.setDetailedText("如 WSLg 不可用，请先在 Windows 侧启用 WSLg 并重启 WSL；"
                               "启用前可使用 scripts/start_local_display.sh 的 X11 回退。")
        dialog.exec()

    def show_layout(self) -> None:
        layout = paths.describe_layout()
        text = "\n".join(f"{key}: {value}" for key, value in layout.items())
        QMessageBox.information(self, "数据布局", text)

    def show_about(self) -> None:
        from ..core.version import APP_VERSION, CATALOG_SCHEMA_VERSION, PROJECT_FORMAT_VERSION

        QMessageBox.about(
            self, "关于 FRReact Desktop",
            f"FRReact Desktop {APP_VERSION}\n"
            f"目录 schema {CATALOG_SCHEMA_VERSION} · 项目格式 {PROJECT_FORMAT_VERSION}")

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        if not self._closing:
            if not self.model_windows.close_session():
                event.ignore()
                return
            self._closing = True
            self._timer.stop()
            self.tasks.request_shutdown()
        # A slow CT import or native call can outlive a cancellation request.
        # Keep dispatching events until all local workers can be destroyed.
        if any(t.isRunning() for t in self.findChildren(QThread)) or QThreadPool.globalInstance().activeThreadCount():
            event.ignore()
            self.setEnabled(False)
            from .language import tr
            self.statusBar().showMessage(tr("正在等待后台任务结束，随后将自动关闭。"))
            self._retry_close.start()
            return
        self._retry_close.stop()
        if self.expand_workspace.isChecked():
            self.expand_workspace.trigger()
        self.save_layout()
        super().closeEvent(event)

    def finish_workers(self) -> None:
        """Qt can leave the event loop without calling closeEvent."""
        self.tasks.request_shutdown()
        for thread in self.findChildren(QThread):
            thread.wait()
        QThreadPool.globalInstance().waitForDone()
