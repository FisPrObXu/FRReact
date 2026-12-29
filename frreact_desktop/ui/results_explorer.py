"""Results Explorer and per-run result entry point.

Researchers never need to know an ``analysis_2026...`` directory name: runs are
filtered by scientific facets, every run opens a result page with stages,
field data and the full dynamic variable list, and analysis/3D/comparison are one
click away.
"""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import QItemSelectionModel, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout,
    QHeaderView, QLabel, QLineEdit, QPlainTextEdit, QPushButton, QSplitter,
    QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from ..core.object_model import COMPARISON_PROJECT, TEMPORARY_PROJECT
from ..core.object_model import RunStatus
from ..core.result_labels import missing_database as _missing_database, field_note as _field_note
from .properties import STATUS_STYLE
from .run_time import CreatedItem, add_created_column

STATUS_ORDER = ["COMPLETED", "RUNNING", "PAUSED", "CANCELLED", "QUEUED", "DRAFT",
                "FAILED", "REJECTED", "ARCHIVED", "SUPERSEDED"]


class _StudyTimeItem(QTableWidgetItem):
    def __init__(self, seconds):
        super().__init__()
        self.set_seconds(seconds)

    def set_seconds(self, seconds):
        if seconds is None:
            text = "—"
        elif 0 < seconds < 31557600:
            text = f"{seconds/86400:g} d"
        else:
            text = f"{seconds/31557600:.2f} yr"
        self.setText(text)
        self.setData(Qt.UserRole, -1. if seconds is None else float(seconds))

    def __lt__(self, other):
        if isinstance(other, _StudyTimeItem):
            return self.data(Qt.UserRole) < other.data(Qt.UserRole)
        return super().__lt__(other)


class ResultsExplorer(QWidget):
    refresh_requested = Signal(str)
    results_changed = Signal(object, bool)

    def __init__(self, context, parent: QWidget | None = None):
        super().__init__(parent)
        self.context = context
        self._build()
        context.catalogChanged.connect(self.refresh)
        context.projectChanged.connect(self._select_project)
        self.refresh()

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        header = QHBoxLayout()
        title = QLabel("结果浏览器")
        title.setStyleSheet("font-size:16px; font-weight:600;")
        header.addWidget(title)
        header.addStretch(1)
        self.summary = QLabel("")
        self.summary.setStyleSheet("color:#4a5568;")
        from .cell_fields import browse_fields
        self.cell_fields = QPushButton("逐格字段…")
        self.cell_fields.setToolTip("打开 CT 结果中的 HEAD.json，查看选定时刻的压力、孔容、固体和水域组分")
        self.cell_fields.clicked.connect(lambda: browse_fields(self))
        header.addWidget(self.cell_fields)
        self.scope = QComboBox()
        self.scope.addItem("科研成果", "overview")
        self.scope.addItem("CT · 模型阶段", "gem-history")
        self.scope.addItem("GEMS3K · 四天换液", "gem-short")
        self.scope.addItem("GEMS3K · 55R 三档流量", "gem-flows")
        self.scope.addItem("当前项目的全部运行", "all")
        self.scope.addItem("CT 观测资料", "observations")
        self.scope.addItem("含归档项目的全部运行", "archive")
        header.addWidget(self.scope)
        header.addWidget(self.summary)
        layout.addLayout(header)

        filters = QHBoxLayout()
        self.project_combo = QComboBox()
        self.project_combo.setMinimumWidth(180)
        self.status_combo = QComboBox()
        self.status_combo.addItem("全部状态", "")
        for status in STATUS_ORDER:
            self.status_combo.addItem(STATUS_STYLE.get(status, (status,))[0], status)
        self.kind_combo = QComboBox()
        for label, value in (("全部类别", ""), ("正式科研", "production"),
                             ("候选计算", "candidate"), ("诊断试验", "diagnostic"),
                             ("合成演示", "synthetic")):
            self.kind_combo.addItem(label, value)
        self.search = QLineEdit()
        self.search.setPlaceholderText("关键词：运行名称、科学目的、求解器…")
        self.search.setClearButtonEnabled(True)
        filters.addWidget(QLabel("项目"))
        filters.addWidget(self.project_combo)
        filters.addWidget(QLabel("状态"))
        filters.addWidget(self.status_combo)
        filters.addWidget(QLabel("类别"))
        filters.addWidget(self.kind_combo)
        filters.addWidget(self.search, 1)
        self.refresh_button = QPushButton("刷新已发布结果")
        self.refresh_button.setToolTip("读回已发布的结果和原生阶段记录")
        filters.addWidget(self.refresh_button)
        layout.addLayout(filters)

        facets = QHBoxLayout()
        self.sample_combo = QComboBox()
        self.sample_combo.setMinimumWidth(140)
        self.database_filter = QComboBox()
        self.database_filter.setMinimumWidth(130)
        self.grid_filter = QComboBox()
        self.grid_filter.setMinimumWidth(80)
        self.fluid_filter = QComboBox()
        self.fluid_filter.setMinimumWidth(90)
        self.mineral_filter = QLineEdit()
        self.mineral_filter.setPlaceholderText("矿物相（如 Quartz）")
        self.mineral_filter.setClearButtonEnabled(True)
        self.mineral_filter.setMaximumWidth(170)
        self.model_filter = QComboBox()
        self.model_filter.setMinimumWidth(150)
        self.scenario_filter = QComboBox()
        self.scenario_filter.setMinimumWidth(140)
        self.temperature_filter = QCheckBox("温度")
        self.temperature_min = QDoubleSpinBox()
        self.temperature_max = QDoubleSpinBox()
        for box in (self.temperature_min, self.temperature_max):
            box.setRange(-50, 1000)
            box.setDecimals(0)
            box.setSuffix(" °C")
            box.setMaximumWidth(90)
        self.temperature_max.setValue(400)
        self.time_filter = QCheckBox("时间")
        self.time_min = QDoubleSpinBox()
        self.time_max = QDoubleSpinBox()
        for box in (self.time_min, self.time_max):
            box.setRange(0, 10000)
            box.setDecimals(1)
            box.setSuffix(" yr")
            box.setMaximumWidth(90)
        self.time_max.setValue(500)
        self.has_fields = QCheckBox("仅有结果")
        self.reset_filter = QPushButton("重置筛选")
        facets.addWidget(QLabel("样品"))
        facets.addWidget(self.sample_combo)
        facets.addWidget(QLabel("数据库"))
        facets.addWidget(self.database_filter)
        facets.addWidget(QLabel("网格"))
        facets.addWidget(self.grid_filter)
        facets.addWidget(QLabel("流体"))
        facets.addWidget(self.fluid_filter)
        facets.addStretch(1)
        layout.addLayout(facets)
        facets = QHBoxLayout()
        facets.addWidget(QLabel("矿物相"))
        facets.addWidget(self.mineral_filter)
        facets.addWidget(QLabel("模型版本"))
        facets.addWidget(self.model_filter)
        facets.addWidget(QLabel("科学情景"))
        facets.addWidget(self.scenario_filter)
        facets.addStretch(1)
        layout.addLayout(facets)

        facets_time = QHBoxLayout()
        facets_time.addWidget(self.time_filter)
        facets_time.addWidget(self.time_min)
        facets_time.addWidget(QLabel("–"))
        facets_time.addWidget(self.time_max)
        facets_time.addWidget(self.temperature_filter)
        facets_time.addWidget(self.temperature_min)
        facets_time.addWidget(QLabel("–"))
        facets_time.addWidget(self.temperature_max)
        facets_time.addWidget(self.has_fields)
        facets_time.addStretch(1)
        facets_time.addWidget(self.reset_filter)
        layout.addLayout(facets_time)

        actions = QHBoxLayout()
        self.open_button = QPushButton("打开结果")
        self.view_button = QPushButton("三维查看")
        self.analyze_button = QPushButton("分析")
        self.compare_button = QPushButton("比较所选 (2)")
        self.compare3d_button = QPushButton("三维比较")
        self.compare3d_button.setToolTip("选择一条计算比较不同时刻，或选择两条计算分别选场。")
        self.favorite_button = QPushButton("收藏 / 取消")
        self.archive_button = QPushButton("归档")
        self.delete_button = QPushButton("删除计算结果…")
        self.export_csv_button = QPushButton("导出清单 CSV")
        self.report_button = QPushButton("导出运行报告…")
        self.failure_button = QPushButton("失败汇总…")
        self.param_compare_button = QPushButton("参数比较 (2)")
        for button in (self.open_button, self.view_button, self.analyze_button,
                       self.compare_button, self.compare3d_button,
                       self.param_compare_button):
            actions.addWidget(button)
        actions.addStretch(1)
        self.only_favorites = QPushButton("仅收藏")
        self.only_favorites.setCheckable(True)
        actions.addWidget(self.only_favorites)
        layout.addLayout(actions)
        files = QHBoxLayout()
        for button in (self.export_csv_button, self.report_button, self.failure_button,
                       self.favorite_button, self.archive_button):
            files.addWidget(button)
        files.addStretch(1)
        files.addWidget(self.delete_button)
        layout.addLayout(files)

        self.table = QTableWidget(0, 9)
        self.table.setProperty("dataColumns", [0, 2, 3, 5])
        self.table.setHorizontalHeaderLabels(
            ["运行", "状态", "项目", "科学情景", "网格", "数据库",
             "模拟时间", "场数据", "收藏"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSortingEnabled(True)
        self.table.setAlternatingRowColors(True)
        header_view = self.table.horizontalHeader()
        header_view.setSectionResizeMode(0, QHeaderView.Stretch)
        header_view.setSectionResizeMode(3, QHeaderView.Stretch)
        for column in (1, 2, 4, 5, 6, 7, 8):
            header_view.setSectionResizeMode(column, QHeaderView.ResizeToContents)
        self.created_column = add_created_column(self.table, 2)
        layout.addWidget(self.table, 1)


        self.project_combo.currentIndexChanged.connect(self._project_changed)
        self.status_combo.currentIndexChanged.connect(self.refresh)
        self.kind_combo.currentIndexChanged.connect(self.refresh)
        self.search.textChanged.connect(self.refresh)
        self.refresh_button.clicked.connect(self._request_refresh)
        self.scope.currentIndexChanged.connect(self.refresh)
        self.only_favorites.toggled.connect(self.refresh)
        self.sample_combo.currentIndexChanged.connect(self.refresh)
        self.database_filter.currentIndexChanged.connect(self.refresh)
        self.grid_filter.currentIndexChanged.connect(self.refresh)
        self.fluid_filter.currentIndexChanged.connect(self.refresh)
        self.mineral_filter.textChanged.connect(self.refresh)
        self.model_filter.currentIndexChanged.connect(self.refresh)
        self.scenario_filter.currentIndexChanged.connect(self.refresh)
        self.time_filter.toggled.connect(self.refresh)
        self.time_min.valueChanged.connect(self.refresh)
        self.time_max.valueChanged.connect(self.refresh)
        self.temperature_filter.toggled.connect(self.refresh)
        self.temperature_min.valueChanged.connect(self.refresh)
        self.temperature_max.valueChanged.connect(self.refresh)
        self.has_fields.toggled.connect(self.refresh)
        self.reset_filter.clicked.connect(self._reset_filters)
        self.table.doubleClicked.connect(self._open_selected)
        self.open_button.clicked.connect(self._open_selected)
        self.view_button.clicked.connect(self._view_selected)
        self.analyze_button.clicked.connect(self._analyze_selected)
        self.compare_button.clicked.connect(self._compare_selected)
        self.compare3d_button.clicked.connect(self._compare_3d)
        self.favorite_button.clicked.connect(self._toggle_favorite)
        self.export_csv_button.clicked.connect(self._export_csv)
        self.report_button.clicked.connect(self._export_report)
        self.failure_button.clicked.connect(self._show_failures)
        self.param_compare_button.clicked.connect(self._compare_parameters)
        self.archive_button.clicked.connect(self._archive_selected)
        self.delete_button.clicked.connect(self._delete_selected)

    def _project_changed(self) -> None:
        self.refresh()

    def _request_refresh(self) -> None:
        # The task manager broadcasts a single catalogChanged on completion.
        self.refresh_requested.emit(str(self.project_combo.currentData() or ""))

    def _select_project(self, project_id: str) -> None:
        index = self.project_combo.findData(project_id)
        if index >= 0:
            self.project_combo.setCurrentIndex(index)

    def _reload_facets(self) -> None:
        project_id = self.project_combo.currentData()
        current_sample = self.sample_combo.currentData()
        self.sample_combo.blockSignals(True)
        self.sample_combo.clear()
        self.sample_combo.addItem("全部样品", "")
        if project_id:
            rows = self.context.catalog.query(
                "SELECT id, name, title FROM samples WHERE project_id=?1 OR id IN"
                " (SELECT sample_id FROM desktop_runs WHERE project_id=?1) ORDER BY name", (project_id,))
        else:
            rows = self.context.catalog.query(
                "SELECT id, name, title FROM samples WHERE project_id IN (SELECT id FROM desktop_projects) ORDER BY name LIMIT 200")
        for row in rows:
            self.sample_combo.addItem(row["title"] or row["name"], row["id"])
        if current_sample:
            index = self.sample_combo.findData(current_sample)
            if index >= 0:
                self.sample_combo.setCurrentIndex(index)
        self.sample_combo.blockSignals(False)

        model_query = (
            "SELECT r.id, m.title || ' · ' || r.name AS label"
            " FROM model_revisions r JOIN models m ON m.id=r.model_id JOIN desktop_projects p ON p.id=m.project_id"
            + (" WHERE m.project_id=?1 OR r.id IN (SELECT model_revision_id FROM desktop_runs WHERE project_id=?1)" if project_id else "")
            + " ORDER BY r.revision DESC LIMIT 300")
        scenario_query = (
            "SELECT s.id, '分支 ' || s.branch || ' · ' || s.title AS label"
            " FROM desktop_scenarios s JOIN desktop_experiments e ON e.id=s.experiment_id JOIN desktop_projects p ON p.id=e.project_id"
            + (" WHERE e.project_id=?" if project_id else "")
            + " ORDER BY s.branch LIMIT 300")
        for combo, label, query, empty in (
            (self.database_filter, "全部数据库",
             "SELECT id, COALESCE(title,name) AS label FROM databases ORDER BY name", ""),
            (self.grid_filter, "全部网格",
             "SELECT DISTINCT grid FROM desktop_runs WHERE grid<>'' ORDER BY grid", ""),
            (self.fluid_filter, "全部流体",
             "SELECT DISTINCT fluid FROM run_stages WHERE run_id IN (SELECT id FROM desktop_runs) AND fluid<>'' ORDER BY fluid", ""),
            (self.model_filter, "全部模型版本", model_query, ""),
            (self.scenario_filter, "全部情景", scenario_query, ""),
        ):
            current = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            combo.addItem(label, empty)
            try:
                rows = (self.context.catalog.query(query, (project_id,))
                        if project_id and query.startswith(("SELECT r.id", "SELECT s.id"))
                        else self.context.catalog.query(query))
            except Exception:  # noqa: BLE001
                rows = []
            for row in rows:
                values = tuple(row)
                combo.addItem(str(values[1] if len(values) > 1 else values[0]),
                              str(values[0]))
            if current:
                index = combo.findData(current)
                if index >= 0:
                    combo.setCurrentIndex(index)
            combo.blockSignals(False)

    def _reset_filters(self) -> None:
        for selector in (self.status_combo, self.kind_combo):
            selector.blockSignals(True)
            selector.setCurrentIndex(0)
            selector.blockSignals(False)
        self.search.blockSignals(True)
        self.search.clear()
        self.search.blockSignals(False)
        for combo in (self.sample_combo, self.database_filter, self.grid_filter,
                      self.fluid_filter, self.model_filter, self.scenario_filter):
            combo.blockSignals(True)
            combo.setCurrentIndex(0)
            combo.blockSignals(False)
        self.mineral_filter.blockSignals(True)
        self.mineral_filter.clear()
        self.mineral_filter.blockSignals(False)
        self.time_filter.blockSignals(True)
        self.time_filter.setChecked(False)
        self.time_filter.blockSignals(False)
        self.temperature_filter.blockSignals(True)
        self.temperature_filter.setChecked(False)
        self.temperature_filter.blockSignals(False)
        self.has_fields.blockSignals(True)
        self.has_fields.setChecked(False)
        self.has_fields.blockSignals(False)
        self.refresh()

    # ------------------------------------------------------------------ data
    def refresh(self) -> None:
        from ..core import ct_dispatch
        ct_dispatch.refresh(self.context.catalog)
        selected = set(self.selected_run_ids())
        current = self.project_combo.currentData()
        if current is None:
            current = self.context.current_project_id
        self.project_combo.blockSignals(True)
        self.project_combo.clear()
        include_archive = self.scope.currentData() == "archive"
        self.project_combo.addItem("全部项目" if include_archive else "全部当前项目", "")
        for project in self.context.catalog.list_projects(include_archive=include_archive):
            self.project_combo.addItem(project["title"] or project["name"], project["id"])
        if current:
            index = self.project_combo.findData(current)
            if index >= 0:
                self.project_combo.setCurrentIndex(index)
        self.project_combo.blockSignals(False)
        self._reload_facets()

        project_id = self.project_combo.currentData() or None
        time_on = self.time_filter.isChecked()
        rows = self.context.catalog.list_runs(
            project_id=project_id or None,
            sample_id=self.sample_combo.currentData() or None,
            status=self.status_combo.currentData() or None,
            kind=self.kind_combo.currentData() or None,
            database_id=self.database_filter.currentData() or None,
            model_revision_id=self.model_filter.currentData() or None,
            scenario_id=self.scenario_filter.currentData() or None,
            grid=self.grid_filter.currentData() or None,
            fluid=self.fluid_filter.currentData() or None,
            mineral=self.mineral_filter.text().strip() or None,
            time_min_s=self.time_min.value() * 31557600 if time_on else None,
            time_max_s=self.time_max.value() * 31557600 if time_on else None,
            temperature_min=self.temperature_min.value()
            if self.temperature_filter.isChecked() else None,
            temperature_max=self.temperature_max.value()
            if self.temperature_filter.isChecked() else None,
            has_fields=True if self.has_fields.isChecked() else None,
            observations=self.scope.currentData() == "observations",
            scientific_overview=self.scope.currentData() == "overview" and project_id not in (COMPARISON_PROJECT, TEMPORARY_PROJECT),
            include_archived_projects=include_archive,
            search=self.search.text().strip() or None,
            limit=800,
        )
        scope = self.scope.currentData()
        def gem(row):
            return row["solver"] in ("PETSc + MPI + GEMS3K","PETSc + MPI + PhreeqcRM HT")
        if scope in ("gem-history","gem-short"):
            rows = [r for r in rows if gem(r) and r["purpose"]==scope.removeprefix("gem-")]
        elif scope=="gem-flows":
            order = ("low","short","high")
            from ..core.brothers import SAMPLES
            # Portable installs have no registered reference specimen. Avoid
            # matching unrelated runs that also have an empty sample ID.
            reference = SAMPLES.get("55R")
            sample = reference and self.context.catalog.scalar(
                "SELECT sample_id FROM runs WHERE id=?", (reference[1],))
            rows = [r for r in rows if sample and gem(r) and r["sample_id"]==sample and r["purpose"] in order]
            rows.sort(key=lambda r:order.index(r["purpose"]))
        elif scope=="overview":
            rows = [r for r in rows if not gem(r) or r["purpose"]=="history"]
        if self.only_favorites.isChecked():
            rows = [row for row in rows if row["favorite"]]
        self._current_rows = list(rows)
        with QSignalBlocker(self.table):
            self.table.setSortingEnabled(False)
            try:
                self.table.clearSelection()
                self._resize_results(len(rows))
                # ResizeToContents delegates should measure one completed
                # update, not every intermediate change of text, role or tip.
                model = self.table.model()
                with QSignalBlocker(model):
                    for index, row in enumerate(rows):
                        scenario = self._scenario_name(row["scenario_id"])
                        if gem(row):
                            scenario = {"short":"四天 · 中档","low":"四天 · 低流量","high":"四天 · 高流量",
                                        "history":"模型阶段"}.get(row["purpose"],scenario)
                        self._update_result(index, row, scenario)
                if rows:
                    model.dataChanged.emit(model.index(0, 0), model.index(len(rows) - 1, self.created_column))
            finally:
                self.table.setSortingEnabled(True)
            selection = self.table.selectionModel()
            for index in range(self.table.rowCount()):
                item = self.table.item(index, 0)
                if item.data(Qt.UserRole) in selected:
                    selection.select(self.table.indexFromItem(item),
                                     QItemSelectionModel.Select | QItemSelectionModel.Rows)
        self.summary.setText(f"显示 {len(rows)} 条")
        self.results_changed.emit(self._current_rows, include_archive)

    def _resize_results(self, size: int) -> None:
        # Clearing a populated QTableWidget can abort inside Shiboken::destroy.
        # Keep cells across refreshes and return ownership to Python before
        # shrinking a filtered view, so Qt only removes empty rows.
        table = self.table
        old = table.rowCount()
        if size == old:
            return
        with QSignalBlocker(table.model()):
            for row in range(size, old):
                for column in range(table.columnCount()):
                    table.takeItem(row, column)
        table.setRowCount(size)
        with QSignalBlocker(table.model()):
            for row in range(old, size):
                for column in range(table.columnCount()):
                    if column == self.created_column:
                        item = CreatedItem(None)
                    elif column == 6:
                        item = _StudyTimeItem(None)
                    else:
                        item = QTableWidgetItem()
                    table.setItem(row, column, item)

    def _update_result(self, index, row, scenario):
        table = self.table
        title = row["title"] or row["name"]
        name = table.item(index, 0)
        name.setText(f"{title}  [合成]" if row["kind"] == "synthetic" else title)
        name.setData(Qt.UserRole, row["id"])
        name.setToolTip(f"{title}\n{row['purpose'] or ''}".strip())
        status = str(row["status"])
        label, color, _ = STATUS_STYLE.get(status, (status, "#4a5568", "#fff"))
        item = table.item(index, 1)
        item.setText(label)
        item.setForeground(QColor(color))
        item.setData(Qt.UserRole, status)
        table.item(index, 2).setText(self._project_name(row["project_id"]))
        table.item(index, 3).setText(scenario or "—")
        table.item(index, 4).setText(str(row["grid"] or "—"))
        db, evidence = ((self._database_name(row["database_id"]), row["database_sha256"] or "文件指纹待核")
                        if row["database_id"] else _missing_database(row))
        table.item(index, 5).setText(db)
        table.item(index, 5).setToolTip(evidence)
        table.item(index, 6).set_seconds(row["accepted_s"])
        fields = table.item(index, 7)
        fields.setText(str(row["field_set_count"]))
        fields.setToolTip("" if row["field_set_count"] else _field_note(row))
        table.item(index, 8).setText("★" if row["favorite"] else "")
        table.item(index, self.created_column).set_created(row["created"])

    def publish_visible_rows(self) -> None:
        """Share the same rows the result table is currently displaying."""
        self.results_changed.emit(self._current_rows, self.scope.currentData() == "archive")

    def _project_name(self, project_id: str) -> str:
        if not project_id:
            return "—"
        rows = self.context.catalog.query("SELECT title,name FROM projects WHERE id=?",
                                          (project_id,))
        return (rows[0]["title"] or rows[0]["name"]) if rows else project_id

    def _scenario_name(self, scenario_id: str) -> str:
        if not scenario_id:
            return ""
        rows = self.context.catalog.query("SELECT title FROM scenarios WHERE id=?",
                                          (scenario_id,))
        return rows[0]["title"] if rows else ""

    def _database_name(self, database_id: str) -> str:
        rows = self.context.catalog.query("SELECT title,name FROM databases WHERE id=?",
                                          (database_id,))
        return (rows[0]["title"] or rows[0]["name"]) if rows else database_id

    def _compare_parameters(self) -> None:
        from PySide6.QtWidgets import (
            QDialog, QHeaderView, QTableWidget, QTableWidgetItem, QVBoxLayout,
        )
        from PySide6.QtGui import QColor

        from ..core.run_compare import compare_runs, summary_text

        ids = self.selected_run_ids()
        if len(ids) != 2:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.information(self, "选择两个运行", "请选择恰好两个运行进行比较。")
            return
        result = compare_runs(self.context.catalog, ids[0], ids[1])
        dialog = QDialog(self)
        dialog.setWindowTitle("运行参数比较")
        dialog.resize(1000, 700)
        layout = QVBoxLayout(dialog)
        summary = QLabel(summary_text(result))
        summary.setWordWrap(True)
        layout.addWidget(summary)
        table = QTableWidget(0, 4)
        table.setHorizontalHeaderLabels(["分组", "参数", "运行 A", "运行 B"])
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        for row in result["rows"]:
            index = table.rowCount()
            table.insertRow(index)
            table.setItem(index, 0, QTableWidgetItem(row["group"]))
            table.setItem(index, 1, QTableWidgetItem(row["label"]))
            a_item = QTableWidgetItem(row["a"])
            b_item = QTableWidgetItem(row["b"])
            if not row["same"]:
                for item in (a_item, b_item):
                    item.setForeground(QColor("#c53030"))
            table.setItem(index, 2, a_item)
            table.setItem(index, 3, b_item)
        layout.addWidget(table, 1)
        close = QPushButton("关闭")
        close.clicked.connect(dialog.accept)
        layout.addWidget(close)
        dialog.exec()

    def _show_failures(self) -> None:
        from PySide6.QtWidgets import QDialog, QVBoxLayout, QTableWidget, QTableWidgetItem, QHeaderView, QPushButton

        from ..core.diagnostics import failure_summary, summary_text

        summary = failure_summary(
            self.context.catalog,
            self.project_combo.currentData() or self.context.current_project_id or None)
        dialog = QDialog(self)
        dialog.setWindowTitle("失败结果汇总与诊断")
        dialog.resize(980, 620)
        layout = QVBoxLayout(dialog)
        text = QLabel(summary_text(summary))
        text.setWordWrap(True)
        text.setStyleSheet("color:#4a5568;")
        layout.addWidget(text)
        table = QTableWidget(0, 4)
        table.setHorizontalHeaderLabels(["运行", "状态", "类别", "错误"])
        table.setProperty("dataColumns", [0])
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        created_column = add_created_column(table, 2)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        for category, rows in summary["groups"].items():
            for row in rows:
                index = table.rowCount()
                table.insertRow(index)
                name_item = QTableWidgetItem(row["title"] or row["name"])
                name_item.setData(Qt.UserRole, row["id"])
                table.setItem(index, 0, name_item)
                table.setItem(index, 1, QTableWidgetItem(row["status"]))
                table.setItem(index, 2, QTableWidgetItem(category))
                table.setItem(index, 3, QTableWidgetItem((row.get("error") or "")[:300]))
                table.setItem(index, created_column, CreatedItem(row["created"]))
        table.horizontalHeader().setSortIndicator(-1, Qt.AscendingOrder)
        table.setSortingEnabled(True)
        layout.addWidget(table, 1)
        open_button = QPushButton("打开所选运行")
        close_button = QPushButton("关闭")

        def open_selected() -> None:
            selected = table.selectionModel().selectedRows()
            if not selected:
                return
            item = table.item(selected[0].row(), 0)
            run_id = str(item.data(Qt.UserRole))
            self.context.open_tab("run", {"run_id": run_id})
            dialog.accept()

        open_button.clicked.connect(open_selected)
        close_button.clicked.connect(dialog.accept)
        buttons = QHBoxLayout()
        buttons.addWidget(open_button)
        buttons.addStretch(1)
        buttons.addWidget(close_button)
        layout.addLayout(buttons)
        dialog.exec()

    def _export_csv(self) -> None:
        from PySide6.QtWidgets import QFileDialog

        from ..core.run_report import runs_csv

        path, _ = QFileDialog.getSaveFileName(
            self, "导出结果清单", str(self.context.catalog.path.parent / "results.csv"),
            "CSV (*.csv)")
        if not path:
            return
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\ufeff" + runs_csv(getattr(self, "_current_rows", [])),
                          encoding="utf-8")
        self.context.notify(f"结果清单已导出：{target}")

    def _export_report(self) -> None:
        from PySide6.QtWidgets import QFileDialog

        from ..core.run_report import build_run_report, report_markdown

        run_id = self.selected_run_ids()[0] if self.selected_run_ids() else ""
        if not run_id:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出运行报告",
            str(self.context.catalog.path.parent / f"run_report_{run_id}.md"),
            "Markdown (*.md)")
        if not path:
            return
        report = build_run_report(self.context.catalog, run_id)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(report_markdown(report), encoding="utf-8")
        self.context.notify(f"运行报告已导出：{target}")
        self.context.audit("export_run_report", "run", run_id, {"path": str(target)})

    # --------------------------------------------------------------- selection
    def selected_run_ids(self) -> list[str]:
        ids: list[str] = []
        for index in self.table.selectionModel().selectedRows():
            item = self.table.item(index.row(), 0)
            if item and item.data(Qt.UserRole):
                ids.append(str(item.data(Qt.UserRole)))
        return ids

    def _open_selected(self) -> None:
        ids = self.selected_run_ids()
        if not ids:
            return
        self.context.set_run(ids[0])
        self.context.open_tab("run", {"run_id": ids[0]})

    def _view_selected(self) -> None:
        ids = self.selected_run_ids()
        if ids:
            self.context.set_run(ids[0])
            self.context.open_tab("view3d", {"run_id": ids[0]})

    def _analyze_selected(self) -> None:
        ids = self.selected_run_ids()
        if ids:
            self.context.set_run(ids[0])
            self.context.open_tab("analysis", {"run_id": ids[0]})

    def _compare_selected(self) -> None:
        ids = self.selected_run_ids()
        if len(ids) < 2:
            self.context.notify("请选择两条运行进行比较")
            return
        self.context.open_tab("analysis", {"compare": ids[:2]})

    def _compare_3d(self) -> None:
        ids = self.selected_run_ids()
        if len(ids) not in (1, 2):
            self.context.notify("请选一条或两条计算")
            return
        self.context.open_tab("compare3d", {"runs": ids})

    def _toggle_favorite(self) -> None:
        for run_id in self.selected_run_ids():
            rows = self.context.catalog.query(
                "SELECT favorite FROM run_overlays WHERE run_id=?", (run_id,))
            current = bool(rows[0]["favorite"]) if rows else False
            self.context.catalog.set_overlay(run_id, favorite=not current)
        self.refresh()

    def _delete_selected(self) -> None:
        from .remove_dialog import confirm_delete
        confirm_delete(self, self.context, "run", self.selected_run_ids())

    def _archive_selected(self) -> None:
        for run_id in self.selected_run_ids():
            ok = self.context.compute.transition(run_id, RunStatus.ARCHIVED, "从结果浏览器归档")
            if not ok:
                self.context.notify("已导入运行仅可标记归档，原始文件不变")
        self.context.changed()


def _failure_hint(error: str) -> str:
    text = error.lower()
    if "数据库" in error or "矿物" in error or "database" in text or "mineral" in text:
        return "检查热力学数据库相容性（缺失矿物相/组分基），必要时更换数据库后新建版本"
    if "冻结" in error or "输入" in error or "changed" in text or "frozen" in text:
        return "输入或冻结参数发生变化；核对模型版本/数据库 SHA，必要时建立新的科学身份"
    if "收敛" in error or "convergence" in text or "solver" in text:
        return "检查时间步/网格与温压边界；可先降低网格或缩短阶段做诊断运行"
    if "checkpoint" in text or "检查点" in error:
        return "确认检查点文件存在且可读；不要删除生产检查点"
    if "内存" in error or "memory" in text or "磁盘" in error or "disk" in text:
        return "检查资源预算/磁盘空间；降低并行或网格后重新预检"
    if "权限" in error or "permission" in text:
        return "检查运行目录写权限与调度账号"
    return "查看日志尾部、预检记录与父子运行；必要时生成调度工单交由值班人员核对"


class RunDetailPage(QWidget):
    """Result entry point for a single run."""

    def __init__(self, context, run_id: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.context = context
        self.run_id = run_id
        self._build()
        self.refresh()

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        header = QHBoxLayout()
        self.title = QLabel("运行结果")
        self.title.setStyleSheet("font-size:16px; font-weight:600;")
        header.addWidget(self.title, 1)
        self.status = QLabel("")
        header.addWidget(self.status)
        layout.addLayout(header)

        self.error_banner = QLabel("")
        self.error_banner.setWordWrap(True)
        self.error_banner.setStyleSheet(
            "color:#c53030; background:#fff5f5; border:1px solid #fc8181;"
            "border-radius:4px; padding:4px;")
        self.error_banner.setVisible(False)
        layout.addWidget(self.error_banner)

        note_row = QHBoxLayout()
        note_row.addWidget(QLabel("运行备注"))
        self.note_edit = QLineEdit()
        self.note_edit.setPlaceholderText("运行备注")
        self.save_note_button = QPushButton("保存备注")
        note_row.addWidget(self.note_edit, 1)
        note_row.addWidget(self.save_note_button)
        layout.addLayout(note_row)

        meta = QHBoxLayout()
        self.meta = QLabel("")
        self.meta.setStyleSheet("color:#4a5568;")
        self.meta.setWordWrap(True)
        meta.addWidget(self.meta, 1)
        self.view_button = QPushButton("三维查看")
        self.analyze_button = QPushButton("分析此运行")
        self.open_folder = QPushButton("打开输出目录")
        for button in (self.view_button, self.analyze_button, self.open_folder):
            meta.addWidget(button)
        layout.addLayout(meta)

        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)

        fields_widget = QWidget()
        fields_layout = QVBoxLayout(fields_widget)
        fields_layout.setContentsMargins(0, 0, 0, 0)
        self.fields_table = QTableWidget(0, 5)
        self.fields_table.setHorizontalHeaderLabels(
            ["阶段 / 快照", "时间", "格式", "原生网格", "变量数"])
        self.fields_table.verticalHeader().setVisible(False)
        self.fields_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.fields_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.fields_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.fields_table.doubleClicked.connect(self._open_field_3d)
        self.fields_table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        fields_layout.addWidget(self.fields_table, 1)
        self.compare_fields = QPushButton("三维比较所选场…")
        self.compare_fields.clicked.connect(self._compare_fields)
        fields_layout.addWidget(self.compare_fields, 0, Qt.AlignLeft)
        self.cells_button = QPushButton("查看所选阶段逐格值…")
        self.face_button = QPushButton("查看面流量…")
        self.face_button.clicked.connect(self._face_rates)
        self.grid_csv_button = QPushButton("导出所选阶段全网格 CSV…")
        field_actions = QHBoxLayout()
        for button in (self.cells_button,self.face_button,self.grid_csv_button):
            field_actions.addWidget(button)
        field_actions.addStretch(1)
        from .snapshot_dialog import delete_field,snapshots
        self.snapshot_button=QPushButton("场快照…")
        self.snapshot_button.clicked.connect(lambda: snapshots(self,self.run_id))
        self.delete_field_button=QPushButton("删除场…")
        self.delete_field_button.clicked.connect(lambda: delete_field(self))
        field_actions.addWidget(self.snapshot_button)
        field_actions.addWidget(self.delete_field_button)
        fields_layout.addLayout(field_actions)
        self.cells_button.clicked.connect(lambda: self._stage_cells(False))
        self.grid_csv_button.clicked.connect(lambda: self._stage_cells(True))
        self.tabs.addTab(fields_widget, "场数据")

        variables_widget = QWidget()
        variables_layout = QVBoxLayout(variables_widget)
        variables_layout.setContentsMargins(0, 0, 0, 0)
        self.variables_table = QTableWidget(0, 7)
        self.variables_table.setHorizontalHeaderLabels(
            ["变量", "物理场", "单位", "类型", "分量", "原生网格", "来源"])
        self.variables_table.verticalHeader().setVisible(False)
        self.variables_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.variables_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.variables_table.horizontalHeader().setSectionResizeMode(6, QHeaderView.Stretch)
        variables_layout.addWidget(self.variables_table, 1)
        self.tabs.addTab(variables_widget, "动态变量")

        stages_widget = QWidget()
        stages_layout = QVBoxLayout(stages_widget)
        self.stages_table = QTableWidget(0, 4)
        self.stages_table.setHorizontalHeaderLabels(["阶段", "流体", "温度 (°C)", "时长"])
        self.stages_table.verticalHeader().setVisible(False)
        self.stages_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.stages_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        stages_layout.addWidget(self.stages_table, 1)
        self.tabs.addTab(stages_widget, "流体历史")
        from .stage_responses import StageResponsePage
        self.responses = StageResponsePage()
        self.response_index = self.tabs.addTab(self.responses, "阶段收支")
        self.tabs.setTabVisible(self.response_index, False)

        lineage_widget = QWidget()
        lineage_layout = QVBoxLayout(lineage_widget)
        self.lineage = QLabel("")
        self.lineage.setWordWrap(True)
        self.lineage.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lineage_layout.addWidget(self.lineage)
        lineage_layout.addStretch(1)
        self.tabs.addTab(lineage_widget, "运行链与检查点")

        artifacts_widget = QWidget()
        artifacts_layout = QVBoxLayout(artifacts_widget)
        self.artifacts_table = QTableWidget(0, 5)
        self.artifacts_table.setHorizontalHeaderLabels(
            ["类型", "文件", "大小", "SHA-256", "角色"])
        self.artifacts_table.verticalHeader().setVisible(False)
        self.artifacts_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.artifacts_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        artifacts_layout.addWidget(self.artifacts_table, 1)
        self.tabs.addTab(artifacts_widget, "资产")

        logs_widget = QWidget()
        logs_layout = QVBoxLayout(logs_widget)
        self.refresh_logs = QPushButton("刷新日志")
        self.refresh_logs.clicked.connect(lambda: self._load_logs(self.context.catalog.get_run(self.run_id)))
        logs_layout.addWidget(self.refresh_logs, 0, Qt.AlignLeft)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(4000)
        self.log_view.setPlaceholderText("此运行没有日志文件。")
        logs_layout.addWidget(self.log_view, 1)
        self.tabs.addTab(logs_widget, "日志")

        self.save_note_button.clicked.connect(self._save_note)
        self.fields_table.itemSelectionChanged.connect(self._show_variables)
        self.view_button.clicked.connect(self._view_selected)
        self.analyze_button.clicked.connect(self._analyze)
        self.open_folder.clicked.connect(self._open_output)
        self.tabs.currentChanged.connect(self._update_field_actions)
        self.responses.targetChanged.connect(self._update_field_actions)

    def _project_changed(self) -> None:
        self._reload_facets()
        self.refresh()

    def _reload_facets(self) -> None:
        project_id = self.project_combo.currentData()
        current_sample = self.sample_combo.currentData()
        self.sample_combo.blockSignals(True)
        self.sample_combo.clear()
        self.sample_combo.addItem("全部样品", "")
        if project_id:
            rows = self.context.catalog.query(
                "SELECT id, name, title FROM samples WHERE project_id=?1 OR id IN"
                " (SELECT sample_id FROM desktop_runs WHERE project_id=?1) ORDER BY name", (project_id,))
        else:
            rows = self.context.catalog.query(
                "SELECT id, name, title FROM samples WHERE project_id IN (SELECT id FROM desktop_projects) ORDER BY name LIMIT 200")
        for row in rows:
            self.sample_combo.addItem(row["title"] or row["name"], row["id"])
        if current_sample:
            index = self.sample_combo.findData(current_sample)
            if index >= 0:
                self.sample_combo.setCurrentIndex(index)
        self.sample_combo.blockSignals(False)

        for combo, label, query, empty in (
            (self.database_filter, "全部数据库",
             "SELECT id, COALESCE(title,name) AS label FROM databases ORDER BY name", ""),
            (self.grid_filter, "全部网格",
             "SELECT DISTINCT grid FROM desktop_runs WHERE grid<>'' ORDER BY grid", ""),
            (self.fluid_filter, "全部流体",
             "SELECT DISTINCT fluid FROM run_stages WHERE run_id IN (SELECT id FROM desktop_runs) AND fluid<>'' ORDER BY fluid", ""),
        ):
            current = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            combo.addItem(label, empty)
            try:
                rows = self.context.catalog.query(query)
            except Exception:  # noqa: BLE001
                rows = []
            for row in rows:
                values = tuple(row)
                combo.addItem(str(values[1] if len(values) > 1 else values[0]),
                              str(values[0]))
            if current:
                index = combo.findData(current)
                if index >= 0:
                    combo.setCurrentIndex(index)
            combo.blockSignals(False)

    def _reset_filters(self) -> None:
        for combo in (self.sample_combo, self.database_filter, self.grid_filter,
                      self.fluid_filter):
            combo.blockSignals(True)
            combo.setCurrentIndex(0)
            combo.blockSignals(False)
        self.mineral_filter.blockSignals(True)
        self.mineral_filter.clear()
        self.mineral_filter.blockSignals(False)
        self.time_filter.blockSignals(True)
        self.time_filter.setChecked(False)
        self.time_filter.blockSignals(False)
        self.temperature_filter.blockSignals(True)
        self.temperature_filter.setChecked(False)
        self.temperature_filter.blockSignals(False)
        self.has_fields.blockSignals(True)
        self.has_fields.setChecked(False)
        self.has_fields.blockSignals(False)
        self.refresh()

    # ------------------------------------------------------------------ data
    def refresh(self) -> None:
        run = self.context.catalog.get_run(self.run_id)
        if not run:
            self.title.setText("运行不存在")
            return
        self.title.setText(run["title"] or run["name"])
        label, color, background = STATUS_STYLE.get(str(run["status"]),
                                                    (str(run["status"]), "#4a5568", "#fff"))
        self.status.setText(label)
        self.status.setStyleSheet(
            f"color:{color}; background:{background}; border-radius:8px; padding:2px 10px;")
        overlay = self.context.catalog.query(
            "SELECT note FROM run_overlays WHERE run_id=?", (self.run_id,))
        self.note_edit.setText(overlay[0]["note"] if overlay else "")
        if run["error"]:
            hint = _failure_hint(str(run["error"]))
            self.error_banner.setText(
                f"失败原因：{run['error']}" + (f" · 诊断建议：{hint}" if hint else ""))
            self.error_banner.setVisible(True)
        else:
            self.error_banner.setVisible(False)
        grid = str(run["grid"] or "—")
        if grid.isdigit():
            grid += "³"
        metadata = json.loads(run["meta_json"] or "{}")
        study = metadata.get("all_phase_study")
        source = "原生研究队列" if study else "导入" if run["source"] == "imported" else "桌面调度"
        meta = (
            f"项目 {self._project(run['project_id'])} · 情景 {self._scenario(run['scenario_id'])} · "
            f"网格 {grid} · 求解器 {run['solver']} · 来源 {source}")
        if metadata.get("source_sample"):
            meta += f"\n来源样品 {metadata['source_sample']} · {run['purpose']}"
        if run["database_id"]:
            db = self.context.catalog.scalar("SELECT title FROM databases WHERE id=?", (run["database_id"],))
            meta += f"\n数据库 {db or run['database_id']} · SHA-256 {run['database_sha256']}"
        else:
            db, reason = _missing_database(run)
            meta += f"\n数据库 {db} · {reason}"
        if metadata.get("field_issue") or not self.context.catalog.field_sets(self.run_id):
            meta += "\n场数据 · " + _field_note(run)
        self.meta.setToolTip("")
        if study:
            params = self.context.catalog.run_params(self.run_id)
            a0, live = params["a0"], params["live"]
            a0_state = {
                "input-ready":"输入就绪", "building-geometry":"构建几何",
                "initializing-native":"初始化原生反应器", "equilibrating-native":"预平衡中",
                "cold-verified":"冷读回通过", "failed":"原生预平衡失败",
            }.get(a0["state"],a0["state"])
            phase_count = len(params["phases"])
            meta += f"\n{phase_count} 个全矿相候选 · A0 {a0_state}"
            if a0.get("checkpoint"):
                meta += f" · {a0['checkpoint']}"
            native = params.get("native_phases", {})
            if native:
                meta += f"\n{sum(item['reversible'] > 0 for item in native.values())} 相具原生双向反应位置"
                self.meta.setToolTip("\n".join(
                    f"{name} · {item['database_alias']} · 双向位置 {item['reversible']} · "
                    f"位置或容量受限 {item['spatial_or_capacity_limited']}"
                    for name,item in native.items()))
            if live.get("accepted_clock_s") is not None:
                accepted = live["accepted_clock_s"]
                meta += f"\n最新接受 {accepted/31557600:.8f} 年"
                remaining = [(i,stage["fluid"]) for i,stage in enumerate(params["physical_plan"]["stages"],1)
                             if accepted < stage["end_s"]]
                if remaining:
                    stage,feed = remaining[0]
                    pending = "等待" if params["queue_state"]=="QUEUED" else ""
                    meta += f" · {pending}第 {stage} 段 {feed}"
                if live.get("attempted_end_s") is not None and params["queue_state"]=="RUNNING":
                    meta += f" · 正在尝试至 {live['attempted_end_s']/31557600:.8f} 年"
                if live.get("recovery_head"):
                    meta += f"\n恢复 HEAD {live['recovery_head']['id']}"
            endpoints = [stage for stage in self.context.catalog.stages(self.run_id) if stage["checkpoint"]]
            if endpoints:
                meta += "\n已保存原生端点 " + " · ".join(
                    f"{row['accepted_s']/31557600:g} 年 {row['checkpoint']}" for row in endpoints)
        elif metadata.get("campaign_role") in {"petsc_production","migration_validation","scipy_validation_reference","petsc_tutorial","software_benchmark","geohistory"} and not metadata.get("publication"):
            live = self.context.catalog.run_params(self.run_id)["live"]
            backend = live.get("effective_backend") or "等待首次求解记录"
            meta += (f"\nA0 {live['a0']} · 实际后端 {backend} · {live['mpi_ranks']} ranks"
                     f" × {live.get('threads_per_rank',1)} 线程\n已接受 {live['accepted_clock_s']:g} s")
            if metadata.get("campaign_role")=="geohistory":
                meta += (f"\n任务 {live['order']} · {live['execution']} · {live['fluid']} · 完整目标 {live['target_s']/31557600:g} 年"
                         f" · 观测节点 {live['observation_stage']} · 已发布 {len(live['endpoints'])}/3"
                         f"\nDarcy 通量 {live['darcy_m_s']:.7g} m/s · Q {live['flow_m3_s']:.7g} m³/s"
                         f"\n恢复入口 {live['recovery']}")
            if metadata.get("campaign_role")=="software_benchmark":
                meta += (f"\n任务 {live['order']} · {live['execution']} · {live['fluid']} · 完整目标 {live['target_s']/86400:g} 天"
                         f" · {live['transport']} · {live['component_groups']} 组")
                meta += f"\n恢复入口 {live['recovery']}"
                if live.get("reason"):
                    meta += f"\n{live['reason']}"
            if live.get('state')=='SUPERSEDED':
                meta += "\n旧目标已由软件配对和地史研究替代，保留最后接受态和已发布端点。"
            if parent:=live.get("migration_parent"):
                meta += (f"\n迁移起点 {parent['elapsed_s']:g} s · {parent['backend']} "
                         f"父态 {parent['checkpoint']}")
            if live.get("attempted_end_s") is not None:
                meta += f" · 正在尝试至 {live['attempted_end_s']:g} s"
            elif live.get("execution") == "awaiting_compute_slot":
                meta += " · 等待进入求解作业"
            if live.get("recovery_head"):
                meta += f"\n恢复 HEAD {live['recovery_head']['id']}"
            if deployed:=live.get("deployed_transport"):
                meta += f"\n已部署 {deployed['method']} · {deployed['groups']} 组"
                if deployed.get("sha256"):
                    meta += f" · {deployed['sha256'][:12]}"
                if deployed.get("centered"):
                    meta += f" · 达到 {deployed['minimum_centered_substeps']:,} 子步可用稳态增量"
                if scope:=deployed.get("scoped_centered_driver"):
                    start, stop = scope["interval_s"]
                    label = "已登记" if scope["eligible_parent"] else "已结束父态范围"
                    meta += (f"\n按组分复用 {label} · {start/86400:g} 至 {stop/86400:g} 天"
                             f" · {scope['minimum_substeps']:,} 子步 · {scope['sha256'][:12]}")
                if scope:=deployed.get("scoped_grouped_driver"):
                    start, stop = scope["interval_s"]
                    label = "已登记" if scope["eligible_parent"] else "已结束父态范围"
                    meta += f"\n五组界面水消元 {label} · {start:g} 至 {stop:g} s · {scope['sha256'][:12]}"
                if loaded:=live.get("loaded_config_sha256"):
                    meta += f"\n当前作业已加载 {loaded[:12]}"
                    if live.get("loaded_centered_driver"):
                        meta += " · 按组分复用驱动"
                    if live.get("loaded_grouped_driver"):
                        meta += " · 五组界面水消元"
                if accepted_config:=live.get("accepted_config_sha256"):
                    meta += f"\n最近接受配置 {accepted_config[:12]}"
            elif validation:=live.get("validation_transport"):
                meta += f"\n验证配置 {validation['method']} · {validation['groups']} 组"
                if validation.get("centered"):
                    meta += " · 稳态增量"
                if validation.get("defer_full_factor"):
                    meta += " · 按需分解全域输运矩阵"
            if first_mode:=live.get("native_start_mode"):
                meta += f"\n原生化学起始模式 {first_mode}"
            if live.get("native_activity_seed")=="committed_parent":
                meta += " · 以已提交父态的溶液活动度起步"
            if source:=live.get("inherited_field_source"):
                meta += f"\n当前场来自 {source['backend']} 继承父态 {source['id']}"
            elif issue:=live.get("inherited_field_issue"):
                meta += f"\n继承场待核对 · {issue}"
            if accepted_mode:=live.get("accepted_native_mode"):
                meta += f"\n最近接受步的原生化学模式 {accepted_mode}"
            work = live.get("latest_accepted_work")
            transport=live.get("accepted_transport") or {}
            if transport:
                meta += f"\n已提交输运求解器 {transport['ksp']} · {transport['pc']}"
                if scoped:=transport.get("scoped_centered_driver"):
                    meta += f" · 按组分复用驱动 {scoped['sha256'][:12]}"
                if scoped:=transport.get("scoped_grouped_driver"):
                    meta += f" · 五组界面水消元 {scoped['sha256'][:12]}"
                if groups:=transport.get("component_groups"):
                    meta += f" · {groups} 组，每组 {transport['ranks_per_component_group']} ranks"
                if "full_communicator_factorizations" in transport:
                    meta += f" · 本接受步全体 ranks 的输运分解 {transport['full_communicator_factorizations']} 次"
                if transport.get("film_condensation"):
                    meta += (f"\n界面水消元 {transport['eliminated_film_rows']} 行，"
                             f"逐子步检验 {transport['verified_original_rows']} 行原方程")
                elif reason:=transport.get("full_matrix_reason"):
                    meta += f"\n完整双水域矩阵 · {reason}"
                if transport.get("centered_transport"):
                    meta += (f"\n稳态增量输运 · 实际求解 {transport['executed_substep_rhs']} 个组分右端项，"
                             f"逐位相同后复用 {transport['reused_substep_rhs']} 个")
                elif reason:=transport.get("ordinary_transport_reason"):
                    meta += f"\n沿用常规输运 · {reason}"
            window=(live.get("last_compute_window") or {}).get("calendar_window")
            if window:
                meta += (f"\n{window['start']} 至 {window['end']}，含轮转等待 "
                         f"{window['accepted_years_per_wall_hour']:.3f} 研究年/墙钟小时")
            if work:
                meta += (f" · 最近接受步输运 {work['transport_substeps']} 子步"
                         f" · 失败原生分区调用 {work['failed_native_rank_calls']}")
            if live.get("endpoints"):
                meta += "\n冷读回端点 " + " · ".join(f"{e['elapsed_s']/31557600:g} 年" for e in live["endpoints"])
            self.meta.setToolTip(live.get("recovery") or live.get("source",""))
        elif metadata.get("publication"):
            if backend := metadata.get("stage_backend"):
                meta += f"\n端点后端 {backend.get('version') or backend['backend']} · 原生清单 {backend['checkpoint_sha256'][:12]}"
            phases = self.context.catalog.run_params(self.run_id).get("stage_native_phases", {})
            if phases:
                meta += (f"\n{run['accepted_s']/31557600:g} 年原生端点 · {len(phases)} 相"
                         f" · {metadata['endpoint_checkpoint']}")
                self.meta.setToolTip("\n".join(
                    f"{name} · {item['database_alias']} · 双向位置 {item['reversible']} · "
                    f"仅位置受限 {item['spatially_limited']} · 孔容受限 {item['capacity_limited']} · "
                    f"共同孔容受限 {item.get('shared_body_capacity', 0)}"
                    for name,item in phases.items()))
        params = self.context.catalog.run_params(self.run_id) or {}
        history = params.get("stage_history")
        if (params.get("dispatch") or {}).get("route")=="experiment":
            spec = params.get("request", {}).get("spec", {})
            roles = {"rock":"原岩", "dense":"致密", "fill":"充填", "pore":"孔隙"}
            materials = spec.get("materials", [])
            if materials:
                meta += "\n原始标签与材料状态 · " + " · ".join(
                    f"{m['label']} {roles.get(m.get('material_kind'),m.get('material_kind'))}"
                    f"（{m.get('initial_state','—')}）" for m in materials)
            if history:
                meta += f"\n{history['sample']} · 冷读回 {len(history['endpoints'])} 段 · 未登记同尺度观测"
        self.meta.setText(meta)
        is_gem = (params.get("dispatch") or {}).get("route") in ("gem-ct","rm-ht")
        if is_gem:
            history=dict(kind="gem-ct",catalog=self.context.catalog,id=self.run_id)
            if not hasattr(self,"accepted_plot"):
                from .accepted_history import AcceptedHistory
                self.accepted_plot=AcceptedHistory(self.context,self.run_id)
                self.tabs.insertTab(self.response_index+1,self.accepted_plot,"接受步曲线")
        supported = bool(history) or (metadata.get("campaign_role") in {"software_benchmark", "geohistory"}
                     and not metadata.get("publication"))
        self.tabs.setTabVisible(self.response_index, supported)
        if supported:
            self.responses.load(history or params["live"])
        fields = self.context.catalog.field_sets(self.run_id)
        previous = self._selected_fields()
        self.compare_fields.setEnabled(bool(fields))
        self.snapshot_button.setVisible(is_gem)
        self.delete_field_button.setVisible(is_gem)
        self.delete_field_button.setEnabled(bool(fields))
        for button in (self.cells_button,self.face_button,self.grid_csv_button):
            button.setVisible(is_gem)
            button.setEnabled(bool(fields))
        self.fields_table.setRowCount(0)
        for row in fields:
            index = self.fields_table.rowCount()
            self.fields_table.insertRow(index)
            name_item = QTableWidgetItem(row["stage"] or row["name"])
            name_item.setData(Qt.UserRole, row["id"])
            self.fields_table.setItem(index, 0, name_item)
            self.fields_table.setItem(index, 1, _StudyTimeItem(row["time_s"]))
            self.fields_table.setItem(index, 2, QTableWidgetItem(str(row["format"]).upper()))
            shape = json.loads(row["shape_json"] or "null")
            self.fields_table.setItem(index, 3, QTableWidgetItem(
                " × ".join(str(v) for v in shape) if shape else "—"))
            count = self.context.catalog.scalar(
                "SELECT COUNT(*) FROM variables WHERE field_set_id=?", (row["id"],), 0)
            self.fields_table.setItem(index, 4, QTableWidgetItem(str(count)))
        for i, field in enumerate(fields):
            if field["id"] in previous:
                from PySide6.QtCore import QItemSelectionModel
                self.fields_table.selectionModel().select(self.fields_table.model().index(i, 0),
                    QItemSelectionModel.Select | QItemSelectionModel.Rows)
        if fields and not self.fields_table.selectedItems():
            self.fields_table.selectRow(0)

        stages = self.context.catalog.stages(self.run_id)
        self.stages_table.setRowCount(0)
        for row in stages:
            index = self.stages_table.rowCount()
            self.stages_table.insertRow(index)
            self.stages_table.setItem(index, 0, QTableWidgetItem(row["name"] or ""))
            self.stages_table.setItem(index, 1, QTableWidgetItem(row["fluid"] or ""))
            self.stages_table.setItem(index, 2, QTableWidgetItem(
                f"{row['temperature_C']:.1f}" if row["temperature_C"] is not None else "—"))
            duration = row["duration_s"]
            self.stages_table.setItem(index, 3, _StudyTimeItem(duration))

        checkpoints = self.context.catalog.checkpoints(self.run_id)
        children = self.context.compute.children(self.run_id)
        lines = [f"运行身份：{run['identity_hash'][:32] or '—'}",
                 f"父检查点：{run['parent_checkpoint'] or '—'}",
                 f"子运行：{', '.join(children) if children else '无'}",
                 "", "检查点:"]
        for checkpoint in checkpoints:
            lines.append(f"  · {checkpoint['name']} · {checkpoint['kind']}"
                         + (f" · {checkpoint['path']}" if checkpoint["path"] else ""))
        if not checkpoints:
            lines.append("  （无）")
        self.lineage.setText("\n".join(lines))

        self._load_logs(run)

        artifacts = self.context.catalog.artifacts(self.run_id)
        self.artifacts_table.setRowCount(0)
        for artifact in artifacts[:500]:
            index = self.artifacts_table.rowCount()
            self.artifacts_table.insertRow(index)
            self.artifacts_table.setItem(index, 0, QTableWidgetItem(artifact["kind"] or "file"))
            filename = (Path(artifact["path"]).name if "::" not in artifact["path"] else artifact["path"])
            title = artifact["title"] if artifact["role"] == "publication" else filename
            name_item = QTableWidgetItem(title or filename)
            name_item.setToolTip(artifact["path"])
            self.artifacts_table.setItem(index, 1, name_item)
            size = int(artifact["size_bytes"] or 0)
            self.artifacts_table.setItem(index, 2, QTableWidgetItem(
                f"{size / 1024 / 1024:.2f} MB" if size > 1024 * 1024 else f"{size / 1024:.1f} KB"))
            sha_item = QTableWidgetItem((artifact["sha256"] or "—")[:20])
            sha_item.setToolTip(artifact["sha256"] or "")
            self.artifacts_table.setItem(index, 3, sha_item)
            self.artifacts_table.setItem(index, 4, QTableWidgetItem(artifact["role"] or ""))

    def _save_note(self) -> None:
        note = self.note_edit.text().strip()
        self.context.catalog.set_overlay(self.run_id, note=note)
        self.context.catalog.audit("run_note", "run", self.run_id,
                                   {"note": note[:2000]})
        self.context.notify("运行备注已保存")
        self.context.changed()

    def _load_logs(self, run) -> None:
        from ..core.gem_queue import SOLVER
        candidates: list[Path] = []
        lines: list[str] = []
        if run["solver"] in (SOLVER,"PETSc + MPI + PhreeqcRM HT") and run["output_dir"]:
            folder = Path(run["output_dir"])
            candidates.extend((folder / "ledger.jsonl", folder / "worker.log"))
            lines.extend(("先核对接受与试算事件。求解器警告可能已由同一步内的重试恢复。",
                          f"工单目录  {folder}", "MPI 日志见 logs/*.log.gz。新归档按试算合并已识别的重复提示，次数含首次。"))
        for base in (run["manifest_path"], run["output_dir"]):
            if not base:
                continue
            root = Path(str(base).split("::")[0])
            log_dir = root.parent / "logs" if root.is_file() else root / "logs"
            if log_dir.is_dir():
                candidates.extend(sorted(log_dir.glob("*.log")))
        shown = 0
        for path in dict.fromkeys(candidates):
            if shown == 4:
                break
            try:
                with path.open('rb') as stream:
                    size = stream.seek(0, 2)
                    offset = max(0, size - 262144)
                    stream.seek(offset)
                    raw = stream.read(size - offset)
            except OSError:
                continue
            if offset:
                raw = raw.partition(b'\n')[2] or raw
            count = 12 if path.name == "ledger.jsonl" else 300
            tail = raw.decode("utf-8", errors="replace").splitlines()[-count:]
            suffix = " · 仅读取末尾 256 KiB" if offset else ""
            lines.append(f"===== {path.name}（尾部 {len(tail)} 行{suffix}）=====")
            if run["solver"] in (SOLVER,"PETSc + MPI + PhreeqcRM HT") and path.name == "ledger.jsonl":
                names = {"ACCEPTED": "接受", "REJECTED": "拒步", "TRIAL": "试算", "RECOVERED": "恢复"}
                for entry in tail:
                    try:
                        item = json.loads(entry)
                        if not isinstance(item, dict) or item.get("task") != self.run_id:
                            raise ValueError("wrong task")
                        status = names.get(item["event"], item["event"])
                        trial = f"  试至 {item['trial_s']} s" if "trial_s" in item else ""
                        lines.append(f"{item['at']}  {status}  已接受 {item['accepted_s']} s{trial}  "
                                     f"{item.get('checkpoint') or '—'}  {item.get('error', '')}")
                    except (ValueError, TypeError, KeyError):
                        lines.append(entry)
            else:
                lines.extend(tail)
            shown += 1
        if not shown:
            lines.append("尚无可读日志。桌面任务日志见底部任务管理器。")
        self.log_view.setPlainText("\n".join(lines))

    def _show_variables(self) -> None:
        rows = self.fields_table.selectionModel().selectedRows()
        self.delete_field_button.setEnabled(len(rows) == 1)
        current = self.fields_table.currentRow()
        field_set_id = ""
        if rows:
            item = self.fields_table.item(rows[0].row(), 0)
            field_set_id = str(item.data(Qt.UserRole)) if item else ""
        elif current >= 0:
            item = self.fields_table.item(current, 0)
            field_set_id = str(item.data(Qt.UserRole)) if item else ""
        if not field_set_id:
            return
        field=self.context.catalog.get_field_set(field_set_id)
        if field:
            self.face_button.setEnabled(not json.loads(field['meta_json'] or '{}').get('snapshot'))
        self.context.set_field_set(field_set_id)
        variables = self.context.catalog.variables(field_set_id)
        self.variables_table.setRowCount(0)
        for row in variables[:800]:
            index = self.variables_table.rowCount()
            self.variables_table.insertRow(index)
            item = QTableWidgetItem(row["title"] or row["key"])
            item.setData(Qt.UserRole, row["key"])
            self.variables_table.setItem(index, 0, item)
            self.variables_table.setItem(index, 1, QTableWidgetItem(row["domain"] or ""))
            self.variables_table.setItem(index, 2, QTableWidgetItem(row["unit"] or ""))
            self.variables_table.setItem(index, 3, QTableWidgetItem(
                "原生" if row["native"] else "派生"))
            components = json.loads(row["components_json"] or "[]")
            component_item = QTableWidgetItem(
                f"{row['ncomp']} 分量" if row["ncomp"] > 1 else "")
            if components:
                component_item.setToolTip("、".join(components[:20]))
            self.variables_table.setItem(index, 4, component_item)
            shape = json.loads(row["shape_json"] or "null")
            self.variables_table.setItem(index, 5, QTableWidgetItem(
                " × ".join(str(v) for v in shape) if shape else "—"))
            source_item = QTableWidgetItem(
                Path(str(row["source"]).split("::")[-1]).name if row["source"] else "—")
            source_item.setToolTip(str(row["source"] or ""))
            self.variables_table.setItem(index, 6, source_item)

    def _selected_field_set(self) -> str:
        rows = self.fields_table.selectionModel().selectedRows()
        if rows:
            item = self.fields_table.item(rows[0].row(), 0)
            return str(item.data(Qt.UserRole)) if item else ""
        if self.fields_table.rowCount():
            item = self.fields_table.item(0, 0)
            return str(item.data(Qt.UserRole)) if item else ""
        return ""

    def _face_rates(self):
        from ..core.gem_fields import registered
        from .face_rates import FaceRates
        from PySide6.QtWidgets import QMessageBox
        try:
            cp,row,_=registered(self.context.catalog,self.run_id,self._selected_field_set())
            dialog=FaceRates(cp,row['stage'],self)
            dialog.open()
        except (ValueError,KeyError,TypeError,OSError) as exc:
            QMessageBox.warning(self,'无法打开面流量',str(exc))

    def _stage_cells(self, export):
        from PySide6.QtWidgets import QMessageBox, QFileDialog
        from ..core.gem_fields import registered, grid_csv
        from .cell_fields import CellFields,snapshot_cells
        from zipfile import BadZipFile
        field = self._selected_field_set()
        try:
            cp,row,meta = registered(self.context.catalog,self.run_id,field)
            if export:
                name = self.run_id+"-"+row["stage"]+".csv"
                path,_ = QFileDialog.getSaveFileName(self,"导出所选阶段全网格",name,"CSV (*.csv)")
                if path:
                    count = grid_csv(self.context.catalog,self.run_id,field,path)
                    self.context.notify(f"已导出 {row['stage']} 的 {count} 格数据 · {path}")
                return
            saved=snapshot_cells(row,meta) if meta.get('snapshot') else None
            CellFields(cp,row["stage"],self,saved=saved).exec()
        except (ValueError,TypeError,KeyError,OSError,EOFError,BadZipFile,RuntimeError) as exc:
            QMessageBox.warning(self,"无法读取所选阶段",str(exc))

    def _selected_fields(self):
        rows = sorted(r.row() for r in self.fields_table.selectionModel().selectedRows())
        return [self.fields_table.item(i, 0).data(Qt.UserRole) for i in rows
                if self.fields_table.item(i, 0)]

    def _compare_fields(self):
        fields = self._selected_fields()
        if len(fields) > 2:
            self.context.notify("请最多选择两个场")
            return
        self.context.open_tab("compare3d", {"runs": [self.run_id],
            "field_a": fields[0] if fields else "", "field_b": fields[1] if len(fields) > 1 else ""})

    def _open_field_3d(self) -> None:
        field_set_id = self._selected_field_set()
        if field_set_id:
            self.context.open_tab("view3d", {"field_set_id": field_set_id})

    def _update_field_actions(self) -> None:
        stage = self.tabs.currentWidget() is self.responses
        self.view_button.setText("三维查看所选矿物" if stage else "三维查看")
        self.analyze_button.setText("分析所选矿物" if stage else "分析此运行")
        for button in (self.view_button, self.analyze_button):
            button.setEnabled(not stage or bool(self.responses.phase))
            button.setToolTip(self.responses.target.text() if stage else "")

    def _open_stage(self, tab: str) -> None:
        try:
            target = self.responses.field_payload(self.context.catalog, self.run_id)
        except (KeyError, IndexError, TypeError, ValueError, OSError) as exc:
            self.responses.target.setText(f"无法打开所选场 · {exc}")
            return
        self.context.open_tab(tab, target)

    def _view_selected(self) -> None:
        if self.tabs.currentWidget() is self.responses:
            self._open_stage("view3d")
        else:
            self._open_field_3d()

    def _analyze(self) -> None:
        if self.tabs.currentWidget() is self.responses:
            self._open_stage("analysis")
            return
        self.context.open_tab("analysis", {"run_id": self.run_id,
                                           "field_set_id": self._selected_field_set()})

    def _open_output(self) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        run = self.context.catalog.get_run(self.run_id)
        if run and run["output_dir"]:
            target = Path(run["output_dir"].split("::")[0])
            if target.is_dir():
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))

    def _project(self, project_id: str) -> str:
        rows = self.context.catalog.query("SELECT title,name FROM projects WHERE id=?",
                                          (project_id,))
        return (rows[0]["title"] or rows[0]["name"]) if rows else "—"

    def _scenario(self, scenario_id: str) -> str:
        if not scenario_id:
            return "—"
        rows = self.context.catalog.query("SELECT title FROM scenarios WHERE id=?",
                                          (scenario_id,))
        return rows[0]["title"] if rows else "—"
