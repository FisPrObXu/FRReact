"""Analysis Studio: dynamic variables, arbitrary fields, saved analysis templates."""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from ..core import analysis as analysis_engine
from ..core.object_model import AnalysisPlan, stable_id, utc_now

OPERATIONS = [
    ("全岩统计", "whole"),
    ("分布统计（直方图）", "whole"),
    ("分区统计", "region"),
    ("单格点分析", "point"),
    ("时间序列", "series"),
    ("空间差值（两运行）", "compare"),
    ("情景时间序列对比（两运行）", "series_compare"),
    ("变量相关性", "correlation"),
    ("多变量交叉图", "cross"),
    ("矿物预算", "mineral"),
    ("元素收支", "element"),
    ("任意剖切热图", "slice"),
    ("沿程分布（轴向平均）", "profile"),
    ("反应前缘（阈值定位）", "front"),
    ("孔隙率—渗透率演化", "poro_perm"),
]


class AnalysisStudio(QWidget):
    def __init__(self, context, parent: QWidget | None = None):
        super().__init__(parent)
        self.context = context
        self._result = None
        self._compare_runs: list[str] = []
        self._build()
        context.catalogChanged.connect(self._refresh_sources)
        context.runActivated.connect(lambda _: self._refresh_sources())
        self._refresh_sources()

    # -------------------------------------------------------------------- UI
    def _build(self) -> None:
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(6)

        header = QHBoxLayout()
        title = QLabel("Analysis Studio · 通用结果分析")
        title.setStyleSheet("font-size:16px; font-weight:600;")
        header.addWidget(title)
        header.addStretch(1)
        self.template_combo = QComboBox()
        self.template_combo.setMinimumWidth(180)
        self.template_combo.addItem("分析模板…", "")
        header.addWidget(self.template_combo)
        self.load_template_button = QPushButton("载入模板")
        self.save_template_button = QPushButton("保存为模板")
        self.save_plan_button = QPushButton("保存分析方案…")
        self.load_plan_button = QPushButton("载入分析方案…")
        header.addWidget(self.load_template_button)
        header.addWidget(self.save_template_button)
        header.addWidget(self.save_plan_button)
        header.addWidget(self.load_plan_button)
        layout.addLayout(header)

        splitter = QSplitter(Qt.Horizontal)

        controls_scroll = QWidget()
        controls = QVBoxLayout(controls_scroll)
        controls.setContentsMargins(0, 0, 6, 0)

        source_box = QGroupBox("数据源")
        form = QFormLayout(source_box)
        self.project_combo = QComboBox()
        self.run_combo = QComboBox()
        self.field_combo = QComboBox()
        self.run2_combo = QComboBox()
        self.field2_combo = QComboBox()
        form.addRow("项目", self.project_combo)
        form.addRow("运行", self.run_combo)
        form.addRow("场数据", self.field_combo)
        form.addRow("对比运行", self.run2_combo)
        form.addRow("对比场数据", self.field2_combo)
        controls.addWidget(source_box)

        operation_box = QGroupBox("分析方式")
        op_form = QFormLayout(operation_box)
        self.operation_combo = QComboBox()
        from .language import variable_label
        for label, value in OPERATIONS:
            variable_label(self.operation_combo,label,value)
        self.variable_combo = QComboBox()
        self.variable2_combo = QComboBox()
        self.color_combo = QComboBox()
        self.axis_combo = QComboBox()
        for label, value in (("X 轴", "x"), ("Y 轴", "y"), ("Z 轴", "z")):
            variable_label(self.axis_combo,label,value)
        self.slice_index = QSpinBox()
        self.slice_index.setRange(0, 999)
        self.slice_index.setValue(12)
        self.roi_i0 = QSpinBox(); self.roi_i1 = QSpinBox()
        self.roi_j0 = QSpinBox(); self.roi_j1 = QSpinBox()
        self.roi_k0 = QSpinBox(); self.roi_k1 = QSpinBox()
        for box in (self.roi_i0, self.roi_i1, self.roi_j0, self.roi_j1,
                    self.roi_k0, self.roi_k1):
            box.setRange(0, 9999)
        self.roi_i1.setValue(12); self.roi_j1.setValue(12); self.roi_k1.setValue(12)
        self.point_i = QSpinBox(); self.point_j = QSpinBox(); self.point_k = QSpinBox()
        for box in (self.point_i, self.point_j, self.point_k):
            box.setRange(0, 9999)
            box.setValue(12)
        op_form.addRow("方式", self.operation_combo)
        op_form.addRow("变量", self.variable_combo)
        self.variable_meta = QLabel("")
        self.variable_meta.setWordWrap(True)
        self.variable_meta.setStyleSheet("color:#4a5568; font-size:11px;")
        op_form.addRow("变量登记信息", self.variable_meta)
        op_form.addRow("变量 2（相关/交叉 Y）", self.variable2_combo)
        op_form.addRow("着色变量（交叉图）", self.color_combo)
        op_form.addRow("剖切轴", self.axis_combo)
        op_form.addRow("剖切索引", self.slice_index)
        op_form.addRow("ROI i", self._pair(self.roi_i0, self.roi_i1))
        op_form.addRow("ROI j", self._pair(self.roi_j0, self.roi_j1))
        op_form.addRow("ROI k", self._pair(self.roi_k0, self.roi_k1))
        op_form.addRow("格点 i", self.point_i)
        op_form.addRow("格点 j", self.point_j)
        op_form.addRow("格点 k", self.point_k)
        controls.addWidget(operation_box)

        self.run_button = QPushButton("执行分析")
        self.run_button.setStyleSheet(
            "QPushButton{background:#2b6cb0;color:white;padding:6px;border-radius:4px;}"
            "QPushButton:hover{background:#2c5282;}")
        controls.addWidget(self.run_button)
        self.export_csv_button = QPushButton("导出 CSV")
        self.export_png_button = QPushButton("导出 PNG")
        self.export_json_button = QPushButton("导出 JSON")
        self.export_vti_button = QPushButton("导出 VTI（当前变量）")
        controls.addWidget(self.export_csv_button)
        controls.addWidget(self.export_png_button)
        controls.addWidget(self.export_json_button)
        controls.addWidget(self.export_vti_button)
        self.provenance = QLabel("")
        self.provenance.setWordWrap(True)
        self.provenance.setStyleSheet("color:#718096; font-size:11px;")
        controls.addWidget(self.provenance)
        controls.addStretch(1)
        splitter.addWidget(controls_scroll)

        result_widget = QWidget()
        result_layout = QVBoxLayout(result_widget)
        result_layout.setContentsMargins(0, 0, 0, 0)
        self.figure = FigureCanvasQTAgg(analysis_engine.build_figure(
            analysis_engine.AnalysisResult(kind="stats", title="尚未执行分析",
                                           summary={})))
        result_layout.addWidget(self.figure, 3)
        self.result_layout = result_layout
        self.summary_table = QTableWidget(0, 2)
        self.summary_table.setHorizontalHeaderLabels(["指标", "数值"])
        self.summary_table.horizontalHeader().setStretchLastSection(True)
        self.summary_table.verticalHeader().setVisible(False)
        self.summary_table.setMaximumHeight(170)
        result_layout.addWidget(self.summary_table, 1)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        self.note.setStyleSheet("color:#4a5568;")
        result_layout.addWidget(self.note)
        splitter.addWidget(result_widget)
        splitter.setSizes([360, 760])
        layout.addWidget(splitter, 1)

        # wiring
        self.project_combo.currentIndexChanged.connect(self._project_changed)
        self.run_combo.currentIndexChanged.connect(self._run_changed)
        self.field_combo.currentIndexChanged.connect(self._field_changed)
        self.run2_combo.currentIndexChanged.connect(self._run2_changed)
        self.operation_combo.currentIndexChanged.connect(self._operation_changed)
        self.variable_combo.currentIndexChanged.connect(self._update_variable_meta)
        self.field_combo.currentIndexChanged.connect(self._update_variable_meta)
        self.run_button.clicked.connect(self.execute)
        self.export_csv_button.clicked.connect(self._export_csv)
        self.export_png_button.clicked.connect(self._export_png)
        self.export_json_button.clicked.connect(self._export_json)
        self.export_vti_button.clicked.connect(self._export_vti)
        self.save_template_button.clicked.connect(self._save_template)
        self.load_template_button.clicked.connect(self._load_template)
        self.save_plan_button.clicked.connect(self._save_analysis_plan)
        self.load_plan_button.clicked.connect(self._load_analysis_plan)
        self._reload_templates()
        self._operation_changed()

    def _pair(self, first: QSpinBox, second: QSpinBox) -> QWidget:
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(first)
        layout.addWidget(QLabel("–"))
        layout.addWidget(second)
        return container

    # ------------------------------------------------------------------ data
    def _refresh_sources(self) -> None:
        current_project = self.project_combo.currentData()
        selections = [(combo,combo.currentData()) for combo in
                      (self.run_combo,self.run2_combo,self.field_combo,self.field2_combo,
                       self.variable_combo,self.variable2_combo,self.color_combo)]
        self.project_combo.blockSignals(True)
        self.project_combo.clear()
        for row in self.context.catalog.list_projects():
            self.project_combo.addItem(row["title"] or row["name"], row["id"])
        if current_project:
            index = self.project_combo.findData(current_project)
            if index >= 0:
                self.project_combo.setCurrentIndex(index)
        self.project_combo.blockSignals(False)
        self._project_changed()
        if current_project and self.project_combo.currentData()==current_project:
            for combo, value in selections:
                if value:
                    combo.setCurrentIndex(combo.findData(value))

    def open_source(self, run_id: str, field_id: str | None, variable: str | None) -> None:
        """Select the whole hierarchy, even when a different project is open."""
        run = self.context.catalog.get_run(run_id)
        if not run:
            raise ValueError("未找到所选运行，请刷新结果")
        if field_id:
            field = self.context.catalog.get_field_set(field_id)
            if not field or field["run_id"] != run_id:
                raise ValueError("场数据与选中的运行不符")
        self._refresh_sources()
        def select(combo, value, kind):
            index = combo.findData(value)
            combo.setCurrentIndex(index)
            if index < 0:
                raise ValueError(f"未找到所选{kind}，请刷新结果")
        select(self.project_combo, run["project_id"], "项目")
        select(self.run_combo, run_id, "运行")
        if field_id:
            select(self.field_combo, field_id, "场数据")
        if variable:
            select(self.variable_combo, variable, "变量")
            select(self.operation_combo, "whole", "全岩统计")
            self.execute()

    def _update_variable_meta(self) -> None:
        field_id = str(self.field_combo.currentData() or "")
        key = str(self.variable_combo.currentData() or "")
        if not hasattr(self, "variable_meta"):
            return
        if not field_id or not key:
            self.variable_meta.setText("")
            return
        rows = self.context.catalog.query(
            "SELECT v.*, f.time_s, f.format, f.path FROM variables v"
            " JOIN field_sets f ON f.id=v.field_set_id"
            " WHERE v.field_set_id=? AND v.key=? LIMIT 1", (field_id, key))
        if not rows:
            self.variable_meta.setText("变量登记信息：未找到")
            return
        row = rows[0]
        try:
            shape = json.loads(row["shape_json"] or "null") or []
        except ValueError:
            shape = []
        time_s = row["time_s"]
        time_text = ("静态/未标注" if time_s is None
                     else f"{float(time_s) / 31557600:.2f} yr")
        source = str(row["path"] or "").split("::")[-1].split("/")[-1]
        text = (f"单位：{row['unit'] or '—'} · 类型：{row['dtype'] or '—'} / "
                f"{row['domain'] or '—'} · 原生网格："
                f"{' × '.join(str(v) for v in shape) if shape else '—'} · "
                f"原生/派生：{'原生' if row['native'] else '派生'} · "
                f"时间：{time_text} · 来源：{source or '—'}"
                f"{'' if row['comparable'] else ' · 不支持跨运行比较'}")
        self.variable_meta.setText(text)
        self.variable_meta.setToolTip(str(row["path"] or ""))

    def _project_changed(self) -> None:
        project_id = self.project_combo.currentData()
        self.run_combo.blockSignals(True)
        self.run_combo.clear()
        self.run2_combo.blockSignals(True)
        self.run2_combo.clear()
        for row in self.context.catalog.list_runs(project_id=project_id or None, limit=300):
            label = row["title"] or row["name"]
            self.run_combo.addItem(label, row["id"])
            self.run2_combo.addItem(label, row["id"])
        self.run_combo.blockSignals(False)
        self.run2_combo.blockSignals(False)
        if self._compare_runs:
            index = self.run_combo.findData(self._compare_runs[0])
            if index >= 0:
                self.run_combo.setCurrentIndex(index)
            index = self.run2_combo.findData(self._compare_runs[-1])
            if index >= 0:
                self.run2_combo.setCurrentIndex(index)
        self._run_changed()
        self._run2_changed()

    def _run_changed(self) -> None:
        run_id = self.run_combo.currentData()
        self.field_combo.blockSignals(True)
        self.field_combo.clear()
        for row in self.context.catalog.field_sets(str(run_id or "")):
            self.field_combo.addItem(
                f"{row['stage'] or row['name']} · {str(row['format']).upper()}", row["id"])
        self.field_combo.blockSignals(False)
        self._field_changed()

    def _run2_changed(self) -> None:
        run_id = self.run2_combo.currentData()
        self.field2_combo.blockSignals(True)
        self.field2_combo.clear()
        for row in self.context.catalog.field_sets(str(run_id or "")):
            self.field2_combo.addItem(
                f"{row['stage'] or row['name']} · {str(row['format']).upper()}", row["id"])
        self.field2_combo.blockSignals(False)

    def _field_changed(self) -> None:
        field_set_id = self.field_combo.currentData()
        if not field_set_id:
            self.variable_combo.clear()
            self.variable2_combo.clear()
            return
        rows = analysis_engine.variable_rows(self.context.catalog, str(field_set_id))
        self.variable_combo.blockSignals(True)
        self.variable2_combo.blockSignals(True)
        self.color_combo.blockSignals(True)
        self.variable_combo.clear()
        self.variable2_combo.clear()
        self.color_combo.clear()
        for row in rows:
            label = f"{row['title'] or row['key']}"
            if row["unit"]:
                label += f" [{row['unit']}]"
            if not row["native"]:
                label += " · 派生"
            from .language import variable_label
            for combo in (self.variable_combo,self.variable2_combo,self.color_combo):
                variable_label(combo,label,row["key"])
        self.variable_combo.blockSignals(False)
        self.variable2_combo.blockSignals(False)
        self.color_combo.blockSignals(False)
        preferred = None
        for candidate in ("pH", "pressure_Pa", "porosity"):
            index = self.variable_combo.findData(candidate)
            if index >= 0:
                preferred = index
                break
        if preferred is not None:
            self.variable_combo.setCurrentIndex(preferred)
        if self.variable2_combo.count() > 1:
            self.variable2_combo.setCurrentIndex(1)
        if self.color_combo.count() > 2:
            self.color_combo.setCurrentIndex(2)
        self._update_variable_meta()
        shape = json.loads((self.context.catalog.get_field_set(str(field_set_id)) or {})["shape_json"] or "null")
        if shape:
            for axis, box in enumerate(((self.roi_i1, self.point_i), (self.roi_j1, self.point_j),
                                        (self.roi_k1, self.point_k))):
                for widget in box:
                    widget.setMaximum(shape[axis] - 1)
                    widget.setValue(shape[axis] // 2)
            self.slice_index.setMaximum(max(shape) - 1)
            self.slice_index.setValue(shape[2] // 2)

    def _operation_changed(self) -> None:
        op = self.operation_combo.currentData()

        def enable(widget, on: bool) -> None:
            widget.setEnabled(on)
            widget.setVisible(on)

        enable(self.run2_combo, op in ("compare", "series_compare"))
        enable(self.field2_combo, op == "compare")
        enable(self.field_combo, op not in ("compare",))
        enable(self.axis_combo, op in ("slice", "profile", "front"))
        enable(self.slice_index, op == "slice")
        for widget in (self.roi_i0, self.roi_i1, self.roi_j0, self.roi_j1,
                       self.roi_k0, self.roi_k1):
            enable(widget, op == "region")
        for widget in (self.point_i, self.point_j, self.point_k):
            enable(widget, op == "point")
        enable(self.variable2_combo, op in ("correlation", "cross"))
        enable(self.color_combo, op == "cross")
        enable(self.field_combo, op not in ("compare",))
        enable(self.variable_combo, op not in ("mineral", "element", "poro_perm"))

    # --------------------------------------------------------------- execution
    def execute(self) -> None:
        if not self.context.catalog.summaries()["runs"]:
            QMessageBox.information(self, "尚无数据", "请先在“数据”菜单中扫描既有科研项目。")
            return
        op = self.operation_combo.currentData()
        try:
            result = self._run_operation(op)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "分析失败", str(exc))
            return
        self._result = result
        self._show_result(result)

    def _run_operation(self, op: str):
        engine = analysis_engine
        catalog = self.context.catalog
        field = str(self.field_combo.currentData() or "")
        variable = str(self.variable_combo.currentData() or "")
        if op == "whole":
            return engine.whole_rock(catalog, field, variable)
        if op == "region":
            return engine.region_stats(catalog, field, variable, {
                "i0": self.roi_i0.value(), "i1": self.roi_i1.value() + 1,
                "j0": self.roi_j0.value(), "j1": self.roi_j1.value() + 1,
                "k0": self.roi_k0.value(), "k1": self.roi_k1.value() + 1})
        if op == "point":
            return engine.point_probe(catalog, field, variable,
                                      self.point_i.value(), self.point_j.value(),
                                      self.point_k.value())
        if op == "series":
            run_id = str(self.run_combo.currentData() or "")
            fields = self._scenario_fields(run_id)
            if not fields:
                raise ValueError("该运行/情景没有场数据，无法建立时间序列")
            return engine.time_series(catalog, fields, variable)
        if op == "compare":
            field_b = str(self.field2_combo.currentData() or "")
            if not field or not field_b:
                raise ValueError("请选择两条运行的场数据")
            return engine.compare(catalog, field, field_b, variable)
        if op == "series_compare":
            run_a = str(self.run_combo.currentData() or "")
            run_b = str(self.run2_combo.currentData() or "")
            fields_a = self._scenario_fields(run_a)
            fields_b = self._scenario_fields(run_b)
            if not fields_a or not fields_b:
                raise ValueError("两条运行/情景都需要 VTI 场数据才能做时间序列对比")
            return engine.compare_series(catalog, fields_a, fields_b, variable)
        if op == "correlation":
            return engine.correlation(catalog, field, variable,
                                      str(self.variable2_combo.currentData() or ""))
        if op == "cross":
            return engine.cross_plot(catalog, field, variable,
                                     str(self.variable2_combo.currentData() or ""),
                                     str(self.color_combo.currentData() or ""))
        if op == "mineral":
            return engine.mineral_budget(catalog, field)
        if op == "element":
            return engine.element_budget(catalog, field)
        if op == "slice":
            return engine.slice_map(catalog, field, variable,
                                    str(self.axis_combo.currentData()),
                                    self.slice_index.value())
        if op == "profile":
            return engine.profile(catalog, field, variable,
                                  str(self.axis_combo.currentData()))
        if op == "front":
            return engine.reaction_front(catalog, field, variable,
                                         str(self.axis_combo.currentData()))
        if op == "poro_perm":
            return engine.porosity_permeability(catalog, field)
        raise ValueError(f"未知分析方式 {op}")

    def _scenario_fields(self, run_id: str) -> list[str]:
        """Use the whole scientific scenario when it spans multiple snapshot runs.

        Imported 55R milestones are one Run per time node sharing a scenario
        (branch).  A time series must therefore gather all VTI field sets of that
        scenario, not just the selected snapshot.
        """
        catalog = self.context.catalog
        if not run_id:
            return []
        run = catalog.get_run(run_id)
        scenario_id = str(run["scenario_id"]) if run and run["scenario_id"] else ""
        if scenario_id:
            rows = catalog.query(
                "SELECT f.id, f.time_s FROM field_sets f JOIN runs r ON r.id=f.run_id"
                " WHERE r.scenario_id=? AND f.format='vti' AND f.time_s IS NOT NULL"
                " ORDER BY f.time_s, f.stage", (scenario_id,))
            deduped: list[str] = []
            seen_times: set[float] = set()
            for row in rows:
                key = round(float(row["time_s"]), 1)
                if key in seen_times:
                    continue
                seen_times.add(key)
                deduped.append(str(row["id"]))
            if len(deduped) > 1:
                return deduped
        return [str(row["id"]) for row in catalog.field_sets(run_id)
                if str(row["format"]) == "vti"]

    def _show_result(self, result) -> None:
        figure = analysis_engine.build_figure(result)
        canvas = self.figure
        # A replaced figure keeps its construction figsize, while the canvas
        # widget has a different size; without this the uncovered strip is
        # painted with stale pixels.  Match the figure to the widget first.
        dpi = float(figure.dpi)
        width = max(360, canvas.width())
        height = max(260, canvas.height())
        figure.set_size_inches(width / dpi, height / dpi, forward=False)
        canvas.figure = figure
        figure.set_canvas(canvas)
        canvas.draw()
        canvas.updateGeometry()
        canvas.repaint()
        self.summary_table.setRowCount(0)
        for key, value in result.summary.items():
            row = self.summary_table.rowCount()
            self.summary_table.insertRow(row)
            self.summary_table.setItem(row, 0, QTableWidgetItem(str(key)))
            self.summary_table.setItem(row, 1, QTableWidgetItem(
                f"{value:.6g}" if isinstance(value, float) else str(value)))
        if result.table:
            for entry in result.table[:200]:
                row = self.summary_table.rowCount()
                self.summary_table.insertRow(row)
                self.summary_table.setItem(row, 0, QTableWidgetItem(
                    " · ".join(str(value) for value in list(entry.values())[:-1])))
                last = list(entry.values())[-1]
                self.summary_table.setItem(row, 1, QTableWidgetItem(
                    f"{last:.6g}" if isinstance(last, float) else str(last)))
        self.provenance.setText("来源：" + "；".join(result.provenance))
        self.note.setText(result.note)

    # ---------------------------------------------------------------- exports
    def _export_csv(self) -> None:
        if not self._result:
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出分析数据", str(Path.home() / "analysis.csv"),
                                              "CSV (*.csv)")
        if path:
            analysis_engine.export_csv(self._result, path)
            self.context.notify(f"已导出：{path}")

    def _export_png(self) -> None:
        if not self._result:
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出图件", str(Path.home() / "analysis.png"),
                                              "PNG (*.png)")
        if path:
            self.figure.figure.savefig(path, dpi=200)
            self.context.notify(f"已导出图件：{path}")

    def _export_json(self) -> None:
        if not self._result:
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出分析 JSON",
                                              str(Path.home() / "analysis.json"),
                                              "JSON (*.json)")
        if path:
            analysis_engine.export_json(self._result, path)
            self.context.notify(f"已导出分析数据：{path}")

    def _export_vti(self) -> None:
        field = str(self.field_combo.currentData() or "")
        variable = str(self.variable_combo.currentData() or "")
        if not field or not variable:
            QMessageBox.information(self, "导出 VTI", "请先选择场数据与变量。")
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出当前变量 VTI",
                                              str(Path.home() / "field.vti"),
                                              "VTI (*.vti)")
        if not path:
            return
        try:
            analysis_engine.export_vti(self.context.catalog, field, variable, path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "导出失败", str(exc))
            return
        self.context.notify(f"已导出 VTI：{path}")

    # --------------------------------------------------------------- templates
    def _reload_templates(self) -> None:
        self.template_combo.blockSignals(True)
        current = self.template_combo.currentData()
        self.template_combo.clear()
        self.template_combo.addItem("分析模板…", "")
        for row in self.context.catalog.list_templates("analysis"):
            self.template_combo.addItem(row["title"] or row["name"], row["id"])
        if current:
            index = self.template_combo.findData(current)
            if index >= 0:
                self.template_combo.setCurrentIndex(index)
        self.template_combo.blockSignals(False)

    def _template_payload(self) -> dict:
        return {
            "operation": self.operation_combo.currentData(),
            "variable": self.variable_combo.currentData(),
            "variable2": self.variable2_combo.currentData(),
            "color": self.color_combo.currentData(),
            "axis": self.axis_combo.currentData(),
            "slice_index": self.slice_index.value(),
            "roi": [self.roi_i0.value(), self.roi_i1.value(),
                    self.roi_j0.value(), self.roi_j1.value(),
                    self.roi_k0.value(), self.roi_k1.value()],
        }

    def _plan_payload(self) -> dict:
        payload = self._template_payload()
        payload.update({
            "project_id": self.project_combo.currentData(),
            "run_id": self.run_combo.currentData(),
            "field_set_id": self.field_combo.currentData(),
            "run2_id": self.run2_combo.currentData(),
            "field2_id": self.field2_combo.currentData(),
        })
        return payload

    def _save_analysis_plan(self) -> None:
        from PySide6.QtWidgets import QInputDialog

        name, ok = QInputDialog.getText(self, "保存分析方案", "方案名称：")
        if not ok or not name.strip():
            return
        payload = self._plan_payload()
        plan = AnalysisPlan(
            id=stable_id("ana", str(payload.get("project_id") or ""), name.strip()),
            project_id=str(payload.get("project_id") or ""),
            name=name.strip(), title=name.strip(), spec=payload)
        self.context.catalog.save_analysis(plan)
        self.context.catalog.audit("save_analysis_plan", "analysis", plan.id,
                                   {"name": name.strip()})
        self.context.notify(f"已保存分析方案：{name}")
        self.context.changed()

    def _load_analysis_plan(self) -> None:
        from PySide6.QtWidgets import QInputDialog

        project_id = self.project_combo.currentData()
        rows = self.context.catalog.list_analyses(str(project_id) if project_id else None)
        if not rows:
            QMessageBox.information(self, "无分析方案", "当前项目尚未保存分析方案。")
            return
        labels = [row["title"] or row["name"] for row in rows]
        choice, ok = QInputDialog.getItem(self, "载入分析方案", "方案：", labels, 0, False)
        if not ok:
            return
        row = rows[labels.index(choice)]
        payload = json.loads(row["spec_json"] or "{}")
        if payload.get("project_id"):
            index = self.project_combo.findData(payload["project_id"])
            if index >= 0:
                self.project_combo.setCurrentIndex(index)
        if payload.get("run_id"):
            index = self.run_combo.findData(payload["run_id"])
            if index >= 0:
                self.run_combo.setCurrentIndex(index)
                self._run_changed()
        if payload.get("field_set_id"):
            index = self.field_combo.findData(payload["field_set_id"])
            if index >= 0:
                self.field_combo.setCurrentIndex(index)
                self._field_changed()
        index = self.operation_combo.findData(payload.get("operation"))
        if index >= 0:
            self.operation_combo.setCurrentIndex(index)
        for combo, key in ((self.variable_combo, "variable"),
                           (self.variable2_combo, "variable2"),
                           (self.color_combo, "color")):
            index = combo.findData(payload.get(key))
            if index >= 0:
                combo.setCurrentIndex(index)
        index = self.axis_combo.findData(payload.get("axis"))
        if index >= 0:
            self.axis_combo.setCurrentIndex(index)
        self.slice_index.setValue(int(payload.get("slice_index") or 0))
        roi = payload.get("roi") or []
        if len(roi) == 6:
            self.roi_i0.setValue(roi[0]); self.roi_i1.setValue(roi[1])
            self.roi_j0.setValue(roi[2]); self.roi_j1.setValue(roi[3])
            self.roi_k0.setValue(roi[4]); self.roi_k1.setValue(roi[5])
        self.context.notify(f"已载入分析方案：{choice}")

    def _save_template(self) -> None:
        from PySide6.QtWidgets import QInputDialog

        name, ok = QInputDialog.getText(self, "保存分析模板", "模板名称：")
        if not ok or not name.strip():
            return
        self.context.catalog.save_template("analysis", name.strip(), self._template_payload(),
                                           title=name.strip())
        self._reload_templates()
        self.context.notify(f"已保存分析模板：{name}")

    def _load_template(self) -> None:
        template_id = self.template_combo.currentData()
        if not template_id:
            return
        rows = self.context.catalog.query("SELECT * FROM templates WHERE id=?", (template_id,))
        if not rows:
            return
        payload = json.loads(rows[0]["payload_json"] or "{}")
        index = self.operation_combo.findData(payload.get("operation"))
        if index >= 0:
            self.operation_combo.setCurrentIndex(index)
        for combo, key in ((self.variable_combo, "variable"),
                           (self.variable2_combo, "variable2"),
                           (self.color_combo, "color")):
            index = combo.findData(payload.get(key))
            if index >= 0:
                combo.setCurrentIndex(index)
        index = self.axis_combo.findData(payload.get("axis"))
        if index >= 0:
            self.axis_combo.setCurrentIndex(index)
        self.slice_index.setValue(int(payload.get("slice_index") or 0))
        roi = payload.get("roi") or []
        if len(roi) == 6:
            self.roi_i0.setValue(roi[0]); self.roi_i1.setValue(roi[1])
            self.roi_j0.setValue(roi[2]); self.roi_j1.setValue(roi[3])
            self.roi_k0.setValue(roi[4]); self.roi_k1.setValue(roi[5])

    def set_compare(self, run_ids: list[str]) -> None:
        self._compare_runs = run_ids
        index = self.operation_combo.findData("compare")
        if index >= 0:
            self.operation_combo.setCurrentIndex(index)
        if run_ids:
            index = self.run_combo.findData(run_ids[0])
            if index >= 0:
                self.run_combo.setCurrentIndex(index)
            self._run_changed()
            index = self.run2_combo.findData(run_ids[1])
            if index >= 0:
                self.run2_combo.setCurrentIndex(index)
                self._run2_changed()
        self._compare_runs = []
