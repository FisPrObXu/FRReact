"""Field-oriented dialog for explicit independent-draft to CT grid mapping."""
from __future__ import annotations

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import uuid

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
    QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
    QPlainTextEdit, QPushButton, QSpinBox, QTabWidget, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from ..core import gem_ct_mapping as mapping
from ..core import gem_system_library as system_library


def _num(text):
    text = str(text).strip()
    try:
        return float(text)
    except ValueError:
        return text


def _cells_text(cells):
    return "; ".join("%d,%d,%d" % tuple(c) for c in cells or [])


def _parse_cells_text(text):
    text = str(text).strip()
    if not text:
        return []
    out = []
    for chunk in text.replace("；", ";").split(";"):
        piece = chunk.strip().strip("[]()")
        if not piece:
            continue
        parts = [p.strip() for p in piece.replace("，", ",").split(",")]
        if len(parts) != 3:
            return text  # keep invalid text so core emits a localized issue
        try:
            out.append([int(p) for p in parts])
        except ValueError:
            return text
    return out


def _parse_labels_text(text):
    text = str(text).strip()
    if not text:
        return []
    return [part.strip() for part in
            text.replace("，", ",").replace(";", ",").replace("；", ",").split(",")
            if part.strip()]


class GemCtMappingDialog(QDialog):
    def __init__(self, project_id, parent=None, *, project_root=None,
                 system_root=None, work_root=None, config=None):
        super().__init__(parent)
        self.project_id = project_id
        self.project_root = project_root
        self.system_root = system_root
        if work_root is not None:
            self.work_root = Path(work_root)
        else:
            override = os.environ.get("FRREACT_THERMO_MAPPING_WORK")
            self.work_root = (Path(override) if override else
                              Path(__file__).resolve().parents[2] / "var/thermo-mapping")
        self.effective = None
        self.load_error = None
        self.last_result = None
        self.last_cell = None
        self._loading = True
        try:
            self.effective = system_library.effective_project(
                project_id, root=project_root, system_root=system_root)
            base_config = mapping.default_config(self.effective)
        except Exception as exc:
            self.load_error = str(exc)
            base_config = mapping.default_config()
        self.config = deepcopy(config) if config is not None else base_config
        self.draft = (self.effective or {}).get("draft") or {}
        self.setWindowTitle("空间耦合映射预检 · 受支持 SUPCRTBL 单液相")
        self.resize(1060, 780)
        self.box = QVBoxLayout(self)
        intro = QLabel(
            "独立化学草稿默认不触发空间检查；仅在下面点选空间耦合后检查"
            "几何、孔喉、入口、材料分区、矿物键/库存/沉淀权限、供液、水域、温压与物性。"
            "修改网格仅改本地映射配置，不改项目化学草稿与公共库。"
            "气相/多相输运保持禁用（独立气相单格不会自动开启多相）。")
        intro.setWordWrap(True)
        self.box.addWidget(intro)
        if self.load_error:
            err = QLabel("无法载入项目有效草稿：" + self.load_error)
            err.setWordWrap(True)
            err.setStyleSheet("color:#a40000;")
            self.box.addWidget(err)
        self.spatial = QCheckBox(
            "点选空间耦合并启用预检（当前仅支持 frreact.gem_supcrtbl_full 单液相子集来源）")
        self.spatial.setChecked(bool(self.config.get("spatial_coupling")))
        self.spatial.toggled.connect(self._toggle_spatial)
        self.box.addWidget(self.spatial)
        self.tabs = QTabWidget()
        self.box.addWidget(self.tabs, 1)
        self._build_tabs()
        self.status = QLabel("尚未运行预检。")
        self.status.setWordWrap(True)
        self.box.addWidget(self.status)
        self.issues = QTableWidget(0, 2)
        self.issues.setHorizontalHeaderLabels(["可修正字段", "问题"])
        self.issues.setMaximumHeight(120)
        self.issues.horizontalHeader().setStretchLastSection(True)
        self.box.addWidget(self.issues)
        self.result_text = QPlainTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setMaximumHeight(150)
        self.result_text.setPlaceholderText("预检结果、逐格输入追踪摘要与单格冷读回读")
        self.box.addWidget(self.result_text)
        row = QHBoxLayout()
        self.cell_combo = QComboBox()
        self.cell_combo.setMinimumWidth(240)
        row.addWidget(QLabel("隔离单格："))
        row.addWidget(self.cell_combo)
        self.run_button = QPushButton("运行预检")
        self.run_button.setAutoDefault(False)
        self.run_button.clicked.connect(self.run_preflight)
        row.addWidget(self.run_button)
        self.cell_button = QPushButton("运行所选格隔离冷读")
        self.cell_button.setAutoDefault(False)
        self.cell_button.setEnabled(False)
        self.cell_button.clicked.connect(self.run_selected_cell)
        row.addWidget(self.cell_button)
        self.export_button = QPushButton("保存映射与证据…")
        self.export_button.setAutoDefault(False)
        self.export_button.clicked.connect(self._save_evidence_dialog)
        row.addWidget(self.export_button)
        row.addStretch()
        row.addWidget(self._button("导入配置…", self._import_dialog))
        row.addWidget(self._button("导出配置…", self._export_dialog))
        close = self._button("关闭", self.reject)
        row.addWidget(close)
        self.box.addLayout(row)
        self._apply_config_to_widgets(self.config)
        self._loading = False
        self._toggle_spatial(self.spatial.isChecked())

    @staticmethod
    def _button(text, slot):
        b = QPushButton(text)
        b.setAutoDefault(False)
        b.clicked.connect(slot)
        return b

    def _build_tabs(self):
        geom = QWidget()
        self.tabs.addTab(geom, "几何、水域、温压与物性")
        g = QVBoxLayout(geom)
        p = QLabel("网格与单位（仅隔离小算例，非五样品/非正式任务）")
        g.addWidget(p)
        grid = QGridLayout()
        self.nx = QSpinBox(); self.nx.setRange(0, 256)
        self.ny = QSpinBox(); self.ny.setRange(0, 256)
        self.nz = QSpinBox(); self.nz.setRange(0, 256)
        self.nx.valueChanged.connect(self._on_grid_changed)
        self.ny.valueChanged.connect(self._on_grid_changed)
        self.nz.valueChanged.connect(self._on_grid_changed)
        for col, (label, widget) in enumerate([("nx", self.nx), ("ny", self.ny),
                                               ("nz", self.nz)]):
            grid.addWidget(QLabel(label), 0, col * 2)
            grid.addWidget(widget, 0, col * 2 + 1)
        self.dx = QLineEdit(); self.dy = QLineEdit(); self.dz = QLineEdit()
        self.length_unit = QLineEdit()
        grid.addWidget(QLabel("dx (长度单位)"), 1, 0)
        grid.addWidget(self.dx, 1, 1)
        grid.addWidget(QLabel("dy"), 1, 2)
        grid.addWidget(self.dy, 1, 3)
        grid.addWidget(QLabel("dz"), 1, 4)
        grid.addWidget(self.dz, 1, 5)
        grid.addWidget(QLabel("长度单位"), 1, 6)
        grid.addWidget(self.length_unit, 1, 7)
        g.addLayout(grid)

        water = QHBoxLayout()
        self.water_enabled = QCheckBox("启用单液相水域")
        self.water_labels = QLineEdit()
        self.water_cells = QLineEdit()
        water.addWidget(self.water_enabled)
        water.addWidget(QLabel("水域材料标签(逗号分隔)"))
        water.addWidget(self.water_labels)
        water.addWidget(QLabel("水域单元 (i,j,k;...)"))
        water.addWidget(self.water_cells, 1)
        g.addLayout(water)

        pore = QGridLayout()
        self.porosity = QDoubleSpinBox(); self.porosity.setRange(0.0, 10.0)
        self.porosity.setDecimals(4); self.porosity.setSingleStep(0.05)
        self.throat = QDoubleSpinBox(); self.throat.setRange(0.0, 10.0)
        self.throat.setDecimals(4); self.throat.setSingleStep(0.02)
        self.perm = QLineEdit()
        self.porosity_unit = QLineEdit(); self.throat_unit = QLineEdit()
        self.perm_unit = QLineEdit()
        pore.addWidget(QLabel("孔隙度"), 0, 0); pore.addWidget(self.porosity, 0, 1)
        pore.addWidget(QLabel("孔隙度单位"), 0, 2); pore.addWidget(self.porosity_unit, 0, 3)
        pore.addWidget(QLabel("孔喉占比"), 0, 4); pore.addWidget(self.throat, 0, 5)
        pore.addWidget(QLabel("孔喉单位"), 0, 6); pore.addWidget(self.throat_unit, 0, 7)
        pore.addWidget(QLabel("渗透率 (m2)"), 1, 0); pore.addWidget(self.perm, 1, 1)
        pore.addWidget(QLabel("渗透率单位"), 1, 2); pore.addWidget(self.perm_unit, 1, 3)
        g.addLayout(pore)

        inlet = QGridLayout()
        self.face = QComboBox(); self.face.addItems(list(mapping.FACES))
        self.flow = QLineEdit(); self.flow_unit = QLineEdit()
        inlet.addWidget(QLabel("入口面"), 0, 0); inlet.addWidget(self.face, 0, 1)
        inlet.addWidget(QLabel("入口流量"), 0, 2); inlet.addWidget(self.flow, 0, 3)
        inlet.addWidget(QLabel("流量单位"), 0, 4); inlet.addWidget(self.flow_unit, 0, 5)
        g.addLayout(inlet)

        thermal = QGridLayout()
        self.temperature = QDoubleSpinBox()
        self.temperature.setRange(-1000.0, 5000.0)
        self.temperature.setDecimals(3)
        self.pressure = QLineEdit()
        self.temp_unit = QLineEdit(); self.press_unit = QLineEdit()
        thermal.addWidget(QLabel("温度"), 0, 0); thermal.addWidget(self.temperature, 0, 1)
        thermal.addWidget(QLabel("温度单位"), 0, 2); thermal.addWidget(self.temp_unit, 0, 3)
        thermal.addWidget(QLabel("绝压"), 0, 4); thermal.addWidget(self.pressure, 0, 5)
        thermal.addWidget(QLabel("压力单位"), 0, 6); thermal.addWidget(self.press_unit, 0, 7)
        g.addLayout(thermal)

        props = QGridLayout()
        self.fluid_density = QLineEdit(); self.fluid_density_unit = QLineEdit()
        self.fluid_viscosity = QLineEdit(); self.fluid_viscosity_unit = QLineEdit()
        self.rock_density = QLineEdit(); self.rock_density_unit = QLineEdit()
        props.addWidget(QLabel("流体密度"), 0, 0); props.addWidget(self.fluid_density, 0, 1)
        props.addWidget(QLabel("单位"), 0, 2); props.addWidget(self.fluid_density_unit, 0, 3)
        props.addWidget(QLabel("流体粘度"), 0, 4); props.addWidget(self.fluid_viscosity, 0, 5)
        props.addWidget(QLabel("单位"), 0, 6); props.addWidget(self.fluid_viscosity_unit, 0, 7)
        props.addWidget(QLabel("岩石密度"), 1, 0); props.addWidget(self.rock_density, 1, 1)
        props.addWidget(QLabel("单位"), 1, 2); props.addWidget(self.rock_density_unit, 1, 3)
        g.addLayout(props)
        hint = QLabel("提示：单格冷读使用独立草稿的水相模型/参数/供液与矿物库存；"
                      "温压必须与项目有效草稿一致，改温压请先在化学草稿/项目覆盖中操作。")
        hint.setWordWrap(True)
        g.addWidget(hint)
        g.addStretch()

        mat_page = QWidget()
        self.tabs.addTab(mat_page, "材料分区与矿物权限")
        m = QVBoxLayout(mat_page)
        self.materials = QTableWidget(0, 3)
        self.materials.setHorizontalHeaderLabels(
            ["材料标签", "类型 (porous/fracture/solid/impermeable)",
             "网格单元 (i,j,k; ...)"])
        self.materials.horizontalHeader().setStretchLastSection(True)
        m.addWidget(self.materials)
        mrow = QHBoxLayout()
        mrow.addWidget(self._button("添加材料", self._add_material))
        mrow.addWidget(self._button("删除选中材料", self._remove_material))
        mrow.addWidget(QLabel("材料变更后点“刷新矿物权限表”。"))
        mrow.addWidget(self._button("刷新矿物权限表", self._refresh_mineral_table))
        mrow.addStretch()
        m.addLayout(mrow)
        self.minerals = QTableWidget(0, 4)
        self.minerals.setHorizontalHeaderLabels(
            ["材料标签", "矿物键", "初始库存 (mol)", "沉淀权限"])
        self.minerals.horizontalHeader().setStretchLastSection(True)
        m.addWidget(self.minerals)
        m.addWidget(QLabel(
            "allowed：平衡溶解+沉淀（需正初始库存）；forbidden：不参与该格，库存须为 0；"
            "dissolve_only 在当前单液相子集编译器明确拒绝。"))

        feed_page = QWidget()
        self.tabs.addTab(feed_page, "供液与组分传递")
        f = QVBoxLayout(feed_page)
        frow = QHBoxLayout()
        self.feed_water = QLineEdit()
        self.feed_unit = QLineEdit()
        frow.addWidget(QLabel("供液水量 (kg)")); frow.addWidget(self.feed_water)
        frow.addWidget(QLabel("浓度单位")); frow.addWidget(self.feed_unit)
        frow.addStretch()
        f.addLayout(frow)
        self.feed_table = QTableWidget(0, 2)
        self.feed_table.setHorizontalHeaderLabels(["物种（须在项目已选水相内）",
                                                   "mol/kgw"])
        self.feed_table.horizontalHeader().setStretchLastSection(True)
        f.addWidget(self.feed_table)
        frow2 = QHBoxLayout()
        frow2.addWidget(self._button("添加供液物种", self._add_feed_row))
        frow2.addWidget(self._button("删除选中供液物种", self._remove_feed_row))
        frow2.addStretch()
        f.addLayout(frow2)
        f.addWidget(QLabel(
            "供液物种与矿物键必须来自项目有效草稿已选清单；逐格输入追踪会记录"
            "项目选择、有效内容键、配方摘要与原生回读。"))

    def _draft_species(self):
        return [name for name in self.draft.get("aqueous_species") or []
                if name != "H2O(aq)"]

    def _draft_minerals(self):
        return list(self.draft.get("minerals") or [])

    def _apply_config_to_widgets(self, config):
        old = self._loading
        self._loading = True
        try:
            cfg = config if isinstance(config, dict) else {}
            grid = cfg.get("grid") or {}
            for spin, key in ((self.nx, "nx"), (self.ny, "ny"), (self.nz, "nz")):
                spin.setValue(int(grid.get(key)) if isinstance(grid.get(key), int)
                              else 0)
            self.dx.setText(str(grid.get("dx_m", "")))
            self.dy.setText(str(grid.get("dy_m", "")))
            self.dz.setText(str(grid.get("dz_m", "")))
            self.length_unit.setText(str(grid.get("length_unit", "")))
            water = cfg.get("water_domain") or {}
            self.water_enabled.setChecked(water.get("enabled") is True)
            self.water_labels.setText(",".join(water.get("material_labels") or []))
            self.water_cells.setText(_cells_text(water.get("cells") or []))
            pore = cfg.get("pore_throat") or {}
            def _spin(widget, value, default=0.0):
                try:
                    widget.setValue(float(value))
                except (TypeError, ValueError):
                    widget.setValue(default)
            _spin(self.porosity, pore.get("porosity"))
            _spin(self.throat, pore.get("throat_fraction"))
            self.perm.setText(str(pore.get("permeability_m2", "")))
            self.porosity_unit.setText(str(pore.get("porosity_unit", "")))
            self.throat_unit.setText(str(pore.get("throat_unit", "")))
            self.perm_unit.setText(str(pore.get("permeability_unit", "")))
            inlet = cfg.get("inlet") or {}
            face = inlet.get("face")
            if face not in mapping.FACES and face is not None:
                self.face.addItem(str(face))
            if face is not None:
                self.face.setCurrentText(str(face))
            self.flow.setText(str(inlet.get("flow_m3_s", "")))
            self.flow_unit.setText(str(inlet.get("flow_unit", "")))
            thermal = cfg.get("thermal") or {}
            try:
                self.temperature.setValue(float(thermal.get("temperature_C")))
            except (TypeError, ValueError):
                self.temperature.setValue(0.0)
            self.pressure.setText(str(thermal.get("pressure_Pa", "")))
            self.temp_unit.setText(str(thermal.get("temperature_unit", "")))
            self.press_unit.setText(str(thermal.get("pressure_unit", "")))
            props = cfg.get("properties") or {}
            self.fluid_density.setText(str(props.get("fluid_density_kg_m3", "")))
            self.fluid_density_unit.setText(str(props.get("fluid_density_unit", "")))
            self.fluid_viscosity.setText(str(props.get("fluid_viscosity_Pa_s", "")))
            self.fluid_viscosity_unit.setText(str(props.get("fluid_viscosity_unit", "")))
            self.rock_density.setText(str(props.get("rock_density_kg_m3", "")))
            self.rock_density_unit.setText(str(props.get("rock_density_unit", "")))
            # Materials and mineral keys
            self.materials.setRowCount(0)
            for mat in cfg.get("materials") or []:
                if not isinstance(mat, dict):
                    continue
                row = self.materials.rowCount()
                self.materials.insertRow(row)
                self.materials.setItem(row, 0, QTableWidgetItem(str(mat.get("label", ""))))
                self.materials.setItem(row, 1, QTableWidgetItem(str(mat.get("kind", ""))))
                self.materials.setItem(row, 2, QTableWidgetItem(
                    _cells_text(mat.get("cells") or [])))
            self._mineral_values = {}
            for mat in cfg.get("materials") or []:
                if not isinstance(mat, dict):
                    continue
                label = str(mat.get("label", ""))
                for key, val in (mat.get("mineral_keys") or {}).items():
                    if isinstance(val, dict):
                        self._mineral_values[(label, str(key))] = (
                            val.get("inventory_mol", ""),
                            val.get("precipitation", "allowed"))
                    else:
                        self._mineral_values[(label, str(key))] = (val, "allowed")
            self._rebuild_mineral_table(self._mineral_values)
            feed = cfg.get("feed") or {}
            self.feed_water.setText(str(feed.get("water_kg", "")))
            self.feed_unit.setText(str(feed.get("unit", "")))
            self.feed_table.setRowCount(0)
            for item in feed.get("solution") or []:
                if not isinstance(item, dict):
                    continue
                row = self.feed_table.rowCount()
                self.feed_table.insertRow(row)
                combo = QComboBox()
                options = self._draft_species()
                species = str(item.get("species", ""))
                if species not in options:
                    options = options + [species]
                combo.addItems([o for o in options if o])
                combo.setCurrentText(species)
                self.feed_table.setCellWidget(row, 0, combo)
                self.feed_table.setItem(row, 1, QTableWidgetItem(
                    str(item.get("mol_per_kgw", ""))))
        finally:
            self._loading = old

    def _rebuild_mineral_table(self, values):
        old = self._loading
        self._loading = True
        try:
            self.minerals.setRowCount(0)
            labels = [self.materials.item(r, 0).text().strip()
                      for r in range(self.materials.rowCount())]
            known_keys = self._draft_minerals()
            for label in labels:
                keys = list(known_keys)
                for (mat_label, key) in values:
                    if mat_label == label and key not in keys:
                        keys.append(key)
                for key in keys:
                    inv, precip = values.get((label, key), (0.01, "allowed"))
                    row = self.minerals.rowCount()
                    self.minerals.insertRow(row)
                    self.minerals.setItem(row, 0, QTableWidgetItem(label))
                    self.minerals.setItem(row, 1, QTableWidgetItem(key))
                    self.minerals.setItem(row, 2, QTableWidgetItem(str(inv)))
                    combo = QComboBox()
                    options = ["allowed", "forbidden", "dissolve_only"]
                    if str(precip) not in options:
                        options.append(str(precip))
                    combo.addItems(options)
                    combo.setCurrentText(str(precip))
                    self.minerals.setCellWidget(row, 3, combo)
        finally:
            self._loading = old

    def _read_material_rows(self):
        rows = []
        for r in range(self.materials.rowCount()):
            def text(col):
                item = self.materials.item(r, col)
                return item.text().strip() if item else ""
            label = text(0)
            rows.append({"label": label, "kind": text(1),
                         "cells_text": text(2),
                         "cells": _parse_cells_text(text(2)),
                         "water": label in _parse_labels_text(
                             self.water_labels.text())
                         and self.water_enabled.isChecked()})
        return rows

    def _read_mineral_rows(self):
        out = {}
        for r in range(self.minerals.rowCount()):
            label_item = self.minerals.item(r, 0)
            key_item = self.minerals.item(r, 1)
            inv_item = self.minerals.item(r, 2)
            combo = self.minerals.cellWidget(r, 3)
            if not (label_item and key_item):
                continue
            label = label_item.text().strip()
            key = key_item.text().strip()
            inv = str(inv_item.text()).strip() if inv_item else ""
            precip = combo.currentText() if isinstance(combo, QComboBox) else "allowed"
            out.setdefault(label, {})[key] = (inv, precip)
        return out

    def _on_grid_changed(self, *_):
        if self._loading:
            return
        nx, ny, nz = self.nx.value(), self.ny.value(), self.nz.value()
        new_cells = [[i, j, k] for k in range(max(0, nz))
                     for j in range(max(0, ny)) for i in range(max(0, nx))]
        new_set = {tuple(c) for c in new_cells}
        mats = self._read_material_rows()
        mineral_values = self._flat_mineral_values()
        if not mats:
            mats = [{"label": "matrix", "kind": "porous", "cells": [],
                     "water": True}]
        used = set()
        for mat in mats:
            kept = []
            cells = mat.get("cells")
            if isinstance(cells, list):
                for cell in cells:
                    key = tuple(cell)
                    if key in new_set and key not in used:
                        kept.append(list(cell))
                        used.add(key)
            mat["cells"] = kept
        unassigned = [list(c) for c in new_cells if tuple(c) not in used]
        if mats:
            mats[0]["cells"].extend(unassigned)
            used.update(tuple(c) for c in unassigned)
        water_labels = _parse_labels_text(self.water_labels.text())
        if not water_labels and mats:
            water_labels = [mats[0]["label"]]
        water_cells = []
        for label in water_labels:
            for mat in mats:
                if mat["label"] == label:
                    water_cells.extend(mat.get("cells") or [])
        self._loading = True
        try:
            self.materials.setRowCount(0)
            for mat in mats:
                row = self.materials.rowCount()
                self.materials.insertRow(row)
                self.materials.setItem(row, 0, QTableWidgetItem(mat["label"]))
                self.materials.setItem(row, 1, QTableWidgetItem(
                    mat.get("kind", "porous")))
                self.materials.setItem(row, 2, QTableWidgetItem(
                    _cells_text(mat.get("cells") or [])))
            self.water_labels.setText(",".join(water_labels))
            self.water_cells.setText(_cells_text(water_cells))
            self._rebuild_mineral_table(mineral_values)
        finally:
            self._loading = False

    def _flat_mineral_values(self):
        values = {}
        for label, entries in self._read_mineral_rows().items():
            for key, value in entries.items():
                values[(label, key)] = value
        return values

    def _add_material(self):
        values = self._flat_mineral_values()
        row = self.materials.rowCount()
        self.materials.insertRow(row)
        existing = {self.materials.item(r, 0).text().strip()
                    for r in range(self.materials.rowCount() - 1)
                    if self.materials.item(r, 0)}
        n = row + 1
        base = "material-%d" % n
        while base in existing:
            n += 1
            base = "material-%d" % n
        self.materials.setItem(row, 0, QTableWidgetItem(base))
        self.materials.setItem(row, 1, QTableWidgetItem("porous"))
        self.materials.setItem(row, 2, QTableWidgetItem(""))
        self._rebuild_mineral_table(values)

    def _remove_material(self):
        row = self.materials.currentRow()
        if row < 0:
            return
        removed = (self.materials.item(row, 0).text().strip()
                   if self.materials.item(row, 0) else "")
        values = {key: value for key, value in
                  self._flat_mineral_values().items()
                  if key[0] != removed}
        self.materials.removeRow(row)
        self._rebuild_mineral_table(values)

    def _refresh_mineral_table(self):
        self._rebuild_mineral_table(self._flat_mineral_values())

    def _add_feed_row(self):
        row = self.feed_table.rowCount()
        self.feed_table.insertRow(row)
        combo = QComboBox()
        combo.addItems(self._draft_species())
        self.feed_table.setCellWidget(row, 0, combo)
        self.feed_table.setItem(row, 1, QTableWidgetItem("0.01"))

    def _remove_feed_row(self):
        row = self.feed_table.currentRow()
        if row >= 0:
            self.feed_table.removeRow(row)

    def collect_config(self):
        materials = []
        minerals_by_material = self._read_mineral_rows()
        materials_raw = []
        for r in range(self.materials.rowCount()):
            label = self.materials.item(r, 0).text().strip() \
                if self.materials.item(r, 0) else ""
            kind = self.materials.item(r, 1).text().strip() \
                if self.materials.item(r, 1) else ""
            cell_text = self.materials.item(r, 2).text().strip() \
                if self.materials.item(r, 2) else ""
            cells = _parse_cells_text(cell_text)
            materials_raw.append((label, kind, cells))
        for label, kind, cells in materials_raw:
            keys = {}
            for key, (inv, precip) in (minerals_by_material.get(label) or {}).items():
                keys[key] = {"inventory_mol": _num(inv),
                             "precipitation": precip}
            materials.append({"label": label, "kind": kind,
                              "cells": cells, "mineral_keys": keys})
        feed_solution = []
        for r in range(self.feed_table.rowCount()):
            combo = self.feed_table.cellWidget(r, 0)
            species = combo.currentText() if isinstance(combo, QComboBox) else ""
            item = self.feed_table.item(r, 1)
            amount = item.text().strip() if item else ""
            feed_solution.append({"species": species,
                                  "mol_per_kgw": _num(amount)})
        face = self.face.currentText()
        if self.face.currentData() is not None:
            face = self.face.currentData()
        water_labels = _parse_labels_text(self.water_labels.text())
        return {
            "schema": mapping.CONFIG_SCHEMA,
            "spatial_coupling": self.spatial.isChecked(),
            "grid": {
                "nx": int(self.nx.value()), "ny": int(self.ny.value()),
                "nz": int(self.nz.value()),
                "dx_m": _num(self.dx.text()), "dy_m": _num(self.dy.text()),
                "dz_m": _num(self.dz.text()),
                "length_unit": self.length_unit.text().strip(),
            },
            "pore_throat": {
                "porosity": float(self.porosity.value()),
                "throat_fraction": float(self.throat.value()),
                "permeability_m2": _num(self.perm.text()),
                "porosity_unit": self.porosity_unit.text().strip(),
                "throat_unit": self.throat_unit.text().strip(),
                "permeability_unit": self.perm_unit.text().strip(),
            },
            "inlet": {"face": face, "flow_m3_s": _num(self.flow.text()),
                      "flow_unit": self.flow_unit.text().strip()},
            "water_domain": {
                "enabled": self.water_enabled.isChecked(),
                "material_labels": water_labels,
                "cells": _parse_cells_text(self.water_cells.text()),
            },
            "materials": materials,
            "feed": {"unit": self.feed_unit.text().strip(),
                     "water_kg": _num(self.feed_water.text()),
                     "solution": feed_solution},
            "thermal": {"temperature_C": float(self.temperature.value()),
                        "pressure_Pa": _num(self.pressure.text()),
                        "temperature_unit": self.temp_unit.text().strip(),
                        "pressure_unit": self.press_unit.text().strip()},
            "properties": {
                "fluid_density_kg_m3": _num(self.fluid_density.text()),
                "fluid_density_unit": self.fluid_density_unit.text().strip(),
                "fluid_viscosity_Pa_s": _num(self.fluid_viscosity.text()),
                "fluid_viscosity_unit": self.fluid_viscosity_unit.text().strip(),
                "rock_density_kg_m3": _num(self.rock_density.text()),
                "rock_density_unit": self.rock_density_unit.text().strip(),
            },
        }

    def _toggle_spatial(self, enabled):
        self.tabs.setEnabled(bool(enabled))
        if not enabled:
            self.status.setText(
                "未点选空间耦合：独立化学草稿保持原样，不检查网格/材料/供液/物性；"
                "气相与多相输运保持禁用。")
            self.cell_button.setEnabled(False)
        else:
            self.status.setText("空间耦合已点选；请运行预检。")

    def _show_result(self, result):
        self.last_result = result
        self.issues.setRowCount(0)
        for item in result.get("issues") or []:
            row = self.issues.rowCount()
            self.issues.insertRow(row)
            self.issues.setItem(row, 0, QTableWidgetItem(str(item.get("field"))))
            self.issues.setItem(row, 1, QTableWidgetItem(str(item.get("message"))))
        self.cell_combo.clear()
        if result.get("status") == "disabled":
            self.status.setText(
                "未点选空间耦合：预检未执行，无字段问题；独立化学草稿不受影响。")
            self.cell_button.setEnabled(False)
        elif result.get("valid"):
            active = [t for t in result.get("input_trace") or []
                      if t.get("active_water_cell")]
            for trace in active:
                cell = trace["cell"]
                self.cell_combo.addItem(
                    "(%d,%d,%d) · %s" % (cell[0], cell[1], cell[2],
                                         trace.get("material_label")),
                    list(cell))
            self.status.setText(
                "预检通过：%d 格（水域 %d 格）· trace %s · 有效内容键 %s"
                % (result.get("cell_count", 0), len(active),
                   str(result.get("trace_digest", ""))[:16],
                   str(result.get("effective_content_key", ""))[:16]))
            self.cell_button.setEnabled(bool(active))
        else:
            fields = sorted({str(i.get("field")) for i in result.get("issues") or []})
            self.status.setText("预检未通过：%d 项字段问题 · %s"
                                % (len(result.get("issues") or []), "、".join(fields)))
            self.cell_button.setEnabled(False)
        lines = []
        if result.get("status") == "disabled":
            lines.append(result.get("note", ""))
        else:
            lines.append("状态 %s · 有效 %s · 多相保持禁用"
                         % (result.get("status"), result.get("valid")))
            if result.get("issue"):
                lines.append("问题字段 " + str(result.get("issue")))
            for item in result.get("issues") or []:
                lines.append("问题 %s: %s" % (item["field"], item["message"]))
            if result.get("valid"):
                lines.append("项目有效内容键 " + str(result.get("effective_content_key")))
                lines.append("来源 " + json.dumps(result.get("source"), ensure_ascii=False))
                lines.append("逐格追踪摘要 " + str(result.get("trace_digest")))
                lines.append("材料 " + json.dumps(
                    [{"label": m["label"], "kind": m["kind"], "cells": m["cells"]}
                     for m in result.get("materials") or []], ensure_ascii=False))
                if result.get("input_trace"):
                    lines.append("首格配方 " + json.dumps(
                        result["input_trace"][0].get("recipe"), ensure_ascii=False))
        self.result_text.setPlainText("\n".join(lines))
        self.export_button.setEnabled(result.get("status") != "disabled")

    def run_preflight(self):
        if self.effective is None:
            self.status.setText("无法载入项目有效草稿：%s" % self.load_error)
            self.issues.setRowCount(0)
            return None
        cfg = self.collect_config()
        self.config = deepcopy(cfg)
        result = mapping.validate_explicit_mapping(self.effective, cfg)
        result["project_id"] = self.project_id
        result["project_override_keys"] = sorted(
            (self.effective.get("overrides") or {}).keys())
        self._show_result(result)
        return result

    def run_selected_cell(self):
        if self.effective is None:
            return None
        result = self.last_result
        if result is None or not result.get("valid"):
            result = self.run_preflight()
        if not result or not result.get("valid"):
            return None
        cell = self.cell_combo.currentData()
        if cell is None:
            self.status.setText("未选择有效水域网格单元")
            return None
        cfg = self.collect_config()
        self.config = deepcopy(cfg)
        out = (self.work_root / self.project_id /
               ("cell-%d-%d-%d-%s" % (cell[0], cell[1], cell[2],
                                      uuid.uuid4().hex[:8])))
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            run = mapping.run_mapped_cell(
                self.project_id, cell, out, config=cfg,
                project_root=self.project_root, system_root=self.system_root)
        except Exception as exc:
            self.status.setText("隔离单格冷读失败：" + str(exc))
            self.result_text.appendPlainText("隔离单格冷读失败：" + str(exc))
            return None
        self.last_cell = run
        readback = run.get("readback") or {}
        lines = [
            "",
            "--- 隔离单格冷读 ---",
            "格 %s · 目录 %s" % (run.get("cell"), run.get("output_dir")),
            "closure_ok %s · pH %s · 原生相 %s"
            % (run.get("closure_ok"), readback.get("pH"),
               json.dumps(run.get("phases"), ensure_ascii=False)),
            "配方摘要一致 %s（%s）"
            % (run.get("recipe_sha256") == run.get("trace_recipe_sha256"),
               run.get("recipe_sha256")),
            "检查 " + json.dumps(run.get("checks"), ensure_ascii=False),
            "回读 " + json.dumps(readback, ensure_ascii=False)[:800],
        ]
        self.result_text.appendPlainText("\n".join(lines))
        self.status.setText(
            "隔离单格冷读完成：格 %s pH %s closure=%s（多相保持禁用）"
            % (run.get("cell"), readback.get("pH"), run.get("closure_ok")))
        return run

    def evidence_payload(self):
        cfg = self.collect_config()
        result = self.last_result
        if result is None:
            result = mapping.preflight_ct_mapping(
                self.project_id, cfg, project_root=self.project_root,
                system_root=self.system_root)
        return {
            "schema": "frreact.ct-mapping-evidence/1",
            "project_id": self.project_id,
            "config": cfg,
            "result": result,
            "cell_run": self.last_cell,
            "chemistry_draft": deepcopy(self.draft),
            "note": ("仅在明确点选空间耦合后预检；当前为受支持 SUPCRTBL 单液相"
                     "隔离小算例；气相/多相输运保持禁用。"),
        }

    def export_evidence(self, path):
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.evidence_payload(), ensure_ascii=False,
                                     indent=2, allow_nan=False), encoding="utf-8")
        self.status.setText("映射与证据已保存：" + str(target))
        return str(target)

    def export_config(self, path):
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.collect_config(), ensure_ascii=False,
                                     indent=2, allow_nan=False), encoding="utf-8")
        return str(target)

    def import_config(self, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("导入配置必须为 JSON 对象")
        self.config = deepcopy(data)
        self.spatial.setChecked(bool(data.get("spatial_coupling")))
        self._apply_config_to_widgets(data)
        self._toggle_spatial(self.spatial.isChecked())
        self.last_result = None
        self.last_cell = None
        return data

    def _save_evidence_dialog(self):
        default = str(self.work_root / self.project_id /
                      "ct-mapping-evidence.json")
        path, _ = QFileDialog.getSaveFileName(
            self, "保存映射与证据", default, "JSON (*.json)")
        if not path:
            return
        try:
            self.export_evidence(path)
        except Exception as exc:
            self.status.setText("保存证据失败：" + str(exc))

    def _import_dialog(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "导入耦合配置", str(self.work_root), "JSON (*.json)")
        if not path:
            return
        try:
            self.import_config(path)
            self.status.setText("已导入耦合配置：" + str(path))
        except Exception as exc:
            self.status.setText("导入配置失败：" + str(exc))

    def _export_dialog(self):
        default = str(self.work_root / self.project_id /
                      "ct-coupling-config.json")
        path, _ = QFileDialog.getSaveFileName(
            self, "导出耦合配置", default, "JSON (*.json)")
        if not path:
            return
        try:
            self.export_config(path)
            self.status.setText("耦合配置已导出：" + str(path))
        except Exception as exc:
            self.status.setText("导出配置失败：" + str(exc))
