"""MINES closed-cell single-cell dialog (isolated native compiler, no CT)."""
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox, QPlainTextEdit,
    QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ..core import gem_mines_native as native
from ..core import gem_mines_workflow as workflow
from .engine_settings import plain


class MinesCellDialog(QDialog):
    """Edit/save/reopen one closed MINES recipe and run its native compiler.

    MINES remains a read-only source with a verified closed single-cell path.
    This dialog never grants generic CT projection or queues production work.
    """

    def __init__(self, source_dir, branch="withoutss", parent=None, *, runtime=None):
        super().__init__(parent)
        self.source_dir = str(Path(source_dir).expanduser().resolve())
        self.runtime = runtime
        self.summary = None
        self.recipe_path = None
        self.setWindowTitle("MINES · 闭合单格原生核验")
        self.resize(920, 760)
        outer = QVBoxLayout(self)
        outer.addWidget(plain(
            "只读来源 + 闭合单细胞原生编译。此处不启用通用 CT 网格投影、"
            "不写正式修订/A0，也不提交生产工单。"))
        source_row = QHBoxLayout()
        source_row.addWidget(QLabel("MINES 来源"))
        self.source_label = plain(self.source_dir)
        source_row.addWidget(self.source_label, 1)
        source_row.addWidget(QLabel("相分支"))
        self.branch = QComboBox()
        self.branch.addItem("withoutss · 无固溶体", "withoutss")
        self.branch.addItem("withss · 含固溶体", "withss")
        self.branch.setCurrentIndex(max(0, self.branch.findData(branch)))
        source_row.addWidget(self.branch)
        outer.addLayout(source_row)

        path_row = QHBoxLayout()
        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("配方 JSON 路径")
        path_row.addWidget(self.path_edit, 1)
        self.load_button = QPushButton("载入配方…")
        self.load_button.clicked.connect(self._load_clicked)
        path_row.addWidget(self.load_button)
        self.save_button = QPushButton("保存配方…")
        self.save_button.clicked.connect(self._save_clicked)
        path_row.addWidget(self.save_button)
        self.example_button = QPushButton("结构示例")
        self.example_button.setToolTip("仅结构示例，不代表地质设定或项目输入")
        self.example_button.clicked.connect(self._example_clicked)
        path_row.addWidget(self.example_button)
        outer.addLayout(path_row)

        form = QFormLayout()
        project_row = QHBoxLayout()
        self.project_code = QLineEdit()
        self.project_code.setPlaceholderText("工程代码，如 FRMines")
        self.project_name = QLineEdit()
        self.project_name.setPlaceholderText("工程名称，如 first")
        project_row.addWidget(self.project_code)
        project_row.addWidget(self.project_name)
        form.addRow("工程代码 / 名称", project_row)
        self.system = QLineEdit()
        self.system.setPlaceholderText("体系名，如 cell1")
        form.addRow("体系名", self.system)
        tp_row = QHBoxLayout()
        self.temperature = QLineEdit()
        self.temperature.setPlaceholderText("°C")
        self.pressure = QLineEdit()
        self.pressure.setPlaceholderText("MPa 绝压")
        tp_row.addWidget(self.temperature)
        tp_row.addWidget(QLabel("°C"))
        tp_row.addWidget(self.pressure)
        tp_row.addWidget(QLabel("MPa 绝压"))
        form.addRow("温度 / 压力", tp_row)
        self.elements = QLineEdit()
        self.elements.setPlaceholderText("C, Ca, Cl, F, H, Na, O, Si, Zz")
        form.addRow("独立组分", self.elements)
        self.phases = QLineEdit()
        self.phases.setPlaceholderText("纯固相名称，逗号分隔")
        form.addRow("纯固相", self.phases)
        self.title = QLineEdit()
        form.addRow("标题", self.title)
        self.comment = QLineEdit()
        form.addRow("备注", self.comment)
        outer.addLayout(form)
        outer.addWidget(plain(
            "水相固定为已核验 aq_gen / H / EDH_H [0.03, 3.72, 1, 1, 1]，独立气相关闭。"
            "不支持的固溶体、流体相和单位会被拒绝。"))

        comp_head = QHBoxLayout()
        comp_head.addWidget(QLabel("Compos 配方（记录名 / 单位 / 用量）"))
        comp_head.addStretch(1)
        self.add_comp = QPushButton("添加行")
        self.add_comp.clicked.connect(lambda: self._add_composition_row())
        comp_head.addWidget(self.add_comp)
        self.remove_comp = QPushButton("删除行")
        self.remove_comp.clicked.connect(self._remove_composition_row)
        comp_head.addWidget(self.remove_comp)
        outer.addLayout(comp_head)
        self.compositions = QTableWidget(0, 3)
        self.compositions.setHorizontalHeaderLabels(["Compos 记录", "单位", "用量"])
        self.compositions.verticalHeader().setVisible(False)
        self.compositions.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.compositions.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.compositions.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.compositions.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.compositions.setMinimumHeight(170)
        outer.addWidget(self.compositions)

        work_row = QHBoxLayout()
        self.work_edit = QLineEdit()
        self.work_edit.setPlaceholderText("新建的隔离工作目录（不得已存在）")
        work_row.addWidget(self.work_edit, 1)
        self.work_button = QPushButton("选择父目录…")
        self.work_button.clicked.connect(self._browse_work)
        work_row.addWidget(self.work_button)
        outer.addLayout(work_row)

        action_row = QHBoxLayout()
        self.validate_button = QPushButton("校验配方")
        self.validate_button.clicked.connect(self._validate_clicked)
        action_row.addWidget(self.validate_button)
        self.run_button = QPushButton("生成并冷读回")
        self.run_button.clicked.connect(self._run_clicked)
        action_row.addWidget(self.run_button)
        action_row.addStretch(1)
        outer.addLayout(action_row)
        self.status = plain("尚未载入或填写配方。")
        outer.addWidget(self.status)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setMinimumHeight(160)
        outer.addWidget(self.output, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.button(QDialogButtonBox.Close).setText("关闭")
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        outer.addWidget(buttons)
        self.branch.currentIndexChanged.connect(self._branch_changed)

    def set_recipe(self, recipe):
        """Populate widgets from a recipe dict without validating it."""
        recipe = deepcopy(recipe)
        branch = recipe.get("branch")
        index = self.branch.findData(branch)
        if index >= 0:
            self.branch.blockSignals(True)
            self.branch.setCurrentIndex(index)
            self.branch.blockSignals(False)
        project = recipe.get("project") or {}
        self.project_code.setText(str(project.get("code") or ""))
        self.project_name.setText(str(project.get("name") or ""))
        self.system.setText(str(recipe.get("system") or ""))
        self.temperature.setText(str(recipe.get("temperature_C", "")))
        pressure = recipe.get("pressure_Pa")
        self.pressure.setText(str(float(pressure) / 1e6) if isinstance(pressure, (int, float)) else "")
        self.elements.setText(", ".join(recipe.get("elements") or []))
        self.phases.setText(", ".join(recipe.get("phases") or []))
        self.title.setText(str(recipe.get("title") or ""))
        self.comment.setText(str(recipe.get("comment") or ""))
        self.compositions.setRowCount(0)
        for row in recipe.get("compositions") or []:
            self._add_composition_row(row)
        self.summary = None
        self.output.clear()

    @staticmethod
    def _split(text):
        return [part.strip() for part in str(text or "").replace("，", ",").split(",")
                if part.strip()]

    def _add_composition_row(self, row=None):
        row = row if isinstance(row, dict) else {}
        index = self.compositions.rowCount()
        self.compositions.insertRow(index)
        self.compositions.setItem(index, 0, QTableWidgetItem(str(row.get("name") or "")))
        unit = QComboBox()
        for label in native.UNITS:
            unit.addItem(label, label)
        if row.get("unit") in native.UNITS:
            unit.setCurrentIndex(unit.findData(row["unit"]))
        self.compositions.setCellWidget(index, 1, unit)
        amount = row.get("amount")
        self.compositions.setItem(
            index, 2, QTableWidgetItem(str(amount) if amount is not None else ""))

    def _remove_composition_row(self):
        row = self.compositions.currentRow()
        if row >= 0:
            self.compositions.removeRow(row)

    def _branch_changed(self):
        self._reset_result("分支已更改，请重新校验配方。")

    def _reset_result(self, message):
        self.summary = None
        self.output.clear()
        self.status.setText(message)

    def recipe(self):
        """Collect the current widget values into a recipe dict."""
        def number(text, label):
            try:
                value = float(str(text).strip())
            except ValueError as exc:
                raise ValueError(f"{label} 不是数值") from exc
            if not (value == value and abs(value) != float("inf")):
                raise ValueError(f"{label} 非有限数值")
            return value
        rows = []
        for index in range(self.compositions.rowCount()):
            name_item = self.compositions.item(index, 0)
            amount_item = self.compositions.item(index, 2)
            unit = self.compositions.cellWidget(index, 1)
            rows.append(dict(
                name=name_item.text().strip() if name_item else "",
                unit=unit.currentData() if unit else "",
                amount=number(amount_item.text(), f"第 {index + 1} 行用量")
                if amount_item and amount_item.text().strip() else 0,
            ))
        return {
            "schema": native.SCHEMA,
            "project": {"code": self.project_code.text().strip(),
                        "name": self.project_name.text().strip()},
            "system": self.system.text().strip(),
            "branch": self.branch.currentData(),
            "temperature_C": number(self.temperature.text(), "温度"),
            "pressure_Pa": number(self.pressure.text(), "压力") * 1e6,
            "elements": self._split(self.elements.text()),
            "aqueous": deepcopy(native.ACTIVITY | {"phase": "aq_gen"}),
            "phases": self._split(self.phases.text()),
            "compositions": rows,
            "title": self.title.text().strip(),
            "comment": self.comment.text().strip(),
        }

    def validate_current(self):
        recipe = self.recipe()
        source, runtime_info = workflow.check_recipe(
            recipe, self.source_dir, runtime=self.runtime)
        self.status.setText(
            f"配方有效 · 分支 {source['branch']} · 源指纹 {source['fingerprint'][:16]} · "
            f"运行库 {runtime_info['version']}")
        return recipe

    def load_from(self, path):
        loaded = workflow.read_recipe(path, self.source_dir, runtime=self.runtime)
        self.recipe_path = loaded["path"]
        self.set_recipe(loaded["recipe"])
        self.path_edit.setText(loaded["path"])
        note = "规范序列化" if loaded["canonical"] else "非规范格式，保存时将规范化"
        self.status.setText(
            f"已载入配方 · {Path(loaded['path']).name} · {note} · "
            f"配方摘要 {loaded['recipe_sha256'][:16]}")
        return loaded

    def save_to(self, path, *, overwrite=False):
        recipe = self.validate_current()
        saved = workflow.write_recipe(
            path, recipe, self.source_dir, overwrite=overwrite, runtime=self.runtime)
        self.recipe_path = saved["path"]
        self.path_edit.setText(saved["path"])
        self.status.setText(
            f"已保存配方 · {Path(saved['path']).name} · SHA-256 {saved['sha256'][:16]}")
        return saved

    def run_current(self, work_dir=None):
        recipe = self.validate_current()
        work = Path(work_dir if work_dir is not None else self.work_edit.text().strip())
        if not str(work):
            raise ValueError("请指定新建的隔离工作目录")
        summary = workflow.run_cell(recipe, self.source_dir, work, runtime=self.runtime)
        self.summary = summary
        self.work_edit.setText(str(work))
        self.output.setPlainText(workflow.describe(summary))
        self.status.setText(
            f"原生闭合单格完成 · 冷读回 pH {summary['readback']['pH']:.9g} · "
            f"清单 {summary['manifest']['files']} 文件")
        return summary

    def _required_path(self):
        path = self.path_edit.text().strip()
        if not path:
            raise ValueError("请先指定配方 JSON 路径")
        return path

    def _load_clicked(self):
        path = QFileDialog.getOpenFileName(
            self, "载入 MINES 闭合单格配方", str(Path(self.recipe_path or "").parent)
            if self.recipe_path else "", "JSON (*.json)")[0]
        if not path:
            return
        try:
            self.load_from(path)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            self.status.setText(f"载入失败 · {exc}")
            QMessageBox.warning(self, "无法载入配方", str(exc))

    def _save_clicked(self):
        start = self.path_edit.text().strip() or str(
            Path(self.recipe_path).with_name("mines-recipe.json")
            if self.recipe_path else "mines-recipe.json")
        path, _ = QFileDialog.getSaveFileName(
            self, "保存 MINES 闭合单格配方", start, "JSON (*.json)")
        if not path:
            return
        try:
            self.save_to(path, overwrite=True)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            self.status.setText(f"保存失败 · {exc}")
            QMessageBox.warning(self, "无法保存配方", str(exc))

    def _example_clicked(self):
        try:
            recipe = workflow.example_recipe(
                self.source_dir, self.branch.currentData(), runtime=self.runtime)
            self.set_recipe(recipe)
            self.status.setText("已填入结构示例（仅验证结构，不代表地质设定）。")
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            self.status.setText(f"示例配方不可用 · {exc}")
            QMessageBox.warning(self, "结构示例不可用", str(exc))

    def _browse_work(self):
        parent = QFileDialog.getExistingDirectory(
            self, "选择隔离工作目录的父目录", self.work_edit.text().strip() or self.source_dir)
        if not parent:
            return
        base = Path(parent) / ("mines-cell-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
        candidate, index = base, 1
        while candidate.exists():
            index += 1
            candidate = base.with_name(base.name + f"-{index}")
        self.work_edit.setText(str(candidate))

    def _validate_clicked(self):
        try:
            self.validate_current()
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            self.status.setText(f"配方无效 · {exc}")
            QMessageBox.warning(self, "配方无效", str(exc))

    def _run_clicked(self):
        try:
            self.run_current()
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            self.status.setText(f"闭合单格失败 · {exc}")
            QMessageBox.warning(self, "MINES 闭合单格失败", str(exc))

    def accept(self):
        if self.summary is not None:
            super().accept()
