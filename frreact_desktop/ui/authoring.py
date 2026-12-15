"""Shared editors for target-CT assignments, named recipes and ordered schedules."""
from copy import deepcopy
from math import isfinite
from PySide6.QtCore import Qt, QLocale
from PySide6.QtGui import QDoubleValidator
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QHeaderView,
    QLabel, QLineEdit, QMessageBox, QPushButton, QStyledItemDelegate, QTableWidget,
    QTableWidgetItem, QVBoxLayout,
)
from ..core.authoring import GROUPS, copy_parameters, with_mpi


def cell(value, writable=True):
    item = QTableWidgetItem("" if value is None else str(value))
    if not writable:
        item.setFlags(item.flags() & ~Qt.ItemIsEditable)
    return item


def combo(values, value="", *, editable=False):
    box = QComboBox()
    box.setEditable(editable)
    box.addItems(list(dict.fromkeys([*values, value])))
    box.setCurrentText(value)
    return box


def numeric(editor):
    validator = QDoubleValidator(editor)
    locale = QLocale.c()
    locale.setNumberOptions(QLocale.RejectGroupSeparator)
    validator.setLocale(locale)
    editor.setValidator(validator)
    return editor


class Numbers(QStyledItemDelegate):
    def displayText(self, value, locale):
        n = number(value)
        return f"{n:.8g}" if n is not None else str(value)

    def createEditor(self, parent, option, index):
        return numeric(QLineEdit(parent))


def number(text):
    try:
        value = float(text)
        return value if isfinite(value) else None
    except (ValueError, TypeError):
        return None


def text(table, i, j):
    widget = table.cellWidget(i, j)
    if isinstance(widget, QComboBox):
        return widget.currentText().strip()
    item = table.item(i, j)
    return item.text().strip() if item else ""


def buttons(dialog, layout):
    controls = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    controls.accepted.connect(dialog.accept)
    controls.rejected.connect(dialog.reject)
    controls.button(QDialogButtonBox.Ok).setText("应用")
    controls.button(QDialogButtonBox.Cancel).setText("取消")
    layout.addWidget(controls)


class ParameterCopy(QDialog):
    def __init__(self, parent, target):
        super().__init__(parent)
        self.setWindowTitle("复制模型参数")
        self.resize(840, 430)
        self.target = target
        layout = QVBoxLayout(self)
        self.sources = QComboBox()
        self.records = {}
        self.registered = {}
        catalog = parent.context.catalog
        for project in catalog.list_projects():
            for rev in parent.context.project_service.list_revisions(project["id"]):
                spec = rev["spec"]
                if spec.get("a0") and spec.get("fluids") and spec.get("phases"):
                    rows = catalog.query("SELECT * FROM runs WHERE model_revision_id=? AND "
                                         "json_extract(meta_json,'$.campaign_role')='geohistory'", (rev["id"],))
                    if rows:
                        self.registered[rev["id"]] = (spec, rows[0])
                        self.sources.addItem(f"{project['title']}  /  {rev['name']} · 已登记参数", rev["id"])
                if not (spec.get("minerals") or spec.get("materials") or spec.get("stages")):
                    continue
                self.records[rev["id"]] = with_mpi(catalog, rev["id"], spec)
                self.sources.addItem(f"{project['title'] or project['name']}  /  {rev['name']}  ·  "
                                     f"{rev['title']}  ·  {len(spec.get('materials', []))} 区", rev["id"])
        layout.addWidget(self.sources)
        self.groups = {}
        for i, (key, (title, _)) in enumerate(GROUPS.items()):
            if i % 4 == 0:
                line = QHBoxLayout()
                layout.addLayout(line)
            check = self.groups[key] = QCheckBox(title)
            check.setChecked(True)
            line.addWidget(check)
        self.mapping = QTableWidget(0, 3)
        self.mapping.setHorizontalHeaderLabels(["目标 CT 区", "目标体素数", "来源分区"])
        self.mapping.verticalHeader().hide()
        self.mapping.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        layout.addWidget(self.mapping)
        buttons(self, layout)
        self.sources.currentIndexChanged.connect(self.refresh)
        self.refresh()

    def refresh(self):
        ct = self.target.get("ct_source") or {}
        rev = self.sources.currentData()
        if rev in self.registered and rev not in self.records:
            from ..core.authoring import registered_parameters
            try:
                self.records[rev] = registered_parameters(*self.registered[rev])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.mapping.setRowCount(0)
                QMessageBox.warning(self, "读取来源模型", str(exc))
                return
        spec = self.records.get(rev, {})
        mpi = spec.get("mpi")
        self.groups["mpi"].setEnabled(bool(mpi))
        self.groups["mpi"].setText(f"MPI {mpi['mpi_ranks']} 进程 · {mpi['component_groups']} 组"
                                   if mpi else "MPI 未指定")
        source_ct = spec.get("ct_source") or {}
        same = bool(ct.get("archive_sha256") and ct["archive_sha256"] == source_ct.get("archive_sha256")
                    and ct.get("roi_id") == source_ct.get("roi_id"))
        self.mapping.setRowCount(0)
        for i, (label, count) in enumerate(sorted(ct.get("class_voxel_counts", {}).items(), key=lambda x: int(x[0]))):
            self.mapping.insertRow(i)
            self.mapping.setItem(i, 0, cell(label, False))
            self.mapping.setItem(i, 1, cell(f"{count:,}", False))
            box = QComboBox()
            box.addItem("保留目标设置", "")
            for m in spec.get("materials", []):
                box.addItem(f"{m['label']}  ·  {m.get('name', '')}", str(m["label"]))
            if same:
                box.setCurrentIndex(max(0, box.findData(label)))
            self.mapping.setCellWidget(i, 2, box)

    def accept(self):
        rev = self.sources.currentData()
        groups = [key for key, check in self.groups.items() if check.isEnabled() and check.isChecked()]
        if rev not in self.records or not groups:
            QMessageBox.information(self, "复制模型参数", "请选择来源版本和参数组")
            return
        mapping = {text(self.mapping, i, 0): self.mapping.cellWidget(i, 2).currentData()
                   for i in range(self.mapping.rowCount())}
        if (mapping and self.records[rev].get("materials") and set(groups) & {"fractions", "physics"}
                and not any(mapping.values())):
            QMessageBox.information(self, "分区映射", "请选择来源分区，或取消勾选分区参数。")
            return
        try:
            self.result_spec = copy_parameters(self.target, self.records[rev], mapping, groups, rev)
        except (OSError, ValueError, KeyError) as error:
            QMessageBox.warning(self, "来源版本", str(error))
            return
        super().accept()


class SolutionEditor(QDialog):
    def __init__(self, parent, name, recipe):
        super().__init__(parent)
        self.setWindowTitle("流体配方")
        self.resize(500, 490)
        self.original = recipe
        self.name = QLineEdit(name)
        self.unit = combo(["mol/L", "mol/kgw"], recipe.get("unit") or "mol/L")
        layout = QVBoxLayout(self)
        fields = QHBoxLayout()
        fields.addWidget(self.name, 1)
        fields.addWidget(self.unit)
        layout.addLayout(fields)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["组分", "浓度"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setItemDelegateForColumn(1, Numbers(self.table))
        layout.addWidget(self.table)
        row = QHBoxLayout()
        for title, action in [("添加组分", lambda: self.add("", "")),
                              ("移除组分", lambda: self.table.removeRow(self.table.currentRow()))]:
            btn = QPushButton(title)
            btn.clicked.connect(action)
            row.addWidget(btn)
        layout.addLayout(row)
        for key, value in (recipe.get("composition") or {}).items():
            self.add(key, value)
        buttons(self, layout)

    def add(self, key, value):
        i = self.table.rowCount()
        self.table.insertRow(i)
        self.table.setItem(i, 0, cell(key))
        self.table.setItem(i, 1, cell(value))
        self.table.setCurrentCell(i, 0)

    def accept(self):
        values = {}
        for i in range(self.table.rowCount()):
            key = text(self.table, i, 0)
            value = number(text(self.table, i, 1))
            if not key or key in values or value is None or value < 0:
                QMessageBox.warning(self, "组分", f"请检查第 {i + 1} 行组分名、重复项及非负浓度。")
                return
            values[key] = value
        if not self.name.text().strip() or not values:
            QMessageBox.warning(self, "配方", "请填写名称和组分。")
            return
        self.recipe = dict(unit=self.unit.currentText(), composition=values)
        if all(self.original.get(k) == v for k, v in self.recipe.items()):
            self.recipe = deepcopy(self.original)
        super().accept()


UNITS = {"年": 31557600, "天": 86400, "秒": 1}


def show_schedule(table, spec, changed):
    from PySide6.QtCore import QSignalBlocker
    blocker = QSignalBlocker(table)
    table.setRowCount(0)
    names = list(spec.get("solutions", {}))
    stages = spec.get("stages", [])
    names.extend(s.get("fluid", "") for s in stages)
    for i, stage in enumerate(stages):
        table.insertRow(i)
        feed = combo(names, stage.get("fluid", ""), editable=not spec.get("solutions"))
        table.setCellWidget(i, 0, feed)
        feed.currentTextChanged.connect(changed)
        seconds = stage.get("duration_s")
        unit = next((k for k, v in UNITS.items() if seconds and seconds % v == 0), "秒")
        for j, v in [(1, stage.get("temperature_C")), (2, seconds / UNITS[unit] if seconds else seconds),
                     (3, stage.get("transport_steps"))]:
            table.setItem(i, j, cell(v))
        box = combo(UNITS, unit)
        table.setCellWidget(i, 4, box)
        box.currentTextChanged.connect(changed)
        table.item(i, 1).setData(Qt.UserRole, deepcopy(stage))
    blocker.unblock()


def read_schedule(table):
    result = []
    for i in range(table.rowCount()):
        row = deepcopy(table.item(i, 1).data(Qt.UserRole) or {})
        name = text(table, i, 0)
        duration = number(text(table, i, 2))
        if name != row.get("fluid"):
            row = {}
        row.update(fluid=name, temperature_C=number(text(table, i, 1)),
                   duration_s=duration * UNITS.get(text(table, i, 4), 1) if duration is not None else None)
        steps = number(text(table, i, 3))
        if text(table, i, 3):
            row["transport_steps"] = int(steps) if steps is not None and steps.is_integer() else 0
        else:
            row.pop("transport_steps", None)
        result.append(row)
    return result


class FactorValues(QDialog):
    """One alternative per row and one column per stage for histories."""
    def __init__(self, parent, title, key, options, values):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(545, 320)
        self.key = key
        self.options = options
        self.history = key in ("temperature", "fluids")
        count = max(1, parent.schedule.rowCount()) if self.history else 1
        layout = QVBoxLayout(self)
        self.table = QTableWidget(0, count)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setHorizontalHeaderLabels([f"阶段 {i+1}" for i in range(count)] if self.history else [title])
        self.table.setItemDelegate(Numbers(self.table))
        layout.addWidget(self.table)
        row = QHBoxLayout()
        for label, fn in (("增加一组", lambda: self.add([])),
                          ("移除所选", lambda: self.table.removeRow(self.table.currentRow()))):
            button = QPushButton(label)
            button.clicked.connect(fn)
            row.addWidget(button)
        layout.addLayout(row)
        for value in values:
            self.add(value if isinstance(value, list) else [value])
        if not values:
            self.add([])
        buttons(self, layout)

    def add(self, values):
        i = self.table.rowCount()
        self.table.insertRow(i)
        for j in range(self.table.columnCount()):
            value = str(values[j]) if j < len(values) else ""
            if self.options:
                self.table.setCellWidget(i, j, combo(self.options, value or self.options[0]))
            else:
                self.table.setItem(i, j, cell(value))
        self.table.setCurrentCell(i, 0)

    def accept(self):
        self.values = []
        for i in range(self.table.rowCount()):
            row = [text(self.table, i, j) for j in range(self.table.columnCount())]
            if not all(row) or (not self.options and any(number(v) is None for v in row)):
                QMessageBox.warning(self, "参数", f"请补全第 {i + 1} 组。")
                return
            if self.key == "grid" and any(not x.isdecimal() or int(x) < 1 for x in row):
                QMessageBox.warning(self, "网格", "请输入正整数。")
                return
            value = row if self.history else row[0]
            if value not in self.values:
                self.values.append(value)
        super().accept()
