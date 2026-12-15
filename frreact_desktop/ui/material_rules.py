"""Inspect and edit spatial permissions separately from CT solid fractions."""
from copy import deepcopy
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QHeaderView, QLineEdit,
    QMessageBox, QSpinBox, QTableWidget, QTabWidget, QVBoxLayout)
from ..core.material_rules import check_rules
from .authoring import cell, numeric, number


class MaterialRules(QDialog):
    def __init__(self, parent, model):
        super().__init__(parent)
        self.setWindowTitle("分区反应权限 · " + model["name"])
        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        self.model = deepcopy(model)
        self.phases = {m["name"]: m for m in model["minerals"]}
        for row in self.model["materials"]:
            table = QTableWidget(len(self.phases), 7)
            table.setHorizontalHeaderLabels(["矿相", "赋值 mol", "溶解", "沉淀", "孔容反馈", "优先级", "分配权重"])
            table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
            table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
            table.verticalHeader().hide()
            label = row["label"]
            caption = f"区 {label} · {row['hydraulic_domain']}"
            if "phase_rules" not in row:
                caption += " · 未指定"
            self.tabs.addTab(table, caption)
            for i, phase in enumerate(self.phases):
                old = row.get("phase_rules", {}).get(phase, {})
                site = old.get("site")
                amount = model.get("class_inventory_mol", {}).get(label, {}).get(phase, 0)
                table.setItem(i, 0, cell(phase, False))
                table.setItem(i, 1, cell(f"{amount:.6g}" if amount is not None else "—", False))
                for j, value in enumerate((old.get("dissolve"), site, old.get("volume")), 2):
                    item = cell("", False)
                    item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                    item.setCheckState(Qt.Checked if value else Qt.Unchecked)
                    table.setItem(i, j, item)
                priority = QSpinBox()
                priority.setRange(0, 2**31-1)
                priority.setValue((site or {}).get("priority", 0))
                table.setCellWidget(i, 5, priority)
                table.setCellWidget(i, 6, numeric(QLineEdit(str((site or {}).get("weight", 1.)))))
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.resize(830, 620)

    def accept(self):
        for index, row in enumerate(self.model["materials"]):
            table = self.tabs.widget(index)
            rules = {}
            for i, phase in enumerate(self.phases):
                dissolve, growth, volume = (table.item(i, j).checkState() == Qt.Checked for j in (2, 3, 4))
                site = dict(priority=table.cellWidget(i, 5).value(),
                            weight=number(table.cellWidget(i, 6).text())) if growth else None
                rules[phase] = dict(dissolve=dissolve, volume=volume, site=site)
            row["phase_rules"] = rules
            try:
                check_rules(row, self.phases)
            except ValueError as exc:
                self.tabs.setCurrentIndex(index)
                QMessageBox.warning(self, "分区反应权限", str(exc))
                return
        super().accept()
