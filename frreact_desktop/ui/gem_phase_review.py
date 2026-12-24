"""Inspect the same validated projection as check-model, without editing its inputs."""
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
                               QHeaderView, QLabel, QMessageBox, QTableWidget,
                               QTableWidgetItem, QVBoxLayout)

from ..core.gem_phase_review import proposals
from ..tools.model_decisions import validate_document

DIFFERENCES = {
    "fixed_stock_activated": "固定转活性", "dissolvable_stock": "有可溶库存",
    "growth_enabled": "建议关闭仍可新生",
    "proposed_dissolve_only_vs_equilibrium": "建议仅溶解",
    "missing_precursor": "缺前驱体", "unexpected_stock": "意外库存",
}


def table(layout, headings, height):
    view = QTableWidget(0, len(headings))
    view.setHorizontalHeaderLabels(headings)
    view.setEditTriggers(QAbstractItemView.NoEditTriggers)
    view.setSelectionBehavior(QAbstractItemView.SelectRows)
    view.setSelectionMode(QAbstractItemView.SingleSelection)
    view.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    view.horizontalHeader().setStretchLastSection(True)
    view.setAlternatingRowColors(True)
    view.verticalHeader().hide()
    layout.addWidget(view, height)
    return view


def populate(view, rows):
    view.setRowCount(0)
    for i, values in enumerate(rows):
        view.insertRow(i)
        for j, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            item.setToolTip(str(value))
            view.setItem(i, j, item)


def site(value):
    if isinstance(value, dict):
        return f"优先级 {value['priority']} · 权重 {value['weight']:g}"
    return "无" if value is None else str(value)


def amount(value):
    return "未申报" if value is None else f"{value:.6g}"


class PhaseReview(QDialog):
    def __init__(self, spec, data, parent=None):
        super().__init__(parent)
        result = validate_document(spec, phase_proposal=data)
        if not result["ok"] or "phase_review" not in result:
            raise ValueError("\n".join(result["panel_errors"] + [result["queue_error"]])
                             or "需要已生成分区包的 GEMS3K CT 模型")
        doc = self.report = result["phase_review"]
        self.proposals = proposals(data)
        self.setWindowTitle("逐相审查 · 初始投影")
        self.resize(1030, 830)
        layout = QVBoxLayout(self)
        self.point = QComboBox()
        for name, row in [("初始", doc)] + [(f'阶段 {r["index"]} · {r["fluid"]}', r)
                                              for r in doc["stages"]]:
            key = row.get("point_key")
            tp = f'{row["temperature_C"]:g} °C · {row["pressure_Pa"]/1e6:g} MPa 绝压'
            self.point.addItem(f'{name}    {tp}    {key[:12] if key else "初始包"}', key)
        layout.addWidget(self.point)
        self.summary = QLabel()
        self.summary.setTextFormat(Qt.PlainText)
        self.summary.setWordWrap(True)
        self.summary.setToolTip(f'CSV SHA-256  {doc["proposal_sha256"]}')
        layout.addWidget(self.summary)
        self.phases = table(layout, ["相", "差异或待核项", "配置", "新生域", "活性 mol", "转入 mol"], 4)
        self.note = QLabel()
        self.note.setTextFormat(Qt.PlainText)
        self.note.setWordWrap(True)
        self.note.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.note)
        self.materials = table(layout, ["材料", "标签 → 槽", "允许溶解", "反应标志", "配置位点", "权重",
                                        "申报 mol", "投影 mol", "固定 mol", "移动 / 膜接触"], 3)
        self.groups = table(layout, ["选集", "域", "原生分组", "接触数", "有可溶库存", "有新生位点", "原生相", "原生包摘要"], 3)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.button(QDialogButtonBox.Close).setText("关闭")
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.phases.currentCellChanged.connect(self.show_phase)
        self.point.currentIndexChanged.connect(self.show_point)
        self.show_point()

    def show_point(self, *_):
        previous = self.phases.item(self.phases.currentRow(), 0)
        name_before = previous.text() if previous else None
        key = self.point.currentData()
        self.point.setToolTip(key or "初始温压原生包")
        self.projection = self.report["points"][key] if key else self.report
        phases = self.projection["phases"]
        absent = self.projection["proposal_keys_outside_model"]
        differences = sum(bool(p["differences"]) for p in phases.values())
        self.summary.setText(f'{self.report["sample"]}    {differences} 相有差异'
                             f'    {len(absent)} 个提案键未装入    各温压点均使用初始库存，提案未生效')
        rows = []
        for name, item in phases.items():
            actual = item["actual"]
            status = "、".join(DIFFERENCES.get(d, d) for d in item["differences"])
            rows.append((name, status or ("条件待核" if item["unresolved"] else "无显式差异"),
                         actual["permission"], " / ".join(actual["growth_domains"]) or "无位点",
                         amount(actual["projected_active_mol"]), amount(actual["transfer_mol"])))
        rows.sort(key=lambda row: (-len(phases[row[0]]["differences"]), row[0]))
        populate(self.phases, rows + [(k, "未装入同名键", "—", "—", "—", "—") for k in absent])
        matches = self.phases.findItems(name_before, Qt.MatchExactly) if name_before else []
        row = next((item.row() for item in matches if item.column() == 0), 0)
        self.phases.setCurrentCell(row, 0)

    def show_phase(self, row, *_):
        if row < 0:
            return
        key = self.phases.item(row, 0).text()
        p = self.proposals.get(key)
        self.note.setText(f"{key}    " + (
            f'提案初量 {p["proposed_initial_inventory"]}    溶解 {p["proposed_can_dissolve"]}'
            f'    新生 {p["proposed_can_precipitate"]}\n{p.get("site_or_identity_note", "")}'
            if p else "无同名提案"))
        materials, groups = [], []
        if key in self.projection["phases"]:
            for m in self.projection["materials"]:
                a = m["phases"][key]
                materials.append((m["name"], f'{m["label"]} → {m["slot"]}',
                                  "允许" if a["declared_dissolve"] else "禁用",
                                  "是" if a["reactive"] else "否", site(a["declared_site"]),
                                  amount(a["projected_weight"]), amount(a["declared_mol"]),
                                  amount(a["projected_mol"]), amount(a["projected_fixed_mol"]),
                                  f'{m["mobile_contacts"]} / {m["film_contacts"]}'))
            for group in self.projection["partitions"]:
                a = group["phases"].get(key)
                if a:
                    groups.append((group["selection"], group["domain"], group["group"],
                                   group["contacts"], a["with_dissolvable_stock"],
                                   a["growth_supported"], a["native_label"], group["binding_sha256"][:12]))
        populate(self.materials, materials)
        populate(self.groups, groups)
        hashes = {g["group"]:g["binding_sha256"] for g in self.projection["partitions"]}
        for index, group in enumerate(groups):
            self.groups.item(index, 7).setToolTip(hashes[group[2]])


def open_review(page):
    path, _ = QFileDialog.getOpenFileName(page, "选择矿相提案", "", "CSV (*.csv)")
    if path:
        try:
            dialog = PhaseReview(page._collect_spec(), Path(path).read_bytes(), page)
            dialog.exec()
            dialog.deleteLater()
        except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
            QMessageBox.warning(page, "无法审查当前投影", str(exc))
