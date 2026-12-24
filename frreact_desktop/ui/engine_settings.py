"""Model chemistry binding. Reading the panel never starts a solver."""
from copy import deepcopy
import json
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QHeaderView,
    QLabel, QLineEdit, QMessageBox, QPushButton, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget, QListWidget, QListWidgetItem, QPlainTextEdit, QTabWidget, QScrollArea,
)

from ..core.chemistry import GEMS, PHREEQC, review, warnings
from ..core.authoring import detach
from frreact_core.geochemistry.v250.gem_system import register, verified
from frreact_core.geochemistry.v250.gem_node import runtime_path
from frreact_core.geochemistry.v250.gem_amounts import phase_species
from frreact_core.geochemistry.v250.gem_system import parse
from frreact_core.geochemistry.v250.gem_mapping import ROLES, mineral_names, resolve, solid_targets


def plain(text=""):
    label = QLabel()
    label.setTextFormat(Qt.PlainText)
    label.setText(text)
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return label


def export_review(parent, spec, revision):
    try:
        data = review(spec, revision=revision)
        path, _ = QFileDialog.getSaveFileName(parent, "导出配置核对单", "chemistry-review.json", "JSON (*.json)")
        if not path:
            return
        with Path(path).open("x", encoding="utf-8") as out:
            json.dump(data, out, ensure_ascii=False, allow_nan=False, indent=2)
    except FileExistsError:
        QMessageBox.warning(parent, "文件已存在", "请选择新文件名，保留原有核对单。")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        QMessageBox.warning(parent, "配置核对", str(exc))


class SpeciesDialog(QDialog):
    """View the database template without injecting it into a specimen."""
    def __init__(self, binding, parent=None):
        super().__init__(parent)
        self.setWindowTitle("物种与端元 · " + binding["system"]["name"])
        self.resize(990, 600)
        box = QVBoxLayout(self)
        _, data = verified(binding)
        _, node = parse(data["dbr"], "dbr")
        rows = phase_species(binding)
        box.addWidget(plain(f"体系包 DBR · {node['TK']-273.15:g} °C · {node['P']/1e6:g} MPa    "
                            "仅显示原始模板。样品库存、约束和 A0 须单独建立。"))
        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.setPlaceholderText("按所属相、物种或组分筛选")
        box.addWidget(self.search)
        self.table = QTableWidget(len(rows), 7)
        table = self.table
        table.setHorizontalHeaderLabels(["所属相", "物种 / 端元", "组分系数", "kg/mol", "模板 mol",
                                         "下限 mol", "上限 mol"])
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setAlternatingRowColors(True)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        for i, dc in enumerate(rows):
            coeff = "   ".join(f"{k} {x:g}" for k, x in dc["coefficients"].items() if x)
            values = [dc["phase"],dc["species"],coeff,dc["kg_per_mol"],
                      node["xDC"][i],node["dll"][i],node["dul"][i]]
            for j, value in enumerate(values):
                item = QTableWidgetItem(str(value) if j < 3 else f"{value:.8g}")
                item.setToolTip(str(value))
                table.setItem(i,j,item)
        box.addWidget(table,1)
        box.addWidget(plain("摩尔质量与化学计量来自 DCH。标准摩尔体积来自 V0 温压表，"
                            "溶液相的实际体积须读 vPS。"))
        self.search.textChanged.connect(self.filter)

    def filter(self, query):
        for i in range(self.table.rowCount()):
            self.table.setRowHidden(i, not any(query.casefold() in self.table.item(i, j).text().casefold()
                                               for j in range(3)))


class PhaseMappingDialog(QDialog):
    """Select model-to-DCH assignments explicitly, including the phase of every DC."""
    def __init__(self, binding, names, previous=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("矿物与固相端元")
        self.resize(1050, 490)
        self.binding, self.names = binding, names
        self.targets = solid_targets(binding)
        self.assignment = None
        layout = QVBoxLayout(self)
        layout.addWidget(plain("按所属相与端元配对。相同名称不会自动绑定。未映射矿物保留在草稿中。"))
        self.table = QTableWidget(len(names), 4)
        self.table.setHorizontalHeaderLabels(["模型矿物", "GEMS3K 所属相 / 端元", "反应权限", "依据或数据来源"])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        layout.addWidget(self.table, 1)
        self.status = plain()
        layout.addWidget(self.status)
        old = previous or {}
        entries = old.get("entries", {}) if old.get("system_sha256") == binding["sha256"] else {}
        for i,name in enumerate(names):
            item = entries.get(name, {})
            self.table.setItem(i,0,QTableWidgetItem(name))
            target = QComboBox()
            target.addItem("未映射", None)
            # Show likely matches first, retaining every distinct parent phase.
            for pair in sorted(self.targets, key=lambda p: (name not in p, p)):
                target.addItem(" / ".join(pair), list(pair))
                if (item.get("phase"), item.get("species")) == pair:
                    target.setCurrentIndex(target.count()-1)
            role = QComboBox()
            role.addItem("待确认", None)
            for key, title in ROLES.items():
                role.addItem(title,key)
            role.setCurrentIndex(max(0,role.findData(item.get("role"))))
            basis = QLineEdit(item.get("basis",""))
            basis.setPlaceholderText("文献、样品记录或计量核对")
            for col, widget in enumerate((target, role, basis),1):
                self.table.setCellWidget(i,col,widget)
            target.currentIndexChanged.connect(lambda _, r=i: self.preview(r))
        self.table.resizeRowsToContents()
        self.table.currentCellChanged.connect(lambda row,*_: self.preview(row))
        if names:
            self.table.setCurrentCell(0,0)
        if set(entries)-set(names) or (previous and old.get("system_sha256")!=binding["sha256"]):
            layout.addWidget(plain("矿物或体系已变化，确认后仅保存本表列出的对应关系。"))
        layout.addWidget(plain("权限作用于本体系，仍须核对分区可达性和共同孔容。此处不导入旧引擎的平衡后库存。"))
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("应用到草稿")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def preview(self, row):
        if row < 0:
            return
        pair = self.table.cellWidget(row,1).currentData()
        if not pair:
            self.status.setText(f"{self.names[row]} · 尚未绑定")
            return
        dc = self.targets[tuple(pair)]
        formula = "   ".join(f"{k} {v:g}" for k,v in dc["coefficients"].items() if v)
        self.status.setText(f"{dc['phase']} / {dc['species']}    |    {formula}    |    {dc['kg_per_mol']:.9g} kg/mol")

    def accept(self):
        entries = {}
        for row, name in enumerate(self.names):
            pair = self.table.cellWidget(row,1).currentData()
            if pair:
                entries[name] = dict(phase=pair[0],species=pair[1],
                    role=self.table.cellWidget(row,2).currentData(),
                    basis=self.table.cellWidget(row,3).text().strip())
        draft = dict(system_sha256=self.binding["sha256"],entries=entries)
        try:
            resolve(self.binding, self.names, draft)
        except (TypeError,ValueError,KeyError,OSError) as exc:
            QMessageBox.warning(self, "请核对矿物映射", str(exc))
            return
        self.assignment = draft
        super().accept()


class EngineSettings(QWidget):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.binding = None
        self.assignment = None
        self.minerals = []
        self.original = PHREEQC
        outer = QVBoxLayout(self)
        outer.setSpacing(10)
        top = QHBoxLayout()
        top.addWidget(QLabel("化学引擎"))
        self.selector = QComboBox()
        self.selector.addItems([PHREEQC, GEMS])
        self.selector.setMinimumWidth(175)
        top.addWidget(self.selector)
        top.addWidget(QLabel("输运后端"))
        self.transport = QComboBox()
        self.transport.addItem("沿用工程设置", None)
        self.transport.addItem("PETSc", "PETSc")
        top.addWidget(self.transport)
        self.note = plain()
        top.addWidget(self.note, 1)
        outer.addLayout(top)
        self.panel = QScrollArea()
        self.panel.setFrameShape(QScrollArea.NoFrame)
        self.panel.setWidgetResizable(True)
        contents=QWidget()
        self.panel.setWidget(contents)
        outer.addWidget(self.panel, 1)
        box = QVBoxLayout(contents)
        box.setContentsMargins(0, 0, 0, 0)
        form = QFormLayout()
        box.addLayout(form)
        row = QHBoxLayout()
        self.path = plain("尚未选择体系")
        row.addWidget(self.path, 1)
        self.pick = QPushButton("导入已有体系（.lst）…")
        self.pick.setToolTip("选择 GEMS3K -j 清单，读取已生成的 DCH、IPM 和 DBR。")
        self.pick.clicked.connect(self.choose)
        row.addWidget(self.pick)
        self.detail = QPushButton("物种与约束…")
        self.detail.clicked.connect(self.details)
        row.addWidget(self.detail)
        self.mapping = QPushButton("矿物映射…")
        self.mapping.clicked.connect(self.map_minerals)
        row.addWidget(self.mapping)
        form.addRow("温压表体系", row)
        self.generate = QPushButton("选择数据库 · 独立化学建模或 CT 生成…")
        form.addRow("新建或编辑", self.generate)
        self.source = QLineEdit()
        self.source.setPlaceholderText("数据库、导出版本和适用范围")
        form.addRow("数据来源", self.source)
        self.mode = QComboBox()
        self.mode.addItem("AIA   自动初值", "AIA")
        self.mode.addItem("SIA   同格同水域初猜，失败回到 AIA", "SIA")
        form.addRow("初始估计", self.mode)
        self.status = plain()
        box.addWidget(self.status)
        self.limits = plain()
        self.limits.setStyleSheet("color:#895208;background:#fff3d8;padding:7px;border-radius:4px")
        box.addWidget(self.limits)
        self.search = QLineEdit()
        self.search.setPlaceholderText("筛选相、端元或物种，例如 Albite")
        self.search.setClearButtonEnabled(True)
        box.addWidget(self.search)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["相序", "相", "相模型", "物种或端元（原顺序）"])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.verticalHeader().hide()
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        box.addWidget(self.table, 1)
        self.digest = plain()
        box.addWidget(self.digest)
        self.search.textChanged.connect(self.filter_rows)
        self.selector.currentIndexChanged.connect(self.refresh)
        self.source.editingFinished.connect(self.changed)
        self.source.textChanged.connect(self._source_changed)
        self.transport.currentIndexChanged.connect(self.changed)
        self.mode.currentIndexChanged.connect(self.changed)
        self.refresh()

    def load(self, spec):
        self.original = spec.get("chemistry_engine", PHREEQC)
        backend = spec.get("transport_backend")
        if self.transport.count() > 2:
            self.transport.removeItem(2)
        if backend and backend != "PETSc":
            self.transport.addItem(str(backend), backend)
        self.transport.setCurrentIndex(self.transport.findData(backend) if backend else 0)
        self.selector.blockSignals(True)
        self.selector.setCurrentIndex(self.selector.findText(self.original))
        self.selector.blockSignals(False)
        self.binding = deepcopy(spec.get("gem_system"))
        self.assignment = deepcopy(spec.get("gem_phase_map"))
        binding = self.binding or {}
        self.source.blockSignals(True)
        self.source.setText(binding.get("source", ""))
        self.source.blockSignals(False)
        self.mode.setCurrentIndex(self.mode.findData(binding.get("mode", "SIA")))
        self.search.clear()
        self.show_system(spec)
        self.refresh()

    def apply(self, spec):
        choice = self.selector.currentText() or self.original
        if choice != self.original:
            detach(spec)
            for key in ("execution", "species_index", "native_state", "solver_settings"):
                spec.pop(key, None)
            for key in ("gem_ct","class_inventory_mol","prepared_solution","prepared_solution_sha256"):
                spec.pop(key,None)
            spec.update(fluid={},solutions={},stages=[],gas=dict(enabled=False,components=[],partial_pressure_Pa={}))
            for mineral in spec.get("minerals",[]):
                mineral.update(inventory_mol=None,molar_volume_m3_mol=None,permission="")
                mineral.pop("database_phase",None)
            for mat in spec.get("materials",[]):
                mat.update(solid_mineral_fractions={},restricted_precipitation_phases=[])
                mat.pop("phase_rules",None)
        backend = self.transport.currentData()
        if backend or choice == GEMS:
            spec["transport_backend"] = backend or "PETSc"
        else:
            spec.pop("transport_backend", None)
        if choice != PHREEQC or "chemistry_engine" in spec:
            spec["chemistry_engine"] = choice
        if choice == GEMS:
            # Keep raw geology and recipes in the draft; never reuse native species or A0.
            spec["database_id"] = ""
            spec["gem_system"] = (dict(self.binding, source=self.source.text().strip(),
                                       mode=self.mode.currentData()) if self.binding else None)
            if self.assignment is not None:
                spec["gem_phase_map"] = deepcopy(self.assignment)
            else:
                spec.pop("gem_phase_map", None)
        else:
            spec.pop("gem_system", None)
            spec.pop("gem_phase_map", None)

    def _source_changed(self, text):
        if self.source.isReadOnly() or not self.binding:
            return
        if not text.strip():
            self.mapping.setEnabled(False)
            return
        self.changed.emit()

    def refresh(self):
        gem = self.selector.currentText() == GEMS
        if gem and self.transport.currentIndex() == 0:
            self.transport.setCurrentIndex(1)
        self.transport.model().item(0).setEnabled(not gem)
        self.panel.setVisible(gem)
        if not self.selector.currentText():
            message = "未知引擎，请核对模型来源。"
        elif self.selector.currentText() != self.original:
            message = "新修订需重建化学映射与 A0"
        else:
            message = ""
        self.note.setVisible(bool(message))
        self.note.setText(message)
        self.changed.emit()

    def choose(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择 GEMS3K -j 清单", "", "GEMS3K (*.lst)")
        if not path:
            return
        try:
            # A source is required for export. Never transfer provenance from another package.
            binding = register(path, Path(path).name, self.mode.currentData())
            from frreact_core.geochemistry.v250.gem_node import GemNode
            with GemNode(binding) as node:
                node.dump()
        except (RuntimeError, ValueError, OSError, TypeError, KeyError) as exc:
            QMessageBox.warning(self, "无法读取化学体系", str(exc))
            return
        self.source.blockSignals(True)
        self.source.clear()
        self.source.blockSignals(False)
        if not self.binding or self.binding["sha256"] != binding["sha256"]:
            self.assignment = None
        self.binding = binding
        self.show_system({})
        self.changed.emit()

    def map_minerals(self):
        try:
            binding = dict(self.binding or {}, source=self.source.text().strip(), mode=self.mode.currentData())
            dialog = PhaseMappingDialog(binding, mineral_names({"minerals":self.minerals}), self.assignment, self)
            if dialog.exec() == QDialog.Accepted:
                self.assignment = dialog.assignment
                self.changed.emit()
            dialog.deleteLater()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            QMessageBox.warning(self, "无法读取矿物映射", str(exc))

    def details(self):
        try:
            binding = dict(self.binding or {}, source=self.source.text().strip(), mode=self.mode.currentData())
            dialog = SpeciesDialog(binding, self)
            dialog.exec()
            dialog.deleteLater()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            QMessageBox.warning(self, "无法读取物种", str(exc))

    def show_system(self, spec):
        self.minerals = deepcopy(spec.get("minerals", []))
        self.mapping.setEnabled(False)
        self.detail.setEnabled(False)
        self.table.setRowCount(0)
        self.digest.clear()
        self.status.clear()
        self.limits.hide()
        self.path.setText("尚未选择体系")
        if not self.binding:
            return
        b = self.binding
        self.path.setText(Path(b["entry"]).name)
        self.path.setToolTip(b["entry"])
        s = b["system"]
        t, p = s["temperature_C"], s["pressure_Pa"]
        self.digest.setText("SHA-256  " + b["sha256"])
        self.status.setText(
            f"{s['name']}   ·   {len(s['components'])} 组分   ·   {len(s['species'])} 物种   ·   "
            f"{len(s['phases'])} 相     |     {t[0]:g} – {t[-1]:g} °C     {p[0]/1e6:g} – {p[-1]/1e6:g} MPa\n"
            + "   ".join(s["components"]) + f"     |     DHB {s['DHB']:g}    DK {s['DK']:g}")
        notes = []
        try:
            runtime_path()
        except RuntimeError as exc:
            notes.append(str(exc))
        resolved = None
        try:
            _, payload = verified(b)
            _, dch = parse(payload["dch"],"dch")
            _, dbr = parse(payload["dbr"], "dbr")
            gases = [name for name,code in zip(s['phases'],dch['ccPH']) if code in ('g','f')]
            self.status.setText(self.status.text()+"    |    独立气相 "+("、".join(gases) if gases else "关闭"))
            self.status.setText(self.status.text() +
                                f"\nDBR 模板读回  {dbr['TK']:.10g} K · {dbr['P']:.12g} Pa 绝压")
            if gases:
                notes.append("含气原生相可核对，当前 CT 输运限单液相。")
            self.detail.setEnabled(True)
            self.mapping.setEnabled(not self.source.isReadOnly() and bool(self.minerals))
            resolved = resolve(b, mineral_names(spec), self.assignment)
            self.mapping.setText(f"矿物映射 {len(resolved['mapped'])}/{len(self.minerals)}…")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            notes.append(str(exc))
        try:
            notes.extend(warnings(spec, s, resolved))
        except (ValueError,KeyError,TypeError) as exc:
            if str(exc) not in notes:
                notes.append(str(exc))
        notes.append("温压表只描述插值范围。请核对所选物种和相的适用条件、初始库存及空间权限。")
        self.limits.setText("\n".join(notes))
        self.limits.show()
        self.table.setRowCount(len(s["phases"]))
        groups = [[] for _ in s["phases"]]
        for owner, name in zip(s["phase_index"], s["species"]):
            groups[owner].append(name)
        for i, phase in enumerate(s["phases"]):
            model = s["models"][i] if i < s["solutions"] else "纯相"
            for col, text in enumerate((str(i+1), phase, model, " · ".join(groups[i]))):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                self.table.setItem(i, col, item)
        self.filter_rows(self.search.text())
        self.table.resizeRowsToContents()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.table.resizeRowsToContents()

    def filter_rows(self, value):
        for i in range(self.table.rowCount()):
            self.table.setRowHidden(i, not any(value.casefold() in self.table.item(i, j).text().casefold()
                                               for j in (1, 2, 3)))


class NativeDesign(QDialog):
    def __init__(self, spec, fresh, parent):
        super().__init__(parent)
        self.setWindowTitle("生成并回读 DCH / IPM / DBR")
        model = spec['gem_ct']['model']
        from ..core import gem_source_registry as registry
        from ..core.gem_preflight import verified_ct_source
        table = spec['gem_ct']['table']
        resolved = verified_ct_source(spec['gem_ct'])
        if isinstance(resolved, dict):
            caps = resolved['capabilities']
            self.source_id = resolved['source_id']
            self.source_name = resolved['source_name']
            self.source_branch = resolved.get('branch')
            self.source_fingerprint = resolved.get('fingerprint')
        else:
            caps = model.get('source_capabilities')
            if caps is None:
                caps = (registry.supcrtbl_capabilities(table)
                        if table.get('database') == registry.SUPCRTBL_DATABASE else
                        {'schema': registry.SCHEMA, 'capabilities': {}})
            self.source_id = model.get('source_id') or (
                'gems:supcrtbl' if table.get('database') == registry.SUPCRTBL_DATABASE else
                str(table.get('database')))
            self.source_name = model.get('source_name') or self.source_id
            self.source_branch = model.get('source_branch')
            self.source_fingerprint = model.get('source_fingerprint') or (
                (spec['gem_ct'].get('inputs') or {}).get('source') or {}).get('sha256')
        self.window = registry.tp_window(caps)
        if self.window is None:
            raise ValueError('数据源未登记 CT 编译温压窗口')
        self.source_label = ('SUPCRTBL' if self.source_id == 'gems:supcrtbl'
                             else str(self.source_name or self.source_id))
        self.capabilities = caps
        self.spec = spec
        self.initial_fluid, self.first_fluid, self.fluid_stages = self._fluid_roles()
        t0, t1, p0, p1 = self.window
        box = QVBoxLayout(self)
        if fresh:
            box.addWidget(plain("将从核对过的 CT 重新装入原岩、分区权限、初始水与供液情景。当前草稿可撤销。"))
        branch = '—' if self.source_branch is None else str(self.source_branch)
        fingerprint = str(self.source_fingerprint or '—')
        if len(fingerprint) > 24:
            fingerprint = fingerprint[:12] + '…' + fingerprint[-12:]
        box.addWidget(plain(f"{model['specimen']} · {self.source_label} · {self.source_id}\n"
                            f"分支 {branch} · 模板指纹 {fingerprint}\n"
                            f"{t0:g}–{t1:g} °C / {p0/1e6:g}–{p1/1e6:g} MPa · 纯相与独立端元"))
        box.addWidget(plain("独立气相关闭，保留溶解挥发分。含气原生体系请从清单导入核对。"
                            "在矿物表修改 mol，在分区权限表设置沉淀位点。"
                            f"首次供液 {self.first_fluid}；初始水 {self.initial_fluid}。"))
        self.redox = QCheckBox("升级为有限氧化还原体系，恢复可达铁矿库存并加入 Na、K 明矾石研究端元")
        self.redox.setToolTip("独立守恒 H、O、Fe 和总 S，不设固定 pe 或氧库。有可达钛铁矿时加入 Ti 和金红石。隔离库存保持原样。")
        if table.get('balance_basis'):
            from frreact_core.geochemistry.v250.gem_redox import HIGH_T_NOTE
            box.addWidget(plain("有限氧化还原 · O 独立守恒 · Ti 仅在固相间转化 · Na/K 明矾石为研究端元"))
            box.addWidget(plain(HIGH_T_NOTE))
        elif not isinstance(resolved, dict) and model.get('sample') in ('34R','49R','53R','55R','57R'):
            box.addWidget(self.redox)
        self.activity = QComboBox()
        self.activity.addItem('THelgeson · NaCl 背景（受支持）','NaCl')
        # Non-NaCl Helgeson variants have no supported decision/compiler path;
        # keep the choice visible as a disabled explanation rather than a silent fallback.
        self.activity.addItem('其他背景/活度模型：缺少参数与生成能力（不可选）','-')
        self.activity.model().item(1).setEnabled(False)
        self.activity.setCurrentIndex(max(0, self.activity.findData(model['background'])))
        box.addWidget(self.activity)
        from geochemistry.v250 import gem_numerics
        self.numerics = QComboBox()
        self.numerics.addItem('数值控制 · 原精化规则','strict')
        self.numerics.addItem('数值控制 · 放宽线性精化和孔容搜索（试用）',gem_numerics.BOUNDED)
        self.numerics.setCurrentIndex(int(gem_numerics.bounded(model)))
        self.numerics.setToolTip('新修订试用。相对修正与残差 1e−10，已用空间余量上限为可用量的 1e−8。'
                                 '体积不得越界，守恒、相稳定性及冷读检查仍生效。')
        box.addWidget(self.numerics)
        from ..core.brothers import phase_catalogue, projection_rules
        self.source = spec['gem_ct']['table']
        self.candidates = phase_catalogue(spec['gem_ct'])
        self.minerals = {m['name']:m for m in spec['minerals']}
        self.original = projection_rules(spec['gem_ct'])[0]
        self.pages = QTabWidget()
        box.addWidget(self.pages,1)
        choice = QWidget()
        self.pages.addTab(choice,"组分和候选相")
        lists = QHBoxLayout(choice)
        elements = {k for r in self.source['species'] for k in r['atoms'] if k!='O' or table.get('balance_basis')}
        from geochemistry.v250 import gem_design as gd
        _, film_phases = gd.film_and_stock_phases(spec['gem_ct'])
        locked_phases = set(film_phases)
        self.groups = []
        for title,items,current in [('独立组分 · 电荷 Zz 自动加入',sorted(elements),model['components'][1:]),
                                    ('纯矿物及端元',self.candidates,model['phases'])]:
            group = QVBoxLayout()
            lists.addLayout(group)
            group.addWidget(QLabel(title))
            view = QListWidget()
            group.addWidget(view)
            self.groups.append(view)
            for k in items:
                item = QListWidgetItem(k,view)
                item.setCheckState(Qt.Checked if k in current else Qt.Unchecked)
                if k in ('H','O') or k in locked_phases:
                    item.setFlags(item.flags() & ~Qt.ItemIsUserCheckable)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok|QDialogButtonBox.Cancel)
        provider = (f"Reaktoro {self.source['version']}"
                    if self.source_id == 'gems:supcrtbl'
                    else f"{self.source_label} {self.source['version']}")
        self.phase_table = self._page("端元与沉淀位点",
            "纯相 · 化学式按原子数给出。位点列为 CT 原标签 → 模型分区。重新选回的相从零库存开始，采用原投影权限。"
            f"\n体积来源 {self.source['database']} · {provider} · "
            f"{self.source['T_K']-273.15:g} °C / {self.source['P_Pa']/1e6:g} MPa。"
            f"来源 {self.source_id} · 分支 {'—' if self.source_branch is None else self.source_branch}"
            f" · 模板指纹 {self.source_fingerprint or '—'}。更改温压后请生成并复核。",
            ['端元','状态','化学式','原生 DC','初始 mol','沉淀位点','cm³/mol','g/cm³','体积模型'])
        self.bulk_table = self._page("水与固体组分",
            "供液按 mol/kg 水列示，原岩为可反应库存（mol）。"
            f"模型 DBR 模板取一份 {self.first_fluid} 水加固体；"
            f"{self.initial_fluid} 定义初始水，实际 A0 按各格孔容单独建立。"
            + ("\nO 独立守恒，价态列仅作还原当量参照。Zz 为电荷约束。" if table.get('balance_basis')
               else "\nO 由价态折算。Zz 为电荷约束（mol eq）。空栏表示配方未列入。"),
            ['IC','价态',*self._fluid_headers(),'原岩','模型 DBR 模板'])
        point = QHBoxLayout()
        box.addLayout(point)
        self.temperature = QLineEdit(str(spec['temperature_C']))
        p = spec.get('pressure_Pa')
        self.absolute_pressure = QLineEdit(str(p / 1e6) if isinstance(p, (int, float)) else "")
        for label, editor in (("初始温度 °C", self.temperature), ("初始绝压 MPa", self.absolute_pressure)):
            point.addWidget(QLabel(label))
            point.addWidget(editor, 1)
            editor.textChanged.connect(self._point_changed)
        self.sync_stages = QCheckBox("将全部阶段改为该温压（逐项预览）")
        self.sync_stages.setToolTip("默认保留各阶段实际温压（含继承值）；仅在明确勾选后逐项预览并批量改写。")
        self.sync_stages.toggled.connect(self._dependencies)
        point.addWidget(self.sync_stages)
        self.review = QPlainTextEdit()
        self.review.setReadOnly(True)
        self.review.setMaximumHeight(180)
        box.addWidget(self.review)
        self.generate = buttons.button(QDialogButtonBox.Ok)
        self.generate.setText("生成并回读")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        for view in self.groups:
            view.itemChanged.connect(self._dependencies)
        self._dependencies()
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        box.addWidget(buttons)
        self.resize(920,690)

    def _fluid_roles(self):
        model = self.spec['gem_ct']['model']
        solutions = self.spec.get('solutions') or {}
        stages = self.spec.get('stages') or []
        generic = bool(model.get('generic_ct') or model.get('generic_grid')
                       or model.get('source_capabilities'))
        if generic:
            # Generic models declare their actual initial fluid; never fall back
            # to a legacy fixed name such as W or infer missing explicit keys.
            from geochemistry.v250 import gem_design as gd
            plan_waters = (self.spec.get('gem_ct') or {}).get('waters') or solutions
            initial = gd.initial_water_key(model, plan_waters)
            first = gd.first_feed_key(model, plan_waters)
            if initial not in solutions:
                raise ValueError('模型缺少有效的初始水配方')
            if first not in solutions:
                raise ValueError('模型缺少有效的首次供液配方')
            return initial, first, stages
        initial = model.get('initial_water') or model.get('initial_bath')
        if initial not in solutions:
            if 'W' in solutions:
                initial = 'W'
            elif stages and stages[0].get('fluid') in solutions:
                initial = stages[0]['fluid']
            elif solutions:
                initial = next(iter(solutions))
            else:
                raise ValueError('模型缺少初始水配方')
        first = model.get('first_feed')
        if first not in solutions:
            if stages and stages[0].get('fluid') in solutions:
                first = stages[0]['fluid']
            else:
                first = initial
        return initial, first, stages

    def _fluid_names(self):
        solutions = self.spec.get('solutions') or {}
        names = []
        preferred = ([self.first_fluid, self.initial_fluid]
                     + [s.get('fluid') for s in self.fluid_stages]
                     + list(solutions))
        for key in preferred:
            if key in solutions and key not in names:
                names.append(key)
        return names

    def _fluid_headers(self):
        return [f"{k} / 初始水" if k == self.initial_fluid else k
                for k in self._fluid_names()]

    def _point_changed(self):
        self.sync_stages.setChecked(False)
        self._dependencies()

    def _conditions(self):
        try:
            t = float(self.temperature.text())
            p = float(self.absolute_pressure.text()) * 1e6
        except ValueError:
            raise ValueError("请输入初始温度和绝对压力。") from None
        t0, t1, p0, p1 = self.window
        if not (isinstance(t, (float, int)) and isinstance(p, (float, int))
                and t0 <= t <= t1 and p0 <= p <= p1):
            if self.source_label == 'SUPCRTBL' and self.window == (250., 300., 17e6, 20e6):
                raise ValueError("初始温压超出 SUPCRTBL 已核验范围 250–300 °C、17–20 MPa 绝压。")
            raise ValueError(f"初始温压超出 {self.source_label} 已核验编译范围 "
                             f"{t0:g}–{t1:g} °C、{p0/1e6:g}–{p1/1e6:g} MPa 绝压。")
        stages = deepcopy(self.spec['stages'])
        summary = []
        preview = []
        for i, stage in enumerate(stages, 1):
            old_t = stage.get("temperature_C", self.spec.get("temperature_C"))
            old_p = stage.get("pressure_Pa", self.spec.get("pressure_Pa"))
            pressure_inherited = "pressure_Pa" not in stage or stage.get("pressure_Pa") is None
            name = f"{i} {stage.get('fluid', '')}"
            if not (isinstance(old_t, (float, int)) and isinstance(old_p, (float, int))):
                raise ValueError(f"阶段 {name} 温压不完整，请返回实验设计器核对。")
            if self.sync_stages.isChecked():
                stage.update(temperature_C=t, pressure_Pa=p)
                new_t, new_p = t, p
                change = f"{old_t:g} °C / {old_p/1e6:g} MPa → {new_t:g} °C / {new_p/1e6:g} MPa"
            else:
                if not (isinstance(old_t, (float, int)) and isinstance(old_p, (float, int))
                        and t0 <= old_t <= t1 and p0 <= old_p <= p1):
                    raise ValueError(f"阶段 {name} 温压超出当前数据范围，请返回实验设计器核对。")
                # Preserve effective stage conditions even when formerly inherited.
                if old_t != t:
                    stage['temperature_C'] = old_t
                if old_p != p:
                    stage['pressure_Pa'] = old_p
                new_t, new_p = old_t, old_p
                change = f"{old_t:g} °C / {old_p/1e6:g} MPa（保持）"
            summary.append(f"{name}  {old_t:g} °C / {old_p/1e6:g} MPa")
            inherited = (" · 继承模型压力"
                         if pressure_inherited and not self.sync_stages.isChecked() else "")
            preview.append(
                f"阶段 {name}  {change}  ·  {new_t+273.15:.10g} K · "
                f"{new_p:.12g} Pa · {new_p/1e5:.10g} bar{inherited}")
        action = f"全部改为 {t:g} °C / {p/1e6:g} MPa" if self.sync_stages.isChecked() else "保持原温压"
        point = (f"初始点  {t+273.15:.10g} K · {p:.12g} Pa 绝压 · "
                 f"{p/1e6:g} MPa · {p/1e5:.10g} bar")
        plan = self.spec.get('gem_ct') or {}
        table = plan.get('table') or {}
        hyd = ((plan.get('physical') or {}).get('config') or {}).get('hydraulics') or {}
        boundary = self.spec.get('boundary') or ((plan.get('initial') or {}).get('boundary') or {})
        drive = boundary.get('pressure_drop_Pa')
        if not isinstance(drive, (float, int)):
            drive = hyd.get('delta_p_Pa')
        drive_text = (f"{float(drive):.12g} Pa" if isinstance(drive, (float, int))
                      else "未设定（边界流量/达西压差另算）")
        table_p = table.get('P_Pa')
        table_t = table.get('T_K')
        ref_text = (f"{float(table_p)/1e6:g} MPa / {float(table_t):.10g} K（已存表头，生成时随初始点重建）"
                    if isinstance(table_p, (float, int)) and isinstance(table_t, (float, int))
                    else "导出表头 P/T（生成时重建）")
        semantics = (
            f"压力语义  地层绝压 {p/1e6:g} MPa（{p:.12g} Pa / {p/1e5:.10g} bar） · "
            f"热力学参考压 {ref_text} · 水力驱动压差 {drive_text} · "
            "孔容约束乘子 λ J/m³（共享孔容约束辅助变量，不是压力输入）")
        solution = (self.spec.get('solutions') or {}).get(self.initial_fluid, {})
        comps = solution.get('composition') or {}
        rock_mol = sum(float(m.get('inventory_mol') or 0)
                       for m in self.spec.get('minerals') or [])
        quantities = (
            f"数量单位  水配方 {self.initial_fluid} {len(comps)} 项 · mol/kg 水；"
            f"原岩 {len(self.spec.get('minerals') or [])} 相 · {rock_mol:.10g} mol；"
            "域体积/孔容 m³；温度 °C + 273.15 = K；压力 MPa × 1e6 = Pa，Pa / 1e5 = bar")
        heading = ("阶段" + action + "。" +
                   ("逐项预览：" if self.sync_stages.isChecked() else "原设定："))
        return t, p, stages, "\n".join([
            point, semantics, quantities, heading, *preview])

    def generation_spec(self):
        t, p, stages, _ = self._conditions()
        return dict(self.spec, temperature_C=t, pressure_Pa=p, stages=stages)

    def _page(self,title,note,headings):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(plain(note))
        table = QTableWidget(0,len(headings))
        table.setHorizontalHeaderLabels(headings)
        table.verticalHeader().hide()
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setAlternatingRowColors(True)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        layout.addWidget(table)
        self.pages.addTab(page,title)
        return table

    @staticmethod
    def _fill(table,rows):
        table.setRowCount(len(rows))
        for i,row in enumerate(rows):
            for j,text in enumerate(row):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                table.setItem(i,j,item)

    def _preview(self,axes,phases):
        from ..core.brothers import ALIASES
        from geochemistry.v250.gem_aqueous import oxygen
        rows = {r['key']:r for r in self.source['species']}
        labels = self.spec['gem_ct']['initial']['label_to_slot']
        aliases = self.spec['gem_ct']['model'].get('phase_aliases')
        if aliases is None:
            aliases = ALIASES
        rock = {}
        minerals = []
        for key in self.candidates:
            rec = rows[key]
            m = self.minerals.get(key)
            amount = m['inventory_mol'] if m else 0.
            v = rec['V_m3_mol']*1.e6
            order = 'K Na Ca Mg Fe Al Si S Cl O H'.split()
            atoms = rec['atoms']
            keys = sorted(atoms,key=lambda k:order.index(k) if k in order else len(order))
            formula = ''.join(k+('' if atoms[k]==1 else f'{atoms[k]:g}') for k in keys)
            status = '未选'
            sites = []
            if key in phases:
                status = '选回' if not m else ('仅溶解' if m['permission']=='dissolve_only' else '平衡')
                for mat in self.spec['materials']:
                    label = str(mat['label'])
                    if m:
                        rule = mat['phase_rules'][key]
                    else:
                        mapped = aliases.get(key,key)
                        rule = (self.original[label].get(mapped)
                                or self.original[label].get(key)
                                or dict(site=None))
                    if status!='仅溶解' and rule['site'] is not None:
                        sites.append(label+'→'+str(labels[label]))
                if amount:
                    for atom,n in rec['atoms'].items():
                        if atom!='O' or self.source.get('balance_basis'):
                            rock[atom] = rock.get(atom,0.)+n*amount
            minerals.append([key,status,formula,rec['label'],f'{amount:.7g}',', '.join(sites) or '—',
                             f'{v:.6g}',f"{1000*rec['mass_kg_mol']/v:.5g}",rec['model']])
        self._fill(self.phase_table,minerals)
        valence = self.source['valence']
        solutions = self.spec['solutions']
        names = self._fluid_names()
        waters = [solutions[k]['composition'] for k in names]
        totals = dict(solutions[self.first_fluid]['composition'])
        for k,n in rock.items():
            totals[k] = totals.get(k,0.)+n
        columns = [*waters,rock,totals]
        keys = sorted(axes.union(*columns))
        body = [[k if k in axes else k+' 缺',str(valence.get(k,'?')),
                 *[f'{c[k]:.9g}' if k in c else '' for c in columns]] for k in keys]
        if not self.source.get('balance_basis'):
            body.append(['O','−2',*[f'{oxygen(valence,c):.9g}' if set(c)<=set(valence) else '待核对' for c in columns]])
        body.append(['Zz','—',*['0']*len(columns)])
        headers = (['IC','价态'] + self._fluid_headers()
                   + ['原岩','模型 DBR 模板'])
        self.bulk_table.setHorizontalHeaderLabels(headers)
        self._fill(self.bulk_table,body)

    def _dependencies(self):
        axes,phases = map(set,self.choices())
        spec = self.spec
        rows = spec['gem_ct']['table']['species']
        atoms = {r['key']:set(r['atoms'])-(set() if self.source.get('balance_basis') else {'O'}) for r in rows}
        aqueous = [r for r in rows if r['state']=='Aqueous']
        excluded = [r['label'] for r in aqueous if atoms[r['key']]-axes]
        errors = []
        self._preview(axes,phases)
        def missing(name,keys):
            if set(keys)-axes:
                errors.append(name+' 缺 '+', '.join(sorted(set(keys)-axes)))
        for tag,w in spec['solutions'].items():
            missing(tag+' 供液'+('及初始水' if tag==self.initial_fluid else ''),w['composition'])
            if 'H' not in w['composition'] or 'Cl' not in w['composition']:
                errors.append(tag+' 供液需提供 H 和 Cl 以生成水相并计算氯度')
            for k,v in w['composition'].items():
                if not 0<v<float('inf'):
                    errors.append(f'{tag} 供液的 {k} 须为正数，无库存请移除该项')
        totals = set(spec['solutions'][self.first_fluid]['composition'])
        for k in self.candidates:
            if k in phases:
                missing('端元 '+k,atoms[k])
        for m in spec['minerals']:
            k = m['name']
            if m['inventory_mol']:
                totals.update(atoms[k])
                if k not in phases:
                    errors.append(f"{k} 仍有 {m['inventory_mol']:.6g} mol，请先在矿物表核对库存")
        if axes-totals:
            errors.append(f'{self.first_fluid} 水与原岩未提供 '+', '.join(sorted(axes-totals)))
        try:
            schedule = self._conditions()[3]
        except ValueError as exc:
            schedule = str(exc)
            errors.append(schedule)
        self.generate.setEnabled(not errors)
        lines = [f"可用水相物种 {len(aqueous)-len(excluded)}/{len(aqueous)} · 已选固相 {len(phases)}"]
        if schedule not in errors:
            lines.append(schedule)
        if errors:
            lines.extend(errors)
        if excluded:
            lines.append('缺组分而排除的物种  '+', '.join(excluded))
        self.review.setPlainText('\n'.join(lines))

    def choices(self):
        return [[v.item(i).text() for i in range(v.count()) if v.item(i).checkState()==Qt.Checked]
                for v in self.groups]
