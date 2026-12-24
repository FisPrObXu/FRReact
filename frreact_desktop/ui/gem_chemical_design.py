"""Independent chemical design in the common source picker."""
import json
import math
from pathlib import Path
import uuid

from geochemistry.v250 import gem_models

from PySide6.QtCore import Qt, QThread, Signal, QSignalBlocker
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QGridLayout,
    QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
    QPlainTextEdit, QPushButton, QTabWidget, QVBoxLayout, QWidget, QTableWidget,
    QTableWidgetItem, QDialogButtonBox, QInputDialog,
)

from ..core.gem_chemical_design import Catalogue, _legacy_to_v2
from ..core.modeling_decisions import AQUEOS, GAS_EOS
from ..core.gem_mines_workflow import _pairs

PERIODS = [
    "H . . . . . . . . . . . . . . . . He",
    "Li Be . . . . . . . . . . B C N O F Ne",
    "Na Mg . . . . . . . . . . Al Si P S Cl Ar",
    "K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr",
    "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe",
    "Cs Ba . Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn",
    "Fr Ra . Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og",
    ". . La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu",
    ". . Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr",
]


class _CellRun(QThread):
    def __init__(self, args, parent):
        super().__init__(parent)
        self.args = args
        self.message = ""

    def run(self):
        from ..core import gem_design_cell as bridge
        try:
            summary = bridge.run_design_cell(*self.args)
            self.message = bridge.describe(summary) + "\n工作目录 " + str(self.args[-1])
        except Exception as exc:
            self.message = "原生单格核验失败 " + str(exc)


class GemChemicalDesign(QDialog):
    def __init__(self, entry, parent=None, *, project_id=None,
                 system_root=None, project_root=None):
        super().__init__(parent)
        self.entry = entry
        self.catalogue = Catalogue(entry)
        self.worker = None
        self.gas_parameters = None
        self.system_ref = None
        self.project_id = project_id
        self.system_root = system_root
        self.project_root = project_root
        self.setWindowTitle("独立化学体系 · GEMS3K")
        self.resize(1120, 720)
        self.box = QVBoxLayout(self)
        src = self.catalogue.source
        label = QLabel("   ·   ".join(filter(None, [src["id"], src["branch"], "化学草稿"])))
        label.setToolTip(self.catalogue.version + "\n" + src["path"] + "\n" + src["sha256"])
        self.box.addWidget(label)
        self.tabs = QTabWidget()
        self.box.addWidget(self.tabs, 1)
        self._elements_page()
        self._species_page()
        self._models_page()
        self._cell_page()
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.box.addWidget(self.status)
        self.actions = QWidget()
        bar = QHBoxLayout(self.actions)
        bar.setContentsMargins(0, 0, 0, 0)
        self.box.addWidget(self.actions)
        self._button(bar, "打开草稿…", self._load)
        self._button(bar, "另存草稿…", self._save)
        self._button(bar, "载入来源示例…", self._example)
        self._button(bar, "保存到化学体系库…", self._save_system_library)
        self._button(bar, "用于当前项目…", self._use_in_project)
        self._button(bar, "查看与项目的差异…", self._show_project_diff)
        self.ct_button = self._button(bar, "空间耦合映射预检…", self._open_ct_mapping)
        bar.addStretch()
        self.back = self._button(bar, "上一步", lambda: self.tabs.setCurrentIndex(self.tabs.currentIndex()-1))
        self.next = self._button(bar, "下一步", lambda: self.tabs.setCurrentIndex(self.tabs.currentIndex()+1))
        self._button(bar, "关闭", self.reject)
        self.tabs.currentChanged.connect(self._navigation)
        self._navigation(0)
        self.apply(self.catalogue.draft())

    @staticmethod
    def _button(layout, label, callback):
        b = QPushButton(label)
        b.setAutoDefault(False)
        b.clicked.connect(callback)
        layout.addWidget(b)
        return b

    def _page(self, title):
        w = QWidget()
        self.tabs.addTab(w, title)
        return QVBoxLayout(w)

    def _navigation(self, index):
        self.back.setEnabled(index > 0)
        self.next.setEnabled(index < self.tabs.count()-1)

    def _elements_page(self):
        page = self._page("1  相类型与独立组分")
        row = QHBoxLayout()
        page.addLayout(row)
        self.phases = {}
        for key, label in [("aqueous", "水相"), ("solid", "矿物相")]:
            box = self.phases[key] = QCheckBox(label)
            box.toggled.connect(self.refresh)
            row.addWidget(box)
        gas = self.phases["gas"] = QCheckBox("独立气相")
        gas.setEnabled(any(c != "-" for c in self.catalogue.supported_gas_codes))
        gas.setToolTip("启用后在模型页选择 off/I/P/7 气相 EOS；来源无气相记录时不可选"
                       if not gas.isEnabled() else
                       "启用后在模型页选择理想/PRSV/PR78 EOS 与参数集")
        gas.toggled.connect(self._on_gas_phase_toggled)
        row.addWidget(gas)
        row.addStretch()
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索组分符号")
        self.search.textChanged.connect(self._find_element)
        row.addWidget(self.search)
        self._button(row, "清空组分", self.clear_elements)
        grid = QGridLayout()
        grid.setSpacing(3)
        page.addLayout(grid)
        self.elements = {}

        def add(symbol, i, j):
            b = self.elements[symbol] = QPushButton(symbol)
            b.setCheckable(True)
            b.setAutoDefault(False)
            b.setMinimumWidth(35)
            b.setEnabled(symbol in self.catalogue.elements)
            b.setToolTip("点击选择或取消" if b.isEnabled() else "此来源没有该独立组分")
            b.setStyleSheet("QPushButton:checked {background:#136650;color:white;font-weight:bold;}"
                            "QPushButton:disabled {color:#808080;background:#ececec;}"
                            'QPushButton[hit="true"] {border:2px solid #cd7900;}')
            b.toggled.connect(self.refresh)
            grid.addWidget(b, i, j)
        for i, line in enumerate(PERIODS):
            for j, symbol in enumerate(line.split()):
                if symbol != ".":
                    add(symbol, i, j)
        for idx, symbol in enumerate(sorted(self.catalogue.elements - self.elements.keys())):
            add(symbol, 9+idx//18, idx % 18)
        self.selection = QLabel()
        self.selection.setWordWrap(True)
        page.addWidget(self.selection)
        page.addStretch()

    def _find_element(self, text):
        for symbol, b in self.elements.items():
            b.setProperty("hit", bool(text.strip()) and symbol.lower().startswith(text.strip().lower()))
            b.style().unpolish(b)
            b.style().polish(b)

    def clear_elements(self):
        for b in self.elements.values():
            with QSignalBlocker(b):
                b.setChecked(False)
        self.refresh()

    def _species_page(self):
        page = self._page("2  水相物种与矿物")
        note = QLabel("水相留空时由原生引擎按组分生成。逐项勾选表示限定物种，须通过精确读回验证。"
                      "修改组分会保留并标记冲突项，可取消或补选所缺组分。")
        note.setWordWrap(True)
        page.addWidget(note)
        row = QHBoxLayout()
        page.addLayout(row)
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("搜索物种、相名、化学式或记录键")
        self.filter.textChanged.connect(self._filter)
        row.addWidget(self.filter)
        self.available = QCheckBox("仅看可用与已选")
        self.available.toggled.connect(self._filter)
        row.addWidget(self.available)
        pair = QHBoxLayout()
        page.addLayout(pair, 1)
        self.items, self.counts = {}, {}
        for group in self.catalogue.rows:
            col = QVBoxLayout()
            pair.addLayout(col)
            self.counts[group] = QLabel()
            col.addWidget(self.counts[group])
            view = QListWidget()
            col.addWidget(view)
            view.setUniformItemSizes(True)
            self.items[group] = {}
            for record in self.catalogue.rows[group]:
                item = QListWidgetItem(view)
                self.items[group][record.key] = item
                item.setCheckState(Qt.Unchecked)
            view.itemChanged.connect(self.refresh)

    def _filter(self, *_):
        text = self.filter.text().strip().casefold()
        for items in self.items.values():
            for item in items.values():
                unavailable = not (item.flags() & Qt.ItemIsEnabled)
                item.setHidden((self.available.isChecked() and unavailable)
                               or text not in item.toolTip().casefold())

    def _models_page(self):
        page = self._page("3  温压、活度与 EOS")
        form = QFormLayout()
        page.addLayout(form)
        self.temperature, self.pressure = QLineEdit(), QLineEdit()
        self.activity, self.eos = QComboBox(), QComboBox()
        self.aqueous_params = QLineEdit()
        self.aqueous_background = QLineEdit()
        self.aqueous_background.setReadOnly(True)
        self.aqueous_params.setToolTip("原生 PMc[0:5] 五项 JSON 列表；可按模型约束编辑")
        for label, edit in [("温度 °C", self.temperature), ("绝对压力 MPa", self.pressure)]:
            form.addRow(label, edit)
            edit.textChanged.connect(self.refresh)
        form.addRow("水相活度模型", self.activity)
        self.activity.setPlaceholderText("请明确选择")
        for code, desc in AQUEOS.items():
            self.activity.addItem(code + " · " + desc["name"], code)
        self.activity.currentIndexChanged.connect(self._on_activity_changed)
        self.aqueous_params.textChanged.connect(self.refresh)
        form.addRow("水相参数 PMc[0:5]", self.aqueous_params)
        form.addRow("活度背景 / 模式", self.aqueous_background)
        form.addRow("气相 EOS", self.eos)
        self.eos.setPlaceholderText("独立气相关闭")
        for code, desc in GAS_EOS.items():
            self.eos.addItem(code + " · " + desc["name"], code)
        self.eos.currentIndexChanged.connect(self._on_eos_changed)
        self.gas_param_label = QLabel()
        self.gas_param_label.setWordWrap(True)
        form.addRow("气相参数集", self.gas_param_label)
        pbar = QHBoxLayout()
        page.addLayout(pbar)
        self._button(pbar, "导入参数集…", self._import_parameter_set)
        self._button(pbar, "导出水相参数集…", lambda: self._export_parameter_set("aqueous"))
        self._button(pbar, "导出气参数集…", lambda: self._export_parameter_set("gas_eos"))
        self._button(pbar, "独立数值自检", self._parameter_selfcheck)
        self.eos_note = QLabel()
        self.eos_note.setWordWrap(True)
        page.addWidget(self.eos_note)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        page.addWidget(self.details, 1)

    def _cell_page(self):
        page = self._page("4  单格配方与核验")
        self.recipe, self.output = QPlainTextEdit(), QPlainTextEdit()
        self.output.setReadOnly(True)
        self.recipe.textChanged.connect(self.refresh)
        page.addWidget(self.recipe, 1)
        bar = QHBoxLayout()
        page.addLayout(bar)
        self._button(bar, "按当前选择新建配方…", self._bulk)
        self._button(bar, "检查配方与选择", self.check_cell)
        self.run_button = self._button(bar, "隔离编译与读回…", self._run)
        page.addWidget(self.output, 1)

    def _bulk(self):
        try:
            d = self.draft()
            issues = self.catalogue.issues(d)
            if issues:
                raise ValueError("\n".join(issues))
            dialog = _Bulk(self.catalogue, d, self)
            if dialog.exec() == QDialog.Accepted:
                self.recipe.setPlainText(json.dumps(dialog.result_recipe, indent=2, ensure_ascii=False))
        except ValueError as exc:
            self.output.setPlainText(str(exc))

    def _parse_params(self, strict=True):
        text = self.aqueous_params.text().strip()
        if not text:
            if strict:
                raise ValueError("请填写水相活度参数 PMc[0:5] JSON 列表")
            return []
        try:
            vals = json.loads(text)
        except (ValueError, TypeError):
            if strict:
                raise ValueError("水相活度参数须为 JSON 五项数值列表，如 [0.03, 3.72, 1, 1, 1]")
            return []
        if (not isinstance(vals, list) or len(vals) != 5
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in vals)):
            if strict:
                raise ValueError("水相活度参数须为 5 项有限数值")
            return []
        return vals

    def draft(self, strict=True):
        def number(editor, scale, minimum):
            text = editor.text().strip()
            if not text:
                return None
            try:
                value = float(text) * scale
                if math.isfinite(value) and value > minimum:
                    return value
            except ValueError:
                pass
            if strict:
                raise ValueError("请核对温度与绝压，温度须高于绝对零度且绝压为正")
            return None

        d = self.catalogue.draft()
        for key, boxes in [("elements", self.elements), ("phase_classes", self.phases)]:
            d[key] = [name for name, b in boxes.items() if b.isChecked()]
        for group, items in self.items.items():
            d[group] = [k for k, item in items.items() if item.checkState() == Qt.Checked]
        d.update(
            temperature_C=number(self.temperature, 1, -273.15),
            pressure_Pa=number(self.pressure, 1e6, 0),
            aqueous_model=self.activity.currentData(),
            aqueous_params=self._parse_params(strict),
            aqueous_background=self.aqueous_background.text().strip() or None,
            aqueous_mode="SIA",
            gas_eos=self.eos.currentData() or "-",
            gas_parameters=json.loads(json.dumps(self.gas_parameters))
                if self.gas_parameters is not None else None)
        return d

    def apply(self, d, recipe_text=""):
        if isinstance(d, dict) and d.get("schema") == "frreact.gem-chemical-design/1":
            d = _legacy_to_v2(self.catalogue, d)
        self.catalogue.validate(d)
        self._loading = True
        try:
            for key, boxes in [("elements", self.elements), ("phase_classes", self.phases)]:
                for name, box in boxes.items():
                    box.setChecked(name in d[key])
            for group, items in self.items.items():
                for key, item in items.items():
                    item.setCheckState(Qt.Checked if key in d[group] else Qt.Unchecked)
            for edit, key, factor in [(self.temperature, "temperature_C", 1),
                                      (self.pressure, "pressure_Pa", 1e6)]:
                edit.setText("" if d[key] is None else str(d[key]/factor))
            self.activity.setCurrentIndex(
                self.activity.findData(d["aqueous_model"]) if d["aqueous_model"] else -1)
            self.aqueous_params.setText(json.dumps(d["aqueous_params"]))
            self.aqueous_background.setText(d.get("aqueous_background") or "")
            self.gas_parameters = (json.loads(json.dumps(d["gas_parameters"]))
                                   if d.get("gas_parameters") is not None else None)
            self.eos.setCurrentIndex(self.eos.findData(d["gas_eos"]))
            self.recipe.setPlainText(recipe_text)
            self.filter.clear()
            self.search.clear()
        finally:
            self._loading = False
        self.refresh()

    def _activity_selectable(self, d, code):
        if code not in self.catalogue.supported_aqueous_codes:
            return False, self.catalogue.aqueous_descriptor(code)["source_reason"]
        if "aqueous" not in d["phase_classes"]:
            return False, "请先启用水相相类"
        desc = self.catalogue.aqueous_descriptor(code)
        probe = dict(d, aqueous_model=code,
                     aqueous_params=list(desc.get("default_params") or []),
                     aqueous_background=self.catalogue.default_background_for(code))
        reason = self.catalogue.model_reason(probe, code)
        return (not reason), (reason or f"支持 {code}/{desc['name']}，参数与原生读回见详情")

    def _on_activity_changed(self, *_):
        if getattr(self, "_loading", True):
            return
        code = self.activity.currentData()
        if code:
            desc = self.catalogue.aqueous_descriptor(code)
            self._loading = True
            try:
                self.aqueous_params.setText(json.dumps(
                    list(desc.get("default_params") or [])))
                self.aqueous_background.setText(
                    self.catalogue.default_background_for(code))
            finally:
                self._loading = False
        self.refresh()

    def _on_gas_phase_toggled(self, checked):
        if getattr(self, "_loading", True):
            return
        if checked:
            code = self.eos.currentData()
            if code in (None, "-"):
                code = next((c for c in self.catalogue.supported_gas_codes if c != "-"), None)
            if code is None:
                with QSignalBlocker(self.phases["gas"]):
                    self.phases["gas"].setChecked(False)
                code = "-"
            with QSignalBlocker(self.eos):
                self.eos.setCurrentIndex(self.eos.findData(code))
            if code != "-" and self.gas_parameters is not None:
                model = (self.gas_parameters.get("payload") or {}).get("model")
                if model != code:
                    self.gas_parameters = None
        else:
            with QSignalBlocker(self.eos):
                self.eos.setCurrentIndex(self.eos.findData("-"))
            self.gas_parameters = None
        self.refresh()

    def _on_eos_changed(self, *_):
        if getattr(self, "_loading", True):
            return
        code = self.eos.currentData() or "-"
        with QSignalBlocker(self.phases["gas"]):
            if code == "-":
                self.phases["gas"].setChecked(False)
                self.gas_parameters = None
            elif self.phases["gas"].isEnabled():
                self.phases["gas"].setChecked(True)
        if code != "-" and self.gas_parameters is not None:
            model = (self.gas_parameters.get("payload") or {}).get("model")
            if model != code:
                self.gas_parameters = None
        self.refresh()

    def refresh(self, *_):
        if getattr(self, "_loading", True):
            return
        d = self.draft(strict=False)
        self.selection.setText("已选 " + ("、".join(d["elements"]) or "0 个组分"))
        selected = set(d["elements"])
        for group, phase, title in [("aqueous_species", "aqueous", "水相物种"),
                                    ("minerals", "solid", "矿物")]:
            n = 0
            for record in self.catalogue.rows[group]:
                item = self.items[group][record.key]
                reason = self.catalogue.restriction(record, phase in d["phase_classes"], selected)
                checked = item.checkState() == Qt.Checked
                n += not reason
                with QSignalBlocker(item.listWidget()):
                    enabled = checked or not reason
                    flags = Qt.ItemIsSelectable | Qt.ItemIsUserCheckable
                    item.setFlags(flags | Qt.ItemIsEnabled if enabled else flags)
                    item.setText(("⚠ " if reason and checked else "") + record.label +
                                 "   " + (reason or record.formula))
                    item.setToolTip("\n".join(x for x in [record.key, record.label, record.formula,
                                                          record.note, reason] if x))
            self.counts[group].setText(f"{title}    已选 {len(d[group])}   可用 {n}/{len(self.items[group])}")
        self._filter()
        lines = [
            "来源单格能力：水相 " + "/".join(self.catalogue.supported_aqueous_codes) +
            "；气相 " + "/".join(self.catalogue.supported_gas_codes) +
            "；参数集可编辑/导入/导出/冷读回",
        ]
        if self.catalogue.gemsdb:
            lines.append(
                f"GEMBASE profile {self.catalogue.profile} · {self.catalogue.title} · "
                f"许可证状态 {self.catalogue.license_status}")
            lines.extend("来源边界: " + gap for gap in self.catalogue.gaps)
        for i, code in enumerate(AQUEOS):
            ok, tip = self._activity_selectable(d, code)
            item = self.activity.model().item(i)
            item.setEnabled(ok)
            item.setToolTip(tip)
            lines.append(f"{code} · {AQUEOS[code]['name']}   {tip}")
        model = d.get("aqueous_model")
        try:
            eff = self.catalogue.activity_contract_for(d)
            expected_bg = eff["background"]
            if self.aqueous_background.text() != expected_bg:
                with QSignalBlocker(self.aqueous_background):
                    self.aqueous_background.setText(expected_bg)
            lines.extend([
                "水相已选：" + f"{eff['code']}/{eff['name']} 原生 {eff['native_key']} "
                f"sMod {eff['sMod']} 背景 {eff['background']} 模式 {eff['mode']}",
                "参数集 PMc=" + json.dumps(eff["params"]) +
                " sha256=" + self.catalogue.aqueous_parameter_set(d)["sha256"][:16] + "…",
            ])
            lines.extend("警告: " + w for w in eff.get("parameter_warnings", []))
            if eff.get("warning"):
                lines.append("经验模型适用性: " + eff["warning"])
            lines.append("参数有效范围: " + json.dumps(eff.get("validity") or {}, ensure_ascii=False))
        except ValueError as exc:
            lines.append("水相参数/模型待修正: " + str(exc))
        gas_ok = any(c != "-" for c in self.catalogue.supported_gas_codes)
        if hasattr(self, "eos"):
            self.eos.setEnabled(bool(gas_ok and "gas" in d["phase_classes"]))
            for i, code in enumerate(GAS_EOS):
                item = self.eos.model().item(i)
                supported = code in self.catalogue.supported_gas_codes
                extra = ("需启用独立气相相类" if code != "-" and "gas" not in d["phase_classes"]
                         else self.catalogue.gas_descriptor(code)["source_reason"])
                item.setEnabled(supported)
                item.setToolTip(extra or f"原生 {self.catalogue.gas_descriptor(code).get('key')}")
        code = d.get("gas_eos") or "-"
        desc = self.catalogue.gas_descriptor(code)
        if code == "-":
            lines.append("独立气相：关闭（不读取 EOS 参数；水相溶解挥发分与元素预算保留）")
            self.gas_param_label.setText("关闭")
            self.eos_note.setText("独立气相已关闭，EOS 不参与计算。"
                                  + ("本来源无气相/流体记录，仅支持关闭。"
                                     if not gas_ok else "可勾选独立气相相类并选择 I/P/7。"))
        else:
            lines.append(
                f"气相较选 {code}/{desc.get('name')}：原生 {desc.get('key')} "
                f"sMod {desc.get('sMod')} 相 {desc.get('phase_name')} "
                f"LsMod {desc.get('LsMod')} DMc={desc.get('requires_dmc')} "
                f"混合规则 {desc.get('mixing_rule')}")
            lines.append("气相有效范围: " + json.dumps(
                gem_models.GAS.get(code, {}).get("validity", {}), ensure_ascii=False))
            lines.extend("警告: " + w for w in self.catalogue.gas_warnings(
                d, (d["temperature_C"] + 273.15) if d["temperature_C"] is not None else None,
                d["pressure_Pa"]))
            if self.gas_parameters is not None:
                model = (self.gas_parameters.get("payload") or {}).get("model")
                sha = self.gas_parameters.get("sha256", "")[:16]
                self.gas_param_label.setText(f"已导入参数集 {model} sha256={sha}…")
                lines.append(f"气相参数集: model={model} sha256={self.gas_parameters.get('sha256')}")
            elif code == "I":
                self.gas_param_label.setText("理想气体无需 DMc（空参数集）")
            else:
                self.gas_param_label.setText("来源数据库原生 DMc（单格运行后冻结并读回）")
            self.eos_note.setText(
                f"独立气相已启用：{code}/{desc.get('name')}；"
                "同一定义可切回关闭以验证溶解挥发分守恒。")
        issues = self.catalogue.issues(d)
        if issues:
            self.status.setText(" · ".join(issues[:3]) +
                                (f"（共 {len(issues)} 项，悬停查看）" if len(issues) > 3 else ""))
        else:
            self.status.setText("基本选择相容，请在单格页核对当前配方。草稿不代表已生成原生体系。")
        self.status.setToolTip("\n".join(issues))
        self.details.setPlainText("\n".join(lines))
        self.output.clear()
        self.run_button.setEnabled(False)

    def import_parameter_set_from(self, path):
        record = json.loads(Path(path).read_text(encoding="utf-8"))
        d = self.draft(strict=False)
        updated = self.catalogue.import_parameter_set(d, record)
        self._loading = True
        try:
            if record["kind"] == "aqueous":
                self.activity.setCurrentIndex(self.activity.findData(updated["aqueous_model"]))
                self.aqueous_params.setText(json.dumps(updated["aqueous_params"]))
                self.aqueous_background.setText(updated["aqueous_background"])
            else:
                code = updated["gas_eos"]
                if code == "-":
                    with QSignalBlocker(self.phases["gas"]):
                        self.phases["gas"].setChecked(False)
                    self.gas_parameters = None
                else:
                    with QSignalBlocker(self.phases["gas"]):
                        self.phases["gas"].setChecked(True)
                    self.gas_parameters = json.loads(json.dumps(updated["gas_parameters"]))
                with QSignalBlocker(self.eos):
                    self.eos.setCurrentIndex(self.eos.findData(code))
        finally:
            self._loading = False
        self.refresh()

    def export_parameter_set_to(self, path, kind):
        d = self.draft(strict=True)
        self.catalogue.validate(d)
        if kind == "aqueous":
            record = self.catalogue.aqueous_parameter_set(d)
        elif kind == "gas_eos":
            record = self.catalogue.gas_parameter_set(d, allow_default=True)
            if record is None:
                raise ValueError("当前气相使用来源数据库原生 DMc；请先导入参数集或运行单格冻结读回")
        else:
            raise ValueError("参数集类型须为 aqueous 或 gas_eos")
        path = Path(path)
        if path.exists() or path.is_symlink():
            raise ValueError("请使用新的文件名，保留已有参数集")
        data = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        with path.open("x", encoding="utf-8") as stream:
            stream.write(data)
        return record

    def parameter_selfcheck(self):
        d = self.draft(strict=True)
        self.catalogue.validate(d)
        tables = self.catalogue.parameter_tables(d)
        lines = ["参数集校验/独立数值自检（不调用原生求解器）"]
        if tables["errors"]:
            lines.extend("错误: " + e for e in tables["errors"])
        lines.extend("警告: " + w for w in tables["warnings"])
        aq = tables["aqueous"]
        if aq is not None:
            lines.append(f"水相参数集 {aq['payload']['model']} sha256={aq['sha256']}")
            T = (d["temperature_C"] + 273.15) if d["temperature_C"] is not None else 298.15
            P = d["pressure_Pa"] if d["pressure_Pa"] is not None else 1e5
            try:
                res = gem_models.evaluate_parameter_set(
                    aq, temperature_K=T, pressure_Pa=P,
                    x=[0.01, 0.01, 1.0],
                    species=[{"name": "Na+", "charge": 1},
                             {"name": "Cl-", "charge": -1},
                             {"name": "H2O(aq)", "charge": 0}],
                    density=997.0, epsilon=78.3)
                lines.append("水相自检数值: " + json.dumps(
                    {k: res.get(k) for k in ("model", "sMod", "Z", "pH", "gamma",
                                             "water_activity", "warnings")},
                    ensure_ascii=False)[:900])
            except Exception as exc:
                lines.append("水相自检求值失败: " + str(exc))
        gas = tables["gas"]
        if isinstance(gas, dict) and "payload" in gas:
            lines.append(f"气相参数集 {gas['payload']['model']} sha256={gas['sha256']}")
            sp = gas["payload"].get("species") or {}
            if sp:
                names = list(sp)
                x = [1.0 / len(names)] * len(names)
                T = (d["temperature_C"] + 273.15) if d["temperature_C"] is not None else 298.15
                P = d["pressure_Pa"] if d["pressure_Pa"] is not None else 1e5
                try:
                    res = gem_models.evaluate_parameter_set(
                        gas, temperature_K=T, pressure_Pa=P, x=x)
                    lines.append("气相自检数值: " + json.dumps(
                        {k: res.get(k) for k in ("model", "sMod", "x", "fugacity_coeff_mix",
                                                 "fugacity_bar", "Z", "molar_volume_cm3",
                                                 "warnings")},
                        ensure_ascii=False)[:900])
                except Exception as exc:
                    lines.append("气相自检求值失败: " + str(exc))
            else:
                lines.append("空理想气相参数集：无 DMc 可求值；需配方生成气体物种后核验")
        elif isinstance(gas, dict):
            lines.append("气相参数集状态: " + gas.get("message", str(gas)))
        text = "\n".join(lines)
        self.details.setPlainText(text)
        return text

    def _import_parameter_set(self):
        path, _ = QFileDialog.getOpenFileName(self, "导入热力学参数集", "", "JSON (*.json)")
        if path:
            try:
                self.import_parameter_set_from(path)
            except (ValueError, TypeError, OSError, RuntimeError) as exc:
                QMessageBox.warning(self, "参数集未导入", str(exc))

    def _export_parameter_set(self, kind):
        path, _ = QFileDialog.getSaveFileName(
            self, "导出参数集", f"{kind}-params.json", "JSON (*.json)")
        if path:
            try:
                self.export_parameter_set_to(path, kind)
            except (ValueError, TypeError, OSError, RuntimeError) as exc:
                QMessageBox.warning(self, "参数集未导出", str(exc))

    def _parameter_selfcheck(self):
        try:
            text = self.parameter_selfcheck()
        except (ValueError, TypeError, OSError, RuntimeError) as exc:
            text = "参数自检失败: " + str(exc)
            self.details.setPlainText(text)
        self.status.setToolTip(text)

    def save_to(self, path):
        self.catalogue.save(path, self.draft(), self.recipe.toPlainText())

    def load_from(self, path):
        self.apply(*self.catalogue.load(path))

    def _is_subset(self):
        return (self.catalogue.cap or {}).get("compiler") == "frreact.gem_supcrtbl_full"

    def _resolved_for_save(self):
        from ..core import gem_system_library as system_library
        if self.catalogue.mines or self.catalogue.gemsdb:
            return system_library._catalogue_for_source(self.catalogue.source)
        return self.catalogue, self.catalogue.verify()

    def save_to_system_library(self, system_id=None, title=None, notes="",
                               selection=None):
        """Explicitly persist this validated design into the public system library."""
        from ..core import gem_system_library as system_library
        d = self.draft(strict=True)
        self.catalogue.validate(d)
        catalogue, resolved = self._resolved_for_save()
        payload = system_library.save_system(
            d, catalogue=catalogue, resolved=resolved,
            recipe_text=self.recipe.toPlainText(), selection=selection,
            title=title, notes=notes, system_id=system_id, root=self.system_root)
        self.system_ref = dict(
            system_id=payload["system_id"], revision=payload["revision"],
            system_sha256=payload["system_sha256"],
            content_key=payload["content_key"])
        self.status.setText(
            f"已保存到化学体系库：{payload['system_id']} 修订 {payload['revision']}")
        self.status.setToolTip(
            f"公共体系内容摘要 {payload['content_key']}；项目引用与升级须显式操作")
        return payload

    def use_system_in_project(self, project_id=None):
        """Bind the saved public system revision into the current/new project."""
        from ..core import gem_system_library as system_library
        if not self.system_ref:
            raise ValueError("请先保存到化学体系库，再用于项目")
        project_id = project_id or self.project_id
        if not project_id:
            raise ValueError("请提供项目 ID")
        project = system_library.bind_project_to_system(
            project_id, self.system_ref["system_id"],
            self.system_ref["revision"], root=self.project_root,
            system_root=self.system_root)
        self.project_id = project_id
        self.status.setText(
            f"项目 {project_id} 已引用 {self.system_ref['system_id']} 修订 "
            f"{self.system_ref['revision']}；公共体系与其它项目不受影响")
        return project

    def project_diff_text(self, project_id=None, draft=None, recipe_text=None):
        """Readable comparison between current draft/recipe and project state."""
        from ..core import gem_system_library as system_library
        project_id = project_id or self.project_id
        if not project_id:
            raise ValueError("请提供项目 ID 查看差异")
        diff = system_library.project_diff_against(
            project_id, draft if draft is not None else self.draft(strict=False),
            self.recipe.toPlainText() if recipe_text is None else recipe_text,
            root=self.project_root, system_root=self.system_root)
        lines = [f"项目 {project_id} · 引用体系 {diff['base_system']['system_id']} "
                 f"修订 {diff['base_system']['revision']}",
                 "项目局部覆盖: " + (json.dumps(diff["overrides"], ensure_ascii=False)
                                     if diff["overrides"] else "无")]
        if diff["equal"]:
            lines.append("当前草稿/配方与项目有效状态一致。")
        else:
            lines.append("差异:")
            for change in diff["changes"]:
                lines.append(f"- {change['field']}: 草稿={change['draft']!r} | 项目={change['project']!r}")
        try:
            status = system_library.project_status(
                project_id, root=self.project_root, system_root=self.system_root)
            latest = system_library.list_systems(
                root=self.system_root, verify=False)
            revisions = [row["revision"] for row in latest
                         if row["system_id"] == diff["base_system"]["system_id"]]
            if revisions and max(revisions) > diff["base_system"]["revision"]:
                upgrade = system_library.preview_upgrade(
                    project_id, root=self.project_root,
                    system_root=self.system_root)
                lines.append(
                    "公共库有新修订 " + str(max(revisions)) + "，已检测到 "
                    + str(len(upgrade["changes"])) + " 项差异；"
                    "须显式确认升级，旧项目不会静默迁移。")
            if not status["source_verified"]:
                lines.append("来源核验失败: " + str(status["error"]))
        except ValueError as exc:
            lines.append("状态检查: " + str(exc))
        return "\n".join(lines)

    def _save_system_library(self):
        default = (self.system_ref or {}).get("system_id") or (
            f"{self.catalogue.source['id']} 化学体系")
        title, ok = QInputDialog.getText(
            self, "保存到化学体系库", "体系标题:", QLineEdit.Normal, default)
        if not ok:
            return
        try:
            self.save_to_system_library(title=title.strip() or None)
        except (ValueError, TypeError, OSError, RuntimeError) as exc:
            QMessageBox.warning(self, "未保存到化学体系库", str(exc))

    def _use_in_project(self):
        if not self.system_ref:
            QMessageBox.warning(self, "未用于项目", "请先保存到化学体系库")
            return
        project_id, ok = QInputDialog.getText(
            self, "用于当前项目", "项目 ID:", QLineEdit.Normal,
            self.project_id or "project")
        if not ok:
            return
        try:
            self.use_system_in_project(project_id.strip())
        except (ValueError, TypeError, OSError, RuntimeError) as exc:
            QMessageBox.warning(self, "未用于项目", str(exc))

    def _show_project_diff(self):
        project_id, ok = QInputDialog.getText(
            self, "查看与项目的差异", "项目 ID:", QLineEdit.Normal,
            self.project_id or "project")
        if not ok:
            return
        try:
            text = self.project_diff_text(project_id.strip())
        except (ValueError, TypeError, OSError, RuntimeError) as exc:
            text = "无法比较项目差异: " + str(exc)
        self.output.setPlainText(text)
        self.status.setToolTip(text)
        QMessageBox.information(self, "与项目的差异", text)

    def create_ct_mapping_dialog(self):
        """Create the explicit spatial mapping dialog for the bound project."""
        if not self.project_id:
            raise ValueError("请先“保存到化学体系库…”并“用于当前项目…”，"
                             "空间耦合映射需验证项目选择传递")
        from .gem_ct_mapping_dialog import GemCtMappingDialog
        dialog = GemCtMappingDialog(
            self.project_id, self, project_root=self.project_root,
            system_root=self.system_root)
        self.ct_dialog = dialog
        return dialog

    def _open_ct_mapping(self):
        try:
            dialog = self.create_ct_mapping_dialog()
        except ValueError as exc:
            QMessageBox.information(self, "空间耦合映射预检", str(exc))
            return
        except (TypeError, OSError, RuntimeError) as exc:
            QMessageBox.warning(self, "空间耦合映射预检", str(exc))
            return
        dialog.exec()

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(self, "另存独立化学草稿", "", "JSON (*.json)")
        if path:
            try:
                self.save_to(path)
            except (ValueError, OSError, RuntimeError) as exc:
                QMessageBox.warning(self, "草稿未保存", str(exc))

    def _load(self):
        path, _ = QFileDialog.getOpenFileName(self, "打开同一来源的草稿", "", "JSON (*.json)")
        if path:
            try:
                self.load_from(path)
            except (ValueError, TypeError, OSError, RuntimeError, OverflowError) as exc:
                QMessageBox.warning(self, "草稿未载入", str(exc))

    def load_example(self):
        from ..core import gem_design_cell as bridge
        d = self.catalogue.draft()
        if self.catalogue.gemsdb:
            profile = self.catalogue.profile or self.catalogue.source["id"]
            if profile == "supcrt1998":
                label, elements = "Quartz", "H O Zz Na Cl Si".split()
            elif profile == "psinagra2020":
                label, elements = "SrSO4(cr)", "H O Zz Na Cl Sr S".split()
            else:
                raise ValueError("该 GEMBASE profile 尚未登记结构示例")
            minerals = [r.key for r in self.catalogue.rows["minerals"] if r.label == label]
            if len(minerals) != 1:
                raise ValueError(f"来源缺少唯一的 {label} 相")
            d.update(elements=elements, phase_classes=["aqueous", "solid"],
                     minerals=minerals, temperature_C=25, pressure_Pa=1e5,
                     aqueous_model="H", aqueous_params=[0.03, 3.72, 1.0, 1.0, 1.0],
                     aqueous_background=self.catalogue.default_background_for("H"),
                     aqueous_mode="SIA", gas_eos="-", gas_parameters=None)
            self.apply(d, json.dumps(bridge.default_recipe(self.entry, d),
                                     ensure_ascii=False, indent=2))
            return
        if self._is_subset():
            from ..core import gem_supcrtbl_full as full
            resolved = self.catalogue.verify()
            table = resolved["table"]
            aq_rows = list(self.catalogue.rows["aqueous_species"])
            min_rows = list(self.catalogue.rows["minerals"])
            aq_keys = [r.key for r in aq_rows]
            min_keys = [r.key for r in min_rows]
            elements = sorted(self.catalogue.elements - {"Zz"})
            if "H" in elements and "O" in elements:
                elements.append("Zz")
            phases = ["aqueous"] if aq_keys else []
            if min_keys:
                phases.append("solid")
            t, p = 25.0, 1e5
            if self.catalogue.window:
                lo, hi, p0, p1 = self.catalogue.window
                t = min(max(25.0, lo), hi)
                p = min(max(1e5, p0), p1)
            code = self.catalogue.default_code or "H"
            desc = self.catalogue.aqueous_descriptor(code)
            d.update(elements=elements, phase_classes=phases,
                     aqueous_species=aq_keys, minerals=min_keys,
                     temperature_C=t, pressure_Pa=p, aqueous_model=code,
                     aqueous_params=list(desc.get("default_params")
                                         or self.catalogue.default_params),
                     aqueous_background=self.catalogue.default_background_for(code),
                     aqueous_mode="SIA", gas_eos="-", gas_parameters=None)
            self.catalogue.validate(d)
            charges = {row["key"]: float(row.get("charge") or 0.0)
                       for row in table.get("species", [])}
            # Give every non-water aqueous species a small positive input so
            # all selected draft components are represented, then balance the
            # bulk charge with H+ or OH- when they are present in the subset.
            solutes = [dict(name=r.key, mol=0.01) for r in aq_rows
                       if r.key not in ("H+", "H2O(aq)", "OH-")]
            net = sum(charges.get(item["name"], 0.0) * item["mol"]
                      for item in solutes)
            if net > 1e-12 and "OH-" in aq_keys:
                solutes.append(dict(name="OH-", mol=net))
            elif net < -1e-12 and "H+" in aq_keys:
                solutes.append(dict(name="H+", mol=-net))
            recipe = dict(
                schema=full.RECIPE_SCHEMA, temperature_C=t, pressure_Pa=p,
                water_mol=55.508, solutes=solutes,
                rock=[dict(name=name, mol=0.01) for name in min_keys],
                code=code, params=list(d.get("aqueous_params")),
                background=d.get("aqueous_background"), mode="SIA")
            try:
                full.validate_recipe(recipe, table)
            except ValueError:
                recipe.update(solutes=[], rock=[])
                full.validate_recipe(recipe, table)
            self.apply(d, json.dumps(recipe, ensure_ascii=False, indent=2))
            return
        quartz = [r.key for r in self.catalogue.rows["minerals"] if r.label == "Quartz"]
        if len(quartz) != 1:
            raise ValueError("来源缺少唯一的石英相")
        d.update(elements="H O Zz Na Cl Ca C Si".split(), phase_classes=["aqueous", "solid"],
                 minerals=quartz, temperature_C=300, pressure_Pa=20e6,
                 aqueous_model="H", aqueous_params=[0.03, 3.72, 1.0, 1.0, 1.0],
                 aqueous_background="NaCl", aqueous_mode="SIA",
                 gas_eos="-", gas_parameters=None)
        self.apply(d, json.dumps(bridge.default_recipe(self.entry, d), ensure_ascii=False, indent=2))

    def _example(self):
        conditions = ("25 °C、0.1 MPa" if self.catalogue.gemsdb else "300 °C、20 MPa")
        if QMessageBox.question(self, "载入结构验证示例",
                f"将替换当前草稿和配方。示例使用 {conditions}，仅用于演示。是否继续？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes:
            try:
                self.load_example()
            except (ValueError, KeyError, RuntimeError, OSError) as exc:
                QMessageBox.warning(self, "未载入示例", str(exc))

    def check_cell(self):
        from ..core import gem_design_cell as bridge
        try:
            d = self.draft()
            recipe = json.loads(self.recipe.toPlainText(), object_pairs_hook=_pairs)
            errors = bridge.design_check(self.entry, d, recipe)
        except (ValueError, TypeError, RuntimeError, OverflowError) as exc:
            errors = [str(exc)]
        self.output.setPlainText("\n".join(errors) or "配方预检通过，可在新目录中独立核验。")
        self.run_button.setEnabled(not errors)
        if not errors:
            return self.entry, d, recipe

    def _run(self):
        args = self.check_cell()
        if not args or self.worker:
            return
        directory = QFileDialog.getExistingDirectory(self, "选择单格核验父目录（将在其中新建目录）")
        if not directory:
            return
        target = Path(directory) / ("gem-cell-" + uuid.uuid4().hex[:12])
        self.worker = _CellRun((*args, target), self)
        self.worker.finished.connect(self._done)
        self.tabs.setEnabled(False)
        self.actions.setEnabled(False)
        self.output.setPlainText("正在隔离核验…")
        self.worker.start()

    def _done(self):
        self.tabs.setEnabled(True)
        self.actions.setEnabled(True)
        self.output.setPlainText(self.worker.message)
        self.worker.deleteLater()
        self.worker = None

    def reject(self):
        if not self.worker:
            super().reject()


class _Bulk(QDialog):
    """Author explicit amounts without starting from a benchmark recipe."""
    def __init__(self, catalogue, draft, parent=None):
        super().__init__(parent)
        from ..core import gem_closed_cells as cells
        from ..core import gem_mines_native as native
        self.setWindowTitle("独立闭合单格 · 新配方")
        self.resize(570, 470)
        self.mines = catalogue.mines
        self.gemsdb = catalogue.gemsdb
        self.raw = self.mines or self.gemsdb
        self.subset = (catalogue.cap or {}).get("compiler") == "frreact.gem_supcrtbl_full"
        if self.subset:
            self._build_subset(catalogue, draft)
            return
        keys = draft["minerals"]
        if self.raw:
            keys = [key.split(":")[2] for key in keys]
        elif set(keys) - cells.ROCK.keys():
            raise ValueError("本来源单格仅登记固相 " + "、".join(cells.ROCK))
        self.base = dict(project=dict(code="ChemCell", name="Draft"), system="Cell",
                         title="Independent cell", comment="",
                         temperature_C=draft["temperature_C"], pressure_Pa=draft["pressure_Pa"],
                         phases=keys, branch=draft["source"]["branch"] or "withoutss")
        if self.mines:
            self.base.update(
                schema=native.SCHEMA, elements=draft["elements"],
                aqueous=dict(phase="aq_gen", code=draft["aqueous_model"] or "H",
                             params=list(draft["aqueous_params"]),
                             gas=draft["gas_eos"]))
            if draft.get("gas_parameters") is not None:
                self.base["gas_parameters"] = json.loads(json.dumps(draft["gas_parameters"]))
            names = catalogue.compositions
            formulas = catalogue.compos_totals
        elif self.gemsdb:
            self.base.update(
                schema=native.GEMBASE_SCHEMA, source_id=draft["source"]["id"],
                elements=draft["elements"],
                aqueous=dict(phase="aq_gen", code=draft["aqueous_model"] or "H",
                             params=list(draft["aqueous_params"]),
                             gas=draft["gas_eos"]))
            names = catalogue.compositions
            formulas = catalogue.compos_totals
        else:
            self.base.update(schema=cells.SHARED_SCHEMA)
            names = ["H2O", *cells.SOLUTES, *keys]
            formulas = dict(H2O=cells.WATER_FORMULA, **cells.SOLUTES,
                            **{k: cells.ROCK[k]["formula"] for k in keys})
        layout = QVBoxLayout(self)
        if self.mines:
            note_text = "使用本分支 Compos 记录，水为 Aqua。请核对每项单位。"
        elif self.gemsdb:
            note_text = "使用当前 GEMBASE profile 的 Compos 记录（Aqua 为水）。请核对每项单位与化学式。"
        else:
            note_text = "本来源单格使用已登记的水、盐和石英，请填写水量和已选固相用量。"
        note = QLabel("仅填入希望加入体系的正用量，空栏不加入。确认后替换当前配方。\n"
                      + note_text)
        note.setWordWrap(True)
        layout.addWidget(note)
        self.table = QTableWidget(len(names), 4)
        self.table.setHorizontalHeaderLabels(["组分记录", "用量", "单位", "所需组分与可用性"])
        layout.addWidget(self.table)
        for row, name in enumerate(names):
            label = QTableWidgetItem(name)
            formula = formulas.get(name, {})
            atoms = {k for k, n in formula.items() if n}
            missing = sorted(atoms - set(draft["elements"]))
            reason = ("记录缺失或引用不唯一" if not atoms else
                      ("缺 " + "、".join(missing)) if missing else "")
            label.setFlags(Qt.NoItemFlags if reason else Qt.ItemIsEnabled)
            self.table.setItem(row, 0, label)
            detail = QTableWidgetItem(reason or "、".join(sorted(atoms)))
            detail.setToolTip(json.dumps(formula, ensure_ascii=False))
            detail.setFlags(Qt.ItemIsEnabled)
            self.table.setItem(row, 3, detail)
            unit = QComboBox()
            unit.addItems(list(native.UNITS) if self.raw else
                          ["mol" if name in cells.SOLUTES else "g"])
            if reason:
                empty = QTableWidgetItem()
                empty.setFlags(Qt.NoItemFlags)
                self.table.setItem(row, 1, empty)
                unit.setEnabled(False)
            if self.mines and (name == "Aqua" or name.startswith("Min_")):
                unit.setCurrentText("g")
            self.table.setCellWidget(row, 2, unit)
        self.table.resizeColumnToContents(0)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.error = QLabel()
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _build_subset(self, catalogue, draft):
        from ..core import gem_supcrtbl_full as full
        self.full = full
        self.subset_draft = json.loads(json.dumps(draft))
        self.subset_table = catalogue.verify()["table"]
        self.subset_row_meta = {}
        layout = QVBoxLayout(self)
        note = QLabel(
            "SUPCRTBL 用户子集：仅列出本子集内的水相物种与矿物。仅填入正用量，空栏不加入；"
            "可选用 mol / mmol / umol / µmol。固相可勾选“零库存候选”，"
            "候选相不占投料量、不得同时填写用量。确认后按当前温压与活度设置生成子集配方。")
        note.setWordWrap(True)
        layout.addWidget(note)
        specs = []
        for row in catalogue.rows["aqueous_species"]:
            if row.key == "H2O(aq)":
                specs.append(("water", row.key, row))
            else:
                specs.append(("aqueous", row.key, row))
        for row in catalogue.rows["minerals"]:
            specs.append(("solid", row.key, row))
        self.table = QTableWidget(len(specs), 5)
        self.table.setHorizontalHeaderLabels([
            "组分记录", "用量", "单位", "所需组分与可用性", "零库存候选"])
        layout.addWidget(self.table)
        elements = set(draft["elements"])
        for row, (kind, key, cand) in enumerate(specs):
            self.subset_row_meta[row] = (kind, key)
            label = QTableWidgetItem("H2O(aq)（水量）" if kind == "water" else key)
            missing = sorted(set(cand.atoms) - elements)
            reason = ("缺 " + "、".join(missing)) if missing else ""
            label.setFlags(Qt.NoItemFlags if reason else Qt.ItemIsEnabled)
            self.table.setItem(row, 0, label)
            detail = QTableWidgetItem(reason or cand.formula)
            detail.setFlags(Qt.ItemIsEnabled)
            self.table.setItem(row, 3, detail)
            candidate = QTableWidgetItem()
            if kind == "solid":
                candidate.setFlags(
                    (candidate.flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsEditable)
                candidate.setCheckState(Qt.Unchecked)
                candidate.setToolTip("零库存候选相：仅进入平衡相集合，不贡献初始元素总量")
            else:
                candidate.setFlags(Qt.NoItemFlags)
            if reason:
                candidate.setFlags(candidate.flags() & ~Qt.ItemIsEnabled)
            self.table.setItem(row, 4, candidate)
            unit = QComboBox()
            unit.addItems(["mol", "mmol", "umol", "µmol"])
            if reason:
                empty = QTableWidgetItem()
                empty.setFlags(Qt.NoItemFlags)
                self.table.setItem(row, 1, empty)
                unit.setEnabled(False)
            self.table.setCellWidget(row, 2, unit)
        self.table.resizeColumnToContents(0)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.error = QLabel()
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _accept_subset(self):
        factor = {"mol": 1.0, "mmol": 1e-3, "umol": 1e-6, "µmol": 1e-6}
        water_mol = None
        solutes, rock, candidates = [], [], []
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 1)
            kind, key = self.subset_row_meta[row]
            mark = self.table.item(row, 4)
            zero_stock = bool(
                kind == "solid" and mark is not None
                and mark.checkState() == Qt.Checked)
            if item is None or not item.text().strip():
                if zero_stock:
                    candidates.append(key)
                continue
            if zero_stock:
                self.error.setText(key + " 零库存候选不得同时填写投料用量")
                return
            try:
                value = float(item.text())
                if not math.isfinite(value) or value <= 0:
                    raise ValueError
            except ValueError:
                self.error.setText(key + " 用量须为正数")
                return
            mol = value * factor.get(self.table.cellWidget(row, 2).currentText(), 1.0)
            if kind == "water":
                water_mol = mol
            elif kind == "aqueous":
                solutes.append(dict(name=key, mol=mol))
            else:
                rock.append(dict(name=key, mol=mol))
        if water_mol is None:
            self.error.setText("请填写水量 H2O(aq)")
            return
        d = self.subset_draft
        recipe = dict(
            schema=self.full.RECIPE_SCHEMA,
            temperature_C=d["temperature_C"], pressure_Pa=d["pressure_Pa"],
            water_mol=water_mol, solutes=solutes, rock=rock,
            code=d.get("aqueous_model") or "H",
            params=list(d.get("aqueous_params") or []),
            background=d.get("aqueous_background"), mode="SIA")
        if candidates:
            recipe["candidates"] = candidates
        try:
            self.full.validate_recipe(recipe, self.subset_table)
        except (ValueError, TypeError) as exc:
            self.error.setText(str(exc))
            return
        self.result_recipe = recipe
        super().accept()

    def accept(self):
        if self.subset:
            self._accept_subset()
            return
        rows = []
        for row in range(self.table.rowCount()):
            text = self.table.item(row, 1)
            if text is None or not text.text().strip():
                continue
            name = self.table.item(row, 0).text()
            try:
                value = float(text.text())
                if not math.isfinite(value) or value <= 0:
                    raise ValueError
            except ValueError:
                self.error.setText(name + " 用量须为正数")
                return
            rows.append(dict(name=name, amount=value, unit=self.table.cellWidget(row, 2).currentText()))
        recipe = dict(self.base)
        if self.raw:
            if not rows:
                self.error.setText("请填写配方用量")
                return
            recipe.update(compositions=rows)
        else:
            amounts = {row["name"]: row["amount"] for row in rows}
            missing = {"H2O", *recipe["phases"]} - amounts.keys()
            if missing:
                self.error.setText("缺少用量 " + "、".join(sorted(missing)))
                return
            recipe.update(water_g=amounts["H2O"],
                          solutes=[dict(name=r["name"], amount_mol=r["amount"])
                                   for r in rows if r["unit"] == "mol"],
                          rock=[dict(name=k, amount_g=amounts[k]) for k in recipe["phases"]])
        self.result_recipe = recipe
        super().accept()
