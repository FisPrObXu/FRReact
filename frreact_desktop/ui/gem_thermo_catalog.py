"""Full SUPCRTBL catalogue browser, subset builder and user library dialog.

The widgets expose the read-only origin -> user record -> project override
relationship without touching research directories or requiring CT compilation.
"""
import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout,
    QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QMessageBox, QPlainTextEdit, QPushButton, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from .engine_settings import plain


def _reason_totals(records):
    totals = {}
    for rec in records:
        for reason in rec.get("exclusion_reasons") or []:
            head = reason.split("：", 1)[0].split(" ", 1)[0]
            totals[head] = totals.get(head, 0) + 1
    return totals


class GemFullCatalogDialog(QDialog):
    """Browse all 1,108 SUPCRTBL records and build an explicit subset record."""

    def __init__(self, parent=None, *, user_root=None, on_open_design=None,
                 initial_elements=None):
        super().__init__(parent)
        self.user_root = user_root
        self.on_open_design = on_open_design
        self.open_entry = None
        self.built_record = None
        self._catalog = None
        self._records_by_key = {}
        self._rows_by_key = {}
        self._selected = []
        self._visible = []
        self._refreshing = False
        self._populating = False
        self.setWindowTitle("SUPCRTBL 全库目录与子集构建")
        self.resize(1180, 780)
        box = QVBoxLayout(self)

        try:
            from ..core import gem_library as library
            cat = library.supcrtbl_catalog()
            derived = library.discover_derived_tables()
            raw_records = cat["records"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            box.addWidget(plain(f"无法读取 SUPCRTBL 原始记录：{exc}"))
            buttons = QDialogButtonBox(QDialogButtonBox.Close)
            buttons.rejected.connect(self.reject)
            box.addWidget(buttons)
            return
        self._catalog = cat
        self._records_by_key = {rec["name"]: rec for rec in raw_records}
        self._derived = derived
        initial_elements = {str(x) for x in (initial_elements or [])}

        self.summary = QLabel(
            f"SUPCRTBL    {cat['record_count']} 条记录    {cat['element_count']} 种元素    "
            + "  /  ".join(f"{k} {v}" for k, v in cat["phase_counts"].items()))
        self.summary.setToolTip(
            f"{cat['title']}\n{cat['location']}\nSHA-256 {cat['sha256']}\n"
            f"{cat['format']}    {cat['license_status']}")
        self.summary.setWordWrap(True)
        box.addWidget(self.summary)

        filters = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("按名称或化学式检索候选记录")
        self.search.textChanged.connect(self._refresh_records)
        filters.addWidget(self.search, 2)
        self.phase = QComboBox()
        self.phase.addItem("全部相", "all")
        self.phase.addItem("水相分支 Aqueous", "aqueous")
        self.phase.addItem("固相分支 Solid", "solid")
        self.phase.addItem("气相分支 Gas（编译器不支持子集）", "gas")
        self.phase.currentIndexChanged.connect(self._refresh_records)
        filters.addWidget(self.phase)
        for text, slot in (("勾选当前候选", self._check_visible),
                           ("清空选择", self._clear_selection)):
            button = QPushButton(text)
            button.clicked.connect(slot)
            filters.addWidget(button)
        self.show_excluded = QCheckBox("显示被筛选排除的记录及原因")
        self.show_excluded.toggled.connect(self._refresh_records)
        filters.addWidget(self.show_excluded)
        box.addLayout(filters)

        body = QHBoxLayout()
        left = QVBoxLayout()
        left.addWidget(QLabel(f"元素（{cat['element_count']} 种；水相子集至少勾选 H 与 O）"))
        self.elements = QListWidget()
        for symbol in cat["elements"]:
            item = QListWidgetItem(symbol)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if symbol in initial_elements
                               else Qt.Unchecked)
            item.setData(Qt.UserRole, symbol)
            self.elements.addItem(item)
        self.elements.setMaximumWidth(160)
        self.elements.itemChanged.connect(self._refresh_records)
        left.addWidget(self.elements, 1)
        body.addLayout(left, 0)

        right = QVBoxLayout()
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels([
            "选择 / 物种名", "记录键", "相", "化学式", "模型", "候选", "编译支持"])
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.itemChanged.connect(self._item_changed)
        right.addWidget(self.table, 1)
        body.addLayout(right, 1)
        box.addLayout(body, 1)

        self.layers = QPlainTextEdit()
        self.layers.setReadOnly(True)
        self.layers.setMaximumHeight(100)
        box.addWidget(self.layers)

        self.written = QLabel("尚未保存子集")
        self.written.setWordWrap(True)
        box.addWidget(self.written)

        actions = QHBoxLayout()
        self.build_button = QPushButton("构建子集并保存到用户库…")
        self.build_button.clicked.connect(self._build_clicked)
        actions.addWidget(self.build_button)
        self.open_button = QPushButton("用该子集打开独立化学设计…")
        self.open_button.setEnabled(False)
        self.open_button.clicked.connect(self._open_clicked)
        actions.addWidget(self.open_button)
        actions.addStretch(1)
        library_button = QPushButton("用户库管理…")
        library_button.clicked.connect(self._open_user_library)
        actions.addWidget(library_button)
        box.addLayout(actions)

        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        box.addWidget(buttons)

        self._refresh_records()

    # ---- catalogue state -------------------------------------------------
    def _checked_elements(self):
        out = []
        for row in range(self.elements.count()):
            item = self.elements.item(row)
            if item.checkState() == Qt.Checked:
                out.append(item.data(Qt.UserRole))
        return out

    def selected_keys(self):
        return [rec["name"] for rec in self._records_by_key.values()
                if rec["name"] in set(self._selected)]

    def _refresh_records(self, *_):
        if self._refreshing:
            return
        self._refreshing = True
        try:
            from ..core import gem_library as library
            phase = self.phase.currentData()
            term = self.search.text()
            elements = self._checked_elements()
            data = library.raw_records_for_selection(
                "supcrtbl", phase=phase, elements=elements, search=term,
                element_mode="allowed")
            self._visible = data["records"]
            self._populate_table()
            self._update_layers()
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            self.layers.setPlainText(f"筛选失败：{exc}")
        finally:
            self._refreshing = False

    def _populate_table(self):
        self._populating = True
        self.table.setUpdatesEnabled(False)
        self.table.setRowCount(0)
        self._rows_by_key = {}
        selected = set(self._selected)
        compiler = self._compiler_layer()
        for rec in self._visible:
            if not rec.get("included") and not self.show_excluded.isChecked():
                continue
            name = rec["name"]
            row = self.table.rowCount()
            self.table.insertRow(row)
            check = QTableWidgetItem(name)
            check.setFlags((check.flags() | Qt.ItemIsUserCheckable)
                           & ~Qt.ItemIsEditable)
            check.setCheckState(Qt.Checked if name in selected else Qt.Unchecked)
            check.setData(Qt.UserRole, name)
            check.setToolTip(rec["key"])
            self.table.setItem(row, 0, check)
            values = [
                str(rec.get("key") or ""),
                str(rec.get("phase") or ""),
                str(rec.get("formula") or ""),
                str(rec.get("model") or ""),
                "候选" if rec.get("included") else "；".join(rec.get("exclusion_reasons") or []),
                compiler.get(name, "—"),
            ]
            for col, value in enumerate(values, start=1):
                item = QTableWidgetItem(value)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                if not rec.get("included"):
                    item.setToolTip("；".join(rec.get("exclusion_reasons") or []))
                self.table.setItem(row, col, item)
            self._rows_by_key[name] = row
        self.table.resizeColumnsToContents()
        self.table.setUpdatesEnabled(True)
        self._populating = False

    def _item_changed(self, item):
        if self._populating or item.column() != 0:
            return
        key = item.data(Qt.UserRole)
        if not key:
            return
        checked = item.checkState() == Qt.Checked
        if checked and key not in self._selected:
            # Preserve catalogue order, not click order.
            order = {rec["name"]: i for i, rec in enumerate(self._catalog["records"])}
            self._selected.append(key)
            self._selected.sort(key=lambda k: order.get(k, 0))
        elif not checked and key in self._selected:
            self._selected.remove(key)
        self._refresh_compiler_column()
        self._update_layers()

    def _refresh_compiler_column(self):
        compiler = self._compiler_layer()
        self._populating = True
        for key, row in self._rows_by_key.items():
            item = self.table.item(row, 6)
            if item is not None:
                item.setText(compiler.get(key, "—"))
        self._populating = False

    def _check_visible(self):
        self._populating = True
        for rec in self._visible:
            if rec.get("included"):
                name = rec["name"]
                if name not in self._selected:
                    self._selected.append(name)
                row = self._rows_by_key.get(name)
                item = self.table.item(row, 0) if row is not None else None
                if item is not None:
                    item.setCheckState(Qt.Checked)
        order = {rec["name"]: i for i, rec in enumerate(self._catalog["records"])}
        self._selected.sort(key=lambda k: order.get(k, 0))
        self._populating = False
        self._refresh_compiler_column()
        self._update_layers()

    def _clear_selection(self):
        self._populating = True
        self._selected = []
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None:
                item.setCheckState(Qt.Unchecked)
        self._populating = False
        self._refresh_compiler_column()
        self._update_layers()

    # ---- layers ----------------------------------------------------------
    def _compiler_layer(self):
        """Return name -> supported/reason for fixed-valence closed-cell subset."""
        from ..core import gem_library as library
        selected = [self._records_by_key[k] for k in self._selected
                    if k in self._records_by_key]
        elements = set(self._checked_elements())
        rows, by_key = [], {}
        for rec in selected:
            name = rec["name"]
            row = dict(key=name, atoms=rec.get("atoms") or {},
                       charge=float(rec.get("charge") or 0.0),
                       state=("Aqueous" if rec["phase"] == "aqueous"
                              else "Solid" if rec["phase"] == "solid" else "Gas"))
            rows.append(row)
            by_key[name] = row
        allowed = set()
        if rows:
            try:
                inc, _exc = library.fixed_valence_species(rows)
                allowed = {r["key"] for r in inc}
            except (KeyError, TypeError, ValueError):
                allowed = set()
        out = {}
        for rec in self._catalog["records"]:
            name = rec["name"]
            reasons = []
            if rec["phase"] == "gas":
                reasons.append("独立气相/多相输运未开放；仅水相+固相子集")
            elif rec["phase"] not in ("aqueous", "solid"):
                reasons.append(f"未知相 {rec['phase']}，子集编译器不支持")
            missing_el = sorted(set(rec.get("atoms") or {}) - elements)
            if elements and missing_el:
                reasons.append("含未勾选元素 " + "、".join(missing_el))
            if elements and not {"H", "O"} <= elements and name in ("H+", "H2O(aq)", "OH-"):
                reasons.append("水相子集至少需要勾选 H 与 O")
            if name in by_key and name not in allowed:
                reasons.append("固定价态不相容（BASE_VALENCE 单氧化态）")
            out[name] = "支持" if not reasons else "；".join(reasons)
        return out

    def build_spec(self):
        from ..core import gem_library as library
        selected = [self._records_by_key[k] for k in self._selected
                    if k in self._records_by_key]
        if not selected:
            raise ValueError("请至少勾选一个候选物种（水相子集必须含 H+ 与 H2O(aq)）")
        elements = sorted(self._checked_elements())
        if not {"H", "O"} <= set(elements):
            raise ValueError("水相子集至少需要勾选 H 与 O")
        compiler = self._compiler_layer()
        blocked = [(k, compiler.get(k)) for k in self._selected
                   if compiler.get(k) != "支持"]
        if blocked:
            key, reason = blocked[0]
            raise ValueError(f"所选物种 {key} 不能写入子集编译器：{reason}")
        aq = [rec["name"] for rec in selected if rec["phase"] == "aqueous"]
        solids = [rec["name"] for rec in selected if rec["phase"] == "solid"]
        if not {"H+", "H2O(aq)", "OH-"} <= set(aq):
            missing = [k for k in ("H+", "H2O(aq)", "OH-") if k not in aq]
            raise ValueError("水相子集必须包含 " + "、".join(missing))
        # Verify fixed valence with the same helper used by the builder.
        rows = [dict(key=rec["name"], atoms=rec.get("atoms") or {},
                     charge=float(rec.get("charge") or 0.0),
                     state=("Aqueous" if rec["phase"] == "aqueous" else "Solid"))
                for rec in selected]
        _inc, excluded = library.fixed_valence_species(rows)
        if excluded:
            raise ValueError(f"固定价态不相容 {excluded[0]['key']}：{excluded[0]['reason']}")
        aqueous_elements = set()
        for rec in selected:
            if rec["phase"] == "aqueous":
                aqueous_elements.update((rec.get("atoms") or {}).keys())
        no_carrier = sorted(set(elements) - aqueous_elements)
        if no_carrier:
            raise ValueError(
                "所选元素缺少水相载体，水相基组将秩亏："
                + "、".join(no_carrier) + "；请勾选含这些元素的水相物种")
        return dict(
            elements=elements,
            include_aqueous=aq,
            include_solids=solids,
            window=[[25.0, 300.0], [1e5, 20e6]],
            title="SUPCRTBL user subset",
        )

    def build_and_save(self, title=None, record_id=None):
        from ..core import gem_user_library as user_library
        spec = self.build_spec()
        if title:
            spec["title"] = title
        rec = user_library.create_subset(
            spec, title=title or spec["title"], record_id=record_id,
            root=self.user_root)
        self.built_record = rec
        art = rec["artifacts"]
        self.written.setText(
            f"实际写入    用户记录 {rec['record_id']} 修订 {rec['revision']} · "
            f"模板 {art['template_path']} (SHA-256 {art['template_sha256'][:16]}…) · "
            f"raw {art['raw_path']} (SHA-256 {art['raw_sha256'][:16]}…) · "
            f"写入物种 {len((rec.get('validation') or {}).get('species') or [])}")
        self.open_button.setEnabled(True)
        self._update_layers()
        return rec

    def _build_clicked(self):
        try:
            title, ok = QInputDialog.getText(
                self, "保存用户子集记录", "子集标题：",
                text="SUPCRTBL 用户子集")
            if not ok:
                return
            rec = self.build_and_save(title.strip() or "SUPCRTBL 用户子集")
        except (ValueError, OSError, KeyError, TypeError) as exc:
            QMessageBox.warning(self, "无法构建用户子集", str(exc))
            return
        QMessageBox.information(
            self, "已保存用户子集",
            f"已保存 {rec['record_id']} 修订 {rec['revision']}。\n"
            "仅写出用户记录与受限导出格式，不改写只读原库。\n"
            "可点击「用该子集打开独立化学设计…」继续非零输入与闭环求解。")

    def _open_clicked(self):
        if not self.built_record:
            return
        from ..core import gem_source_registry as registry
        try:
            entry = registry.resolve_ct_source(
                self.built_record["artifacts"]["template_path"],
                require_supported=False)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            QMessageBox.warning(self, "无法打开子集模板", str(exc))
            return
        entry = dict(entry)
        entry["user_record"] = self.built_record
        self.open_entry = entry
        if self.on_open_design is not None:
            self.on_open_design(entry)
        else:
            self.accept()

    def _update_layers(self):
        if self._catalog is None:
            return
        included = [rec for rec in self._visible if rec.get("included")]
        excluded = [rec for rec in self._visible if not rec.get("included")]
        reasons = _reason_totals(self._visible)
        compiler = self._compiler_layer()
        selected_rows = [self._records_by_key[k] for k in self._selected
                         if k in self._records_by_key]
        supported = [r for r in selected_rows if compiler.get(r["name"]) == "支持"]
        blocked = [r for r in selected_rows if compiler.get(r["name"]) != "支持"]
        limits = {}
        for rec in selected_rows:
            for key, value in (rec.get("record_limits") or {}).items():
                if isinstance(value, (list, tuple)) and len(value) == 2:
                    lo, hi = value
                    if isinstance(lo, (int, float)):
                        cur = limits.setdefault(key, [lo, hi])
                        cur[0] = min(cur[0], lo)
                        cur[1] = max(cur[1], hi)
        limit_text = "、".join(f"{k} {v[0]:g}–{v[1]:g}" for k, v in limits.items()) or "未提供"
        lines = [
            f"显示 {len(self._visible)}    候选 {len(included)}    排除 {len(excluded)}    "
            f"已选 {len(selected_rows)}    编译支持 {len(supported)}    不支持 {len(blocked)}",
            f"各记录温压极值    {limit_text}",
        ]
        if blocked:
            lines.extend(f"{r['name']}  {compiler[r['name']]}" for r in blocked[:6])
        self.layers.setToolTip("\n".join(f"{k}  {v}" for k, v in sorted(reasons.items())))
        self.layers.setPlainText("\n".join(lines))
        if self.built_record is None:
            self.written.setText("尚未保存子集")
        # Verify missing required aqueous species even when empty selection.
        if selected_rows:
            aq_rows = [r for r in selected_rows if r["phase"] == "aqueous"]
            aq = {r["name"] for r in aq_rows}
            missing = [k for k in ("H+", "H2O(aq)", "OH-") if k not in aq]
            if missing:
                self.layers.appendPlainText(
                    "所选水相尚缺必需物种 " + "、".join(missing))
            aq_elements = set()
            for rec in aq_rows:
                aq_elements.update((rec.get("atoms") or {}).keys())
            no_carrier = sorted(set(self._checked_elements()) - aq_elements)
            if no_carrier:
                self.layers.appendPlainText(
                    "所选元素缺少水相载体（会导致水相基组秩亏）："
                    + "、".join(no_carrier))

    def _open_user_library(self):
        dialog = GemUserLibraryDialog(self, root=self.user_root,
                                      on_open_design=self.on_open_design)
        dialog.exec()
        dialog.deleteLater()


class GemOverrideDialog(QDialog):
    """Edit one numeric raw model-family value for an existing user record."""

    def __init__(self, record, parent=None):
        super().__init__(parent)
        self.record = record
        self.result_species = None
        self.result_family = None
        self.result_values = None
        self.setWindowTitle("编辑用户记录模型参数覆盖")
        box = QVBoxLayout(self)
        spec = record.get("spec") or {}
        keys = list(spec.get("include_aqueous") or []) + list(
            spec.get("include_solids") or [])
        box.addWidget(plain(
            "只允许覆盖该用户记录内原始模型族的数值参数；新修订会重新编译 raw，"
            "不修改发行库或原记录。"))
        row = QHBoxLayout()
        row.addWidget(QLabel("物种"))
        self.species = QComboBox()
        self.species.addItems(keys)
        row.addWidget(self.species, 1)
        row.addWidget(QLabel("模型族"))
        self.family = QComboBox()
        row.addWidget(self.family, 1)
        box.addLayout(row)
        key_row = QHBoxLayout()
        key_row.addWidget(QLabel("参数键"))
        self.param = QLineEdit()
        self.param.setPlaceholderText("例如 Gf / Hf / a / b / c / omega / Vf")
        key_row.addWidget(self.param, 1)
        key_row.addWidget(QLabel("新数值"))
        self.value = QLineEdit()
        self.value.setPlaceholderText("数值（JSON number）")
        key_row.addWidget(self.value, 1)
        box.addLayout(key_row)
        self.current = QPlainTextEdit()
        self.current.setReadOnly(True)
        self.current.setMaximumHeight(120)
        box.addWidget(self.current)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        box.addWidget(buttons)
        self.species.currentTextChanged.connect(self._load_families)
        self.family.currentIndexChanged.connect(self._show_values)
        self._load_families(self.species.currentText())

    def _raw_record(self):
        from ..core import gem_library as library
        name = self.species.currentText()
        try:
            path = library.raw_supcrtbl_path()
            species = json.loads(Path(path).read_text(encoding="utf-8"))
            return (species.get("Species") or {}).get(name)
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _load_families(self, _text):
        self.family.clear()
        rec = self._raw_record() or {}
        models = rec.get("StandardThermoModel") or {}
        for family in sorted(models):
            self.family.addItem(family)
        self._show_values()

    def _show_values(self):
        rec = self._raw_record() or {}
        self.current.setPlainText(json.dumps(
            {"species": self.species.currentText(),
             "StandardThermoModel": rec.get("StandardThermoModel") or {}},
            ensure_ascii=False, indent=2)[:3000])

    def _accept(self):
        key = self.param.text().strip()
        text = self.value.text().strip()
        if not key or not text:
            QMessageBox.warning(self, "参数不完整", "请填写参数键与数值。")
            return
        try:
            value = json.loads(text)
        except ValueError:
            try:
                value = float(text)
            except ValueError:
                QMessageBox.warning(self, "数值无效", "覆盖值必须是 JSON 数值。")
                return
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            QMessageBox.warning(self, "数值无效", "覆盖值必须是数值。")
            return
        self.result_species = self.species.currentText()
        self.result_family = self.family.currentText()
        self.result_values = {key: value}
        self.accept()


class GemUserLibraryDialog(QDialog):
    """Browse and manage user-owned records and rebuildable caches."""

    def __init__(self, parent=None, *, root=None, on_open_design=None):
        super().__init__(parent)
        self.on_open_design = on_open_design
        from ..core import gem_user_library as user_library
        self.user_library = user_library
        self.root = user_library.root_dir(root)
        self.records = []
        self.setWindowTitle("用户化学记录库")
        self.resize(1080, 720)
        box = QVBoxLayout(self)
        index = user_library.library_index(root=self.root)
        self.relation = QLabel(
            "只读发行原库（禁止原地改写） → 用户库可写修订（"
            f"{index['user']['root']}） → 公共参数集 / 项目覆盖 → 可重建缓存\n"
            f"导出格式 {index['export_format']} · 限制：{index['export_restriction']}")
        self.relation.setWordWrap(True)
        box.addWidget(self.relation)
        top = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("按记录 ID、标题或科学键搜索")
        self.search.textChanged.connect(self.refresh)
        top.addWidget(self.search, 1)
        verify = QPushButton("核对缓存并重验记录")
        verify.clicked.connect(self._verify_cache)
        top.addWidget(verify)
        box.addLayout(top)
        body = QHBoxLayout()
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["记录 ID", "类型", "修订", "标题", "科学键"])
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self._show_selected)
        body.addWidget(self.table, 1)
        side = QVBoxLayout()
        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        side.addWidget(self.detail, 1)
        self._add_button(side, "独立建模打开所选子集", self._open_selected)
        self._add_button(side, "复制为新记录…", self._copy_selected)
        self._add_button(side, "编辑模型覆盖…", self._edit_selected)
        self._add_button(side, "差异预览（上一修订→当前）", self._diff_selected)
        self._add_button(side, "撤销至上一修订", self._undo_selected)
        self._add_button(side, "导出受限制记录…", self._export_selected)
        self._add_button(side, "导入受限制记录…", self._import_record)
        body.addLayout(side, 1)
        box.addLayout(body, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        box.addWidget(buttons)
        self.refresh()

    @staticmethod
    def _add_button(layout, text, slot):
        button = QPushButton(text)
        button.clicked.connect(slot)
        layout.addWidget(button)
        return button

    def refresh(self, *_):
        term = self.search.text().strip()
        try:
            rows = self.user_library.list_records(
                root=self.root, query=term, verify=False)
        except (ValueError, OSError, TypeError) as exc:
            self.detail.setPlainText(f"读取用户库失败：{exc}")
            rows = []
        self.records = rows
        self.table.setRowCount(0)
        for row in rows:
            index = self.table.rowCount()
            self.table.insertRow(index)
            values = [
                row.get("record_id", ""), row.get("kind", ""),
                str(row.get("revision", "")), row.get("title", ""),
                str(row.get("scientific_key", ""))[:16],
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.table.setItem(index, col, item)
        self.table.resizeColumnsToContents()
        if rows:
            self.table.selectRow(0)
        else:
            self.detail.setPlainText("用户库当前没有记录。可在 SUPCRTBL 全库目录中构建子集。")

    def _selected_id(self):
        row = self.table.currentRow()
        if 0 <= row < len(self.records):
            return self.records[row]["record_id"]
        return None

    def _read(self, rid):
        return self.user_library.read_record(rid, root=self.root)

    def _show_selected(self):
        rid = self._selected_id()
        if not rid:
            return
        try:
            payload = self._read(rid)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            self.detail.setPlainText(f"记录核验失败：{exc}")
            return
        summary = {
            "record_id": payload["record_id"], "kind": payload["kind"],
            "revision": payload["revision"], "title": payload.get("title"),
            "scientific_key": payload.get("scientific_key"),
            "parent_sha256": payload.get("parent_sha256"),
            "record_sha256": payload.get("record_sha256"),
            "source": payload.get("source"),
            "license": payload.get("license"),
            "conflicts": payload.get("conflicts"),
        }
        if payload["kind"] == "thermo_subset":
            summary["spec"] = payload.get("spec")
            summary["artifacts"] = payload.get("artifacts")
            summary["validation"] = {
                k: v for k, v in (payload.get("validation") or {}).items()
                if k != "species"}
            summary["species_count"] = len(
                (payload.get("validation") or {}).get("species") or [])
        else:
            summary["parameter_set"] = payload.get("parameter_set")
        self.detail.setPlainText(json.dumps(summary, ensure_ascii=False, indent=2))

    def _verify_cache(self):
        try:
            result = self.user_library.rebuild_cache(root=self.root)
        except (ValueError, OSError, TypeError) as exc:
            QMessageBox.warning(self, "缓存核验失败", str(exc))
            return
        self.refresh()
        self.detail.setPlainText(json.dumps(result, ensure_ascii=False, indent=2))

    def _open_selected(self):
        rid = self._selected_id()
        if not rid:
            return
        try:
            from ..core import gem_source_registry as registry
            payload = self._read(rid)
            if payload["kind"] != "thermo_subset":
                raise ValueError("只有用户热力学子集可在独立化学设计中打开")
            entry = dict(registry.resolve_ct_source(
                payload["artifacts"]["template_path"], require_supported=False))
            entry["user_record"] = payload
        except (ValueError, OSError, KeyError, TypeError) as exc:
            QMessageBox.warning(self, "无法打开用户记录", str(exc))
            return
        self.accept()
        from .gem_chemical_design import GemChemicalDesign
        if self.on_open_design is not None:
            self.on_open_design(entry)
        else:
            dialog = GemChemicalDesign(entry, self.parent())
            dialog.exec()
            dialog.deleteLater()

    def _copy_selected(self):
        rid = self._selected_id()
        if not rid:
            return
        try:
            new_id, ok = QInputDialog.getText(
                self, "复制用户记录", "新记录 ID（留空自动生成）：")
            if not ok:
                return
            rec = self.user_library.copy_record(
                rid, new_id=(new_id.strip() or None), root=self.root)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            QMessageBox.warning(self, "复制失败", str(exc))
            return
        self.refresh(self.search.text())
        self._display_text(f"已复制为记录 {rec['record_id']} 修订 {rec['revision']}")

    def _edit_selected(self):
        rid = self._selected_id()
        if not rid:
            return
        try:
            payload = self._read(rid)
            if payload["kind"] != "thermo_subset":
                raise ValueError("只有用户热力学子集支持模型覆盖编辑")
        except (ValueError, OSError, KeyError, TypeError) as exc:
            QMessageBox.warning(self, "无法编辑", str(exc))
            return
        dialog = GemOverrideDialog(payload, self)
        if dialog.exec() != QDialog.Accepted:
            dialog.deleteLater()
            return
        try:
            updated = self.user_library.set_override(
                rid, dialog.result_species, dialog.result_family,
                dialog.result_values, root=self.root)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            QMessageBox.warning(self, "覆盖失败", str(exc))
        else:
            self.refresh(self.search.text())
            self._display_text(
                f"已保存修订 {updated['revision']} · 科学键 {updated['scientific_key'][:16]}")
        dialog.deleteLater()

    def _diff_selected(self):
        rid = self._selected_id()
        if not rid:
            return
        try:
            payload = self._read(rid)
            if payload["revision"] < 2:
                raise ValueError("当前修订为 1，没有上一修订可比较")
            diff = self.user_library.diff_revisions(
                rid, payload["revision"] - 1, payload["revision"], root=self.root)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            QMessageBox.warning(self, "差异预览失败", str(exc))
            return
        self.detail.setPlainText(json.dumps(diff, ensure_ascii=False, indent=2))

    def _undo_selected(self):
        rid = self._selected_id()
        if not rid:
            return
        try:
            updated = self.user_library.undo_record(rid, root=self.root)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            QMessageBox.warning(self, "撤销失败", str(exc))
            return
        self.refresh(self.search.text())
        self._display_text(
            f"已撤销并追加修订 {updated['revision']}（保留全部历史修订）")

    def _export_selected(self):
        rid = self._selected_id()
        if not rid:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出受限制用户记录", f"{rid}.export.json",
            "FRReact user record (*.json)")
        if not path:
            return
        try:
            result = self.user_library.export_record(
                rid, path, root=self.root)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            QMessageBox.warning(self, "导出失败", str(exc))
            return
        self._display_text(
            "已导出受限格式（非完整数据库）：\n"
            + json.dumps(result, ensure_ascii=False, indent=2))

    def _import_record(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "导入受限制用户记录", "",
            "FRReact user record (*.json)")
        if not path:
            return
        try:
            rec = self.user_library.import_record(path, root=self.root)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            QMessageBox.warning(self, "导入失败", str(exc))
            return
        self.refresh(self.search.text())
        self._display_text(
            f"已导入记录 {rec['record_id']} 修订 {rec['revision']}；"
            "模板与 raw 已在本机重新构建，不依赖导出方路径")

    def _display_text(self, text):
        self.detail.setPlainText(text)
