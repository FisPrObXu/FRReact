"""Shared source selector for independent chemistry and optional CT projection."""
from collections import Counter
from pathlib import Path

from PySide6.QtCore import Qt, QSignalBlocker
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QLabel,
    QLineEdit, QListWidget, QPlainTextEdit, QPushButton, QStackedWidget,
    QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from .engine_settings import plain


def _recipe_review(recipes, symbols, tokens=None):
    """Compare the actual nonzero recipe axes, not names inferred from a CT."""
    missing, redox = [], []
    unavailable = set()
    for name, water in recipes.items():
        axes = {k for k, x in (water.get("composition") or {}).items() if x}
        if "Sred" in axes:
            redox.append(name)
            axes = (axes - {"Sred"}) | {"S"}
        absent = sorted(axes - set(symbols))
        if absent:
            unavailable.update(absent)
            missing.append(f"{name} 缺 " + "、".join(absent))
    lines = ["当前供液  " + "   ·   ".join(missing)] if missing else []
    tokens = tokens or {}
    absent = sorted(k for k in unavailable if k in tokens and not tokens[k])
    if absent:
        lines.append("、".join(absent) + " 在本库缺独立组分，水相 DC 和 ReacDC 化学式也未检出。")
    if redox:
        carriers = [item["key"].split(":")[2] for item in tokens.get("S", [])
                    if "S|-2|" in item["formula"]]
        lines.append("、".join(redox) + " 含 Sred，须重建硫价态与电荷收支。")
        if carriers:
            lines.append("库中有还原硫物种（" + "、".join(carriers[:3]) + "），尚未验证 Sred 到 S 的转换。")
    if missing or redox:
        lines.append("原配方不可直接生成。保留全部溶质，通用 CT 关闭。")
    return "\n".join(lines)


def _groups(data):
    """Keep DC and phase keys separate, including fluid records in both branches."""
    dc = data["dcomp_keys"]
    phases = data["phase_keys"]
    files = data["files"]
    return [
        ("独立组分 IC", data["ic_keys"]),
        ("水相 DC", [k for k in dc if k.startswith("a:")]),
        ("固相 DC", [k for k in dc if k.startswith("s:")]),
        ("气体 DC", data["gas_keys"]),
        ("其他 DC", [k for k in dc if not k.startswith(("a:", "s:", "f:", "g:"))]),
        ("反应 ReacDC", data["reacdc_keys"]),
        ("所选分支的相", phases),
        ("其中的流体相", data["fluid_phase_keys"]),
        ("引用冲突", data["conflicts"]),
        ("核验提示", data["warnings"]),
        ("文件与摘要", [
            f"{r['active']} 条记录  {key}\n"
            f"   ndx  {r['index_sha256']}\n   pdb  {r['pdb_sha256']}"
            for key, r in sorted(files.items())
        ]),
    ]


class GemSourcePicker(QDialog):
    """Only verified generation paths can leave this dialog with Accepted."""

    def __init__(self, parent=None, *, plan=None, recipes=None, chemistry_only=False,
                 ct_issue=""):
        super().__init__(parent)
        self.chemistry_only = chemistry_only
        self.ct_issue = ct_issue
        self.plan = plan
        self.recipes = recipes or {}
        self._entries = []
        self._verified_current = False
        self.source_ref = None
        self.source_template_sha256 = None
        self.setWindowTitle("GEMS3K · 选择热力学数据库")
        self.resize(900, 540)
        box = QVBoxLayout(self)
        box.setContentsMargins(16, 16, 16, 14)
        box.setSpacing(14)
        self.source = QComboBox(self)
        self.source.setVisible(False)
        self._load_sources()
        self._mines_directory = ""
        body = QHBoxLayout()
        body.setSpacing(18)
        box.addLayout(body, 1)
        left = QVBoxLayout()
        body.addLayout(left)
        left.addWidget(QLabel("数据库"))
        self.catalog_tree = QTreeWidget()
        self.catalog_tree.setHeaderHidden(True)
        self.catalog_tree.setFixedWidth(235)
        self.catalog_tree.setIndentation(14)
        self.catalog_tree.setUniformRowHeights(True)
        self.catalog_tree.setStyleSheet("QTreeWidget::item { padding: 7px 2px; }")
        left.addWidget(self.catalog_tree, 1)
        for label, action in (("本地数据库目录…", self._folders),
                              ("用户化学记录…", self._open_user_library)):
            button = QPushButton(label)
            button.clicked.connect(action)
            left.addWidget(button)
        right = QVBoxLayout()
        body.addLayout(right, 1)
        heading = QHBoxLayout()
        self.title = QLabel("热力学数据源")
        font = self.title.font()
        font.setBold(True)
        font.setPointSizeF(font.pointSizeF() + 2)
        self.title.setFont(font)
        heading.addWidget(self.title, 1)
        self.details = QPushButton("来源详情")
        self.details.setCheckable(True)
        self.details.hide()
        heading.addWidget(self.details)
        right.addLayout(heading)
        self.pages = QStackedWidget()
        right.addWidget(self.pages, 1)
        empty = plain("在左侧选择数据库")
        empty.setAlignment(Qt.AlignCenter)
        self.pages.addWidget(empty)
        self.source_info = QPlainTextEdit()
        self.source_info.setReadOnly(True)
        self.pages.addWidget(self.source_info)
        self._build_mines()
        summary = QWidget()
        panel = QVBoxLayout(summary)
        panel.setContentsMargins(0, 12, 0, 0)
        panel.setSpacing(15)
        self.full = QPushButton("浏览 SUPCRTBL 全库…")
        self.full.clicked.connect(lambda: self._open_full_catalog())
        panel.addWidget(self.full, 0, Qt.AlignLeft)
        self.template_summary = plain("")
        panel.addWidget(self.template_summary)
        panel.addStretch()
        self.pages.addWidget(summary)
        self.details.toggled.connect(self._show_details)
        footer = QHBoxLayout()
        box.addLayout(footer)
        self.ct_status = plain("")
        self.ct_status.setVisible(not chemistry_only)
        footer.addWidget(self.ct_status, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.design = buttons.addButton("独立化学建模…", QDialogButtonBox.ActionRole)
        self.design.setEnabled(False)
        self.design.clicked.connect(self._open_design)
        self.next = buttons.button(QDialogButtonBox.Ok)
        self.next.setText("按现有 CT 生成…")
        self.next.setAutoDefault(False)
        self.next.setVisible(not chemistry_only)
        self.design.setDefault(True)
        self.next.setEnabled(False)
        buttons.button(QDialogButtonBox.Cancel).setText("返回")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        footer.addWidget(buttons)
        self._populate_catalog_tree()
        self.source.currentIndexChanged.connect(self._source_changed)
        self.source.setCurrentIndex(-1)
        self.catalog_tree.itemSelectionChanged.connect(self._selection_changed)

    def _selection_changed(self):
        items = self.catalog_tree.selectedItems()
        if items:
            self._tree_selected(items[0])
        else:
            self.source.setCurrentIndex(-1)
            self.pages.setCurrentIndex(0)

    def _show_details(self, checked):
        self.details.setText("返回概览" if checked else "来源详情")
        if not self._verified_current and checked:
            self.source_info.setPlainText(self.directory.text() + "\n" + self.info.text())
        self.pages.setCurrentIndex(1 if checked else (3 if self._verified_current else 2))

    def _find_combo_index(self, predicate):
        for index, entry in enumerate(self._entries):
            if predicate(entry):
                return index
        return None

    def _info_item(self, parent, label, text, tooltip=""):
        item = QTreeWidgetItem(parent, [label])
        item.setData(0, Qt.UserRole, {"type": "info", "text": text})
        if tooltip:
            item.setToolTip(0, tooltip)
        return item

    def _populate_catalog_tree(self):
        """One shared source -> release -> sublibrary/phase branch catalogue."""
        from ..core import gem_library as library
        with QSignalBlocker(self.catalog_tree):
            self.catalog_tree.clear()
        self._combo_tree_items = {}
        try:
            rows = library.libraries()
            derived = library.discover_derived_tables()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._info_item(self.catalog_tree, "无法读取热力学库目录",
                            f"无法读取热力学库目录：{exc}")
            rows, derived = [], []
        by_name = {Path(item["path"]).name: item for item in derived}
        roots = {}
        for row in rows:
            key = row["id"]
            if key not in roots:
                title = {"gems:supcrtbl": "SUPCRTBL", "gems:mines": "MINES DB19.1",
                         "gems:supcrt1998": "SUPCRT ver1998",
                         "gems:psinagra2020": "PSI/Nagra 2020"}.get(key, row.get("title") or key)
                root = roots[key] = QTreeWidgetItem(self.catalog_tree, [title])
                index = self.source.findData(key)
                if index >= 0 and self.source.model().item(index).isEnabled():
                    root.setData(0, Qt.UserRole, {"type": "combo", "index": index})
                    self._combo_tree_items[index] = root
                elif key == "gems:supcrtbl":
                    root.setData(0, Qt.UserRole, {"type": "catalog"})
                else:
                    root.setForeground(0, self.palette().placeholderText())
                    root.setData(0, Qt.UserRole, {"type": "info", "text":
                        "当前模型未绑定此来源" if self.plan else "未找到可用的本地来源"})
                root.setToolTip(0, str(row.get("title") or title))
                if key == "gems:supcrtbl":
                    self.full.setText(f"浏览全库  ·  {row['record_count']} 条记录  /  {row['element_count']} 种元素…")
                    tables = row.get("derived_tables") or []
                    node = self._info_item(root, f"派生表详情（{len(tables)} 张）",
                                           "\n".join(t["name"] for t in tables))
                    for meta in tables:
                        info = by_name.get(meta["name"], {})
                        leaf = QTreeWidgetItem(node, [meta["name"]])
                        leaf.setData(0, Qt.UserRole, {"type": "derived", **info,
                                                     "name": meta["name"], "title": meta.get("title")})
                        idx = self._find_combo_index(lambda e: e.get("path") == info.get("path")
                                                     and e["kind"] in ("template", "template_row"))
                        if idx is not None:
                            self._combo_tree_items.setdefault(idx, leaf)
                if key == "gems:supcrt1998":
                    self._info_item(root, "附加 IC（3 个）", "Nia   nitrogen-atm\nVol   volume_constr\nZz    electric_charge")
                self._info_item(root, "版本与许可", "\n".join(
                    f"{label}    {row.get(field) or '未登记'}" for label, field in (
                        ("来源", "id"), ("发行版", "release"), ("格式", "format"),
                        ("引擎", "engine"), ("许可", "license"), ("状态", "license_status"))))
            root = roots[key]
            if key == "gems:mines":
                branch = row["branch"]
                leaf = QTreeWidgetItem(root, ["含固溶体" if branch == "withss" else "无固溶体"])
                leaf.setData(0, Qt.UserRole, {"type": "mines_branch",
                    "index": self.source.findData(key), "branch": branch})
            if key == "gems:psinagra2020" and row.get("conflict_details"):
                leaf = QTreeWidgetItem(root, ["引用冲突"])
                leaf.setData(0, Qt.UserRole, {"type": "psi_conflicts",
                    "conflicts": row.get("conflicts"), "details": row["conflict_details"]})
        for index, entry in enumerate(self._entries):
            if index not in self._combo_tree_items and entry["kind"] in ("template", "plan_error", "mines", "gemsdb"):
                item = QTreeWidgetItem(self.catalog_tree, [self.source.itemText(index)])
                item.setData(0, Qt.UserRole, {"type": "combo", "index": index})
                self._combo_tree_items[index] = item

    def _tree_selected(self, item):
        data = item.data(0, Qt.UserRole) or {}
        kind = data.get("type")
        if kind in ("combo", "mines_branch", "derived"):
            index = data.get("index")
            if kind == "derived":
                index = self._find_combo_index(lambda e: e.get("path") == data.get("path")
                                               and e["kind"] in ("template", "template_row"))
            if index is not None and index >= 0:
                if kind == "mines_branch":
                    with QSignalBlocker(self.branch):
                        self.branch.setCurrentIndex(self.branch.findData(data["branch"]))
                with QSignalBlocker(self.source):
                    self.source.setCurrentIndex(index)
                self._source_changed(selected=item)
                return
        with QSignalBlocker(self.source):
            self.source.setCurrentIndex(-1)
        self._source_changed()
        self.pages.setCurrentIndex(1)
        self.title.setText(item.text(0))
        if kind == "catalog":
            self.full.show()
            self.template_summary.setText("当前未绑定可用模板")
            self.pages.setCurrentIndex(3)
        elif kind == "derived":
            self.source_info.setPlainText("未登记为可用模板\n" + str(data.get("path") or ""))
        elif kind == "psi_conflicts":
            self.pages.setCurrentIndex(1)
            details = data.get("details") or []
            lines = ["PSI/Nagra 2020 引用冲突（只读核验，不合并/不修复）"]
            for line in data.get("conflicts") or []:
                lines.append("  " + str(line))
            by_record = {}
            for detail in details:
                by_record.setdefault(detail.get("record_key"), []).append(detail)
            lines.append(f"受影响记录键 {len(by_record)} 个 · 明细 {len(details)} 条")
            for record_key in sorted(by_record):
                rows = by_record[record_key]
                lines.append(f"[{rows[0].get('kind')}] {record_key}  ({len(rows)} 条)")
                for detail in rows:
                    lines.append(
                        f"    {detail.get('match')}  {detail.get('stored')}"
                        f"  code={detail.get('code')}"
                        + (f"  candidates={detail.get('candidates')}"
                           if detail.get("candidates") else ""))
            self.source_info.setPlainText("\n".join(lines))
        else:
            self.source_info.setPlainText(str(data.get("text") or ""))

    def _sync_tree_from_combo(self, index):
        item = getattr(self, "_combo_tree_items", {}).get(index)
        if item is not None:
            self.catalog_tree.blockSignals(True)
            self.catalog_tree.setCurrentItem(item)
            self.catalog_tree.scrollToItem(item)
            self.catalog_tree.blockSignals(False)

    def _plan_identity(self):
        plan = self.plan or {}
        ref = (plan.get("inputs") or {}).get("source")
        ref = ref if isinstance(ref, dict) else {}
        table = plan.get("table") if isinstance(plan.get("table"), dict) else {}
        model = plan.get("model") if isinstance(plan.get("model"), dict) else {}
        from ..core import gem_source_registry as registry
        database = str(table.get("database") or "")
        if model.get("source_id"):
            source_id = model.get("source_id")
        elif database == registry.SUPCRTBL_DATABASE:
            source_id = registry.SUPCRTBL_ID
        elif database:
            source_id = "gems:" + Path(database).stem
        else:
            source_id = "gems:unknown"
        source_name = model.get("source_name") or (
            "SUPCRTBL" if source_id == registry.SUPCRTBL_ID
            else str(database or source_id))
        return dict(path=ref.get("path"), sha256=ref.get("sha256"),
                    source_id=source_id, source_name=source_name,
                    branch=model.get("source_branch"),
                    fingerprint=model.get("source_fingerprint") or ref.get("sha256"),
                    capabilities=model.get("source_capabilities"))

    def _verified_plan_source(self):
        """Return the verified, plan-bound template record for either engine path."""
        from ..core import gem_source_registry as registry
        from ..core.gem_preflight import verified_ct_source
        verified = verified_ct_source(self.plan)
        if isinstance(verified, dict):
            return verified
        ref = (self.plan.get("inputs") or {}).get("source") or {}
        table = registry.validate_supcrtbl_table(
            verified, expected_sha256=ref.get("sha256"),
            plan_table=self.plan.get("table"))
        caps = registry.supcrtbl_capabilities(table)
        return dict(path=str(Path(verified).resolve()), sha256=ref.get("sha256"),
                    source_id=registry.SUPCRTBL_ID, source_name="SUPCRTBL",
                    branch=None, fingerprint=ref.get("sha256"),
                    capabilities=caps, table=table, supported=True)

    def _load_sources(self):
        from ..core import gem_source_registry as registry
        self.source.blockSignals(True)
        self.source.clear()
        self._entries = []
        rows = registry.discover_templates()
        seen = set()

        def add(label, data, entry, enabled=True):
            self.source.addItem(label, data)
            self._entries.append(entry)
            if not enabled:
                item = self.source.model().item(self.source.count() - 1)
                if item is not None:
                    item.setEnabled(False)

        if self.plan is not None:
            ident = self._plan_identity()
            try:
                verified = self._verified_plan_source()
                entry = dict(kind="template", from_plan=True,
                             **{k: verified.get(k) for k in (
                                 "path", "sha256", "source_id", "source_name",
                                 "branch", "fingerprint", "capabilities")},
                             table=verified["table"], supported=True)
                add(f"{entry['source_name']} · 核验本模型的绑定模板", entry["source_id"], entry)
                seen.add((entry.get("path"), entry.get("sha256")))
                self.plan_error = None
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                self.plan_error = str(exc)
                entry = dict(kind="plan_error", **ident, error=self.plan_error)
                add("当前模型热力学源 · 核验失败", ident.get("source_id"), entry, enabled=True)
                seen.add((entry.get("path"), entry.get("sha256")))
        else:
            supported_rows = [row for row in rows if row.get("supported")]
            if supported_rows:
                first = supported_rows[0]
                entry = dict(kind="template", from_plan=False, **{
                    k: first.get(k) for k in (
                        "path", "sha256", "source_id", "source_name", "branch",
                        "fingerprint", "capabilities", "table")},
                    supported=True)
                label = (f"{first['source_name']} · Reaktoro {first['table'].get('version')}"
                         if first["source_id"] == registry.SUPCRTBL_ID
                         else f"{first['source_name']} · {first['source_id']}")
                add(label + f" · {Path(first['path']).name}", first["source_id"], entry)
                seen.add((first.get("path"), first.get("sha256")))
            else:
                entry = dict(kind="plan_error", source_id=None, source_name=None,
                             error="未发现已登记且可编译的 CT 热力学模板")
                add("未发现可验证的 CT 模板", None, entry)
        add("MINES DB19.1 · 本地目录 · 独立建模与单格核验", "gems:mines",
            dict(kind="mines"))
        if self.plan is None:
            for record in registry.list_gembase_sources():
                label = (f"{record.get('title') or record['id']} · "
                         f"{record.get('profile') or record.get('branch') or ''} · "
                         f"本地 GEMBASE 快照 · 独立建模与单格核验")
                add(label, record["id"],
                    dict(kind="gemsdb", record=record))
        for row in rows:
            key = (row.get("path"), row.get("sha256"))
            if key in seen:
                continue
            seen.add(key)
            entry = dict(kind="template_row", **{
                k: row.get(k) for k in (
                    "path", "sha256", "source_id", "source_name", "branch",
                    "fingerprint", "capabilities", "table", "supported",
                    "registration_error")})
            if self.plan is not None:
                # Reopened projects retain the source bound to their native plan.
                entry["from_plan"] = False
                entry["plan_other"] = True
                label = f"{row.get('source_name') or row.get('source_id')} · {Path(row.get('path','')).name}"
                add(label + " · 与当前绑定不同", row.get("source_id"), entry, enabled=False)
            else:
                status = "已登记" if row.get("supported") else "不可编译"
                label = (f"{row.get('source_name') or row.get('source_id')} · "
                         f"{Path(row.get('path','')).name} · {status}")
                add(label, row.get("source_id"), entry,
                    enabled=bool(row.get("supported")))
        self.source.blockSignals(False)

    def _show_template(self, entry):
        from ..core import gem_source_registry as registry
        data = entry["table"]
        caps = entry["capabilities"]
        window = registry.tp_window(caps)
        t0, t1, p0, p1 = window
        counts = Counter(rec["state"] for rec in data["species"])
        solids = [r["key"] for r in data["species"] if r["state"] == "Solid"]
        cap = registry.capability(caps, "ct_projection")
        scope = cap.get("window_scope") or "compiler_verified"
        aq = cap.get("aqueous") or {}
        provider = (f"Reaktoro {data.get('version')}"
                    if entry["source_id"] == registry.SUPCRTBL_ID
                    else str(data.get("version")))
        header = f"{entry['source_name']}"
        if entry.get("branch") is not None:
            header += f" · 分支 {entry['branch']}"
        lines = [
            header,
            f"来源 ID  {entry['source_id']}",
            f"来源指纹  {entry['fingerprint']}",
            f"{data['database']}",
            f"数据库 SHA-256  {data['sha256']}",
            provider,
            "",
            f"生成模板  {Path(entry['path']).name}",
            f"模板路径  {entry['path']}",
            f"模板 SHA-256  {entry['sha256']}",
            "",
            f"当前模板包含 {counts['Aqueous']} 条水相和 {counts['Solid']} 条固相记录。",
            f"候选固相  {' · '.join(solids)}",
            "",
            f"已登记能力：CT 投影编译（{cap.get('compiler')}）。",
            f"编译窗口 {t0:g}–{t1:g} °C、{p0/1e6:g}–{p1/1e6:g} MPa 绝压（{scope}；非数据库全局范围）。",
            f"水相 {aq.get('code','H')}/{aq.get('model','THelgeson')} "
            f"{aq.get('background','NaCl')} 背景，独立气相 {cap.get('gas','disabled')}。",
            "",
            "独立建模从空白选择开始。CT 生成会继承原岩和供液所需的组分。",
            "当前模板是已选物种的子集。数据许可需依据原始来源单独核对。",
        ]
        if data.get("balance_basis"):
            from frreact_core.geochemistry.v250.gem_redox import HIGH_T_NOTE
            lines.insert(0, HIGH_T_NOTE)
            lines.insert(0, "有限氧化还原研究模型 · 独立 O 与总 S · Ti 仅固相 · Na/K 明矾石为候选端元")
        self.source_info.setPlainText("\n".join(lines))
        self.source_template_sha256 = entry["sha256"]
        self.source_ref = {k: entry.get(k) for k in (
            "path", "sha256", "source_id", "source_name", "branch",
            "fingerprint", "capabilities")}
        self._verified_current = True
        self.design.setEnabled(True)
        self.next.setEnabled(not self.chemistry_only and not self.ct_issue)
        self.next.setToolTip(self.ct_issue)
        if self.ct_issue:
            self.ct_status.setText("CT 网格待填" if "待填" in self.ct_issue else "请检查 CT 网格")
            self.ct_status.setToolTip(self.ct_issue)
        self.full.setVisible(entry["source_id"] == registry.SUPCRTBL_ID)
        self.template_summary.setText(
            f"当前模板      {Path(entry['path']).name}\n\n"
            f"物种组成      水相 {counts['Aqueous']}    固相 {counts['Solid']}\n\n"
            f"编译范围      {t0:g}–{t1:g} °C    {p0/1e6:g}–{p1/1e6:g} MPa（绝压）\n\n"
            f"数据来源      {provider}")
        self.details.show()
        self.pages.setCurrentIndex(3)

    def _source_changed(self, *_args, selected=None):
        if selected is None:
            self._sync_tree_from_combo(self.source.currentIndex())
        self.details.setChecked(False)
        self.details.hide()
        self.source_info.clear()
        self.ct_status.setToolTip("")
        self.next.setToolTip("")
        self.pages.setCurrentIndex(0)
        self.title.setText("热力学数据源")
        self.next.setEnabled(False)
        self.design.setEnabled(False)
        self._mines_sha = self._gembase_record = None
        self.ct_status.clear()
        self.source_template_sha256 = None
        self.source_ref = None
        self._verified_current = False
        index = self.source.currentIndex()
        entry = self._entries[index] if 0 <= index < len(self._entries) else None
        if entry is None:
            return
        root = selected or self._combo_tree_items.get(index)
        if root:
            while root.parent():
                root = root.parent()
            self.title.setText(root.text(0))
        self.pages.setCurrentIndex(2 if entry.get("kind") in ("mines", "gemsdb") else 1)
        if entry.get("kind") in ("mines", "gemsdb"):
            self._configure_library_page(entry)
            self._reset_mines()
            self.ct_status.setText("仅独立建模")
            if entry.get("kind") == "mines":
                if not self.directory.text().strip():
                    from ..core.gem_source_registry import discover_mines_directory
                    default = discover_mines_directory()
                    if default:
                        self.directory.setText(str(default))
                        self.info.setText("请选择分支并核验目录。")
                        return
                self._inspect()
            else:
                self._inspect_gembase(entry)
            return
        from ..core import gem_source_registry as registry
        try:
            if entry.get("kind") == "plan_error":
                from ..core.gem_preflight import verify_ct_source
                if self.plan is not None:
                    verify_ct_source(self.plan)
                raise ValueError(entry.get("error") or "当前模型来源核验失败")
            if entry.get("from_plan"):
                verified = self._verified_plan_source()
                entry.update(path=verified["path"], sha256=verified["sha256"],
                             source_id=verified["source_id"],
                             source_name=verified["source_name"],
                             branch=verified["branch"],
                             fingerprint=verified["fingerprint"],
                             capabilities=verified["capabilities"],
                             table=verified["table"])
                if entry["sha256"] != (self._plan_identity().get("sha256")):
                    raise ValueError("来源模板摘要与当前模型绑定不符")
            else:
                if entry.get("plan_other"):
                    raise ValueError("该数据源与当前模型绑定不同")
                resolved = registry.resolve_ct_source(
                    dict(path=entry["path"], sha256=entry["sha256"]),
                    require_supported=True)
                entry.update(path=resolved["path"], sha256=resolved["sha256"],
                             source_id=resolved["source_id"],
                             source_name=resolved["source_name"],
                             branch=resolved["branch"],
                             fingerprint=resolved["fingerprint"],
                             capabilities=resolved["capabilities"],
                             table=resolved["table"])
            if not registry.supports(entry["capabilities"], "ct_projection"):
                raise ValueError(registry.capability(entry["capabilities"], "ct_projection").get("reason")
                                 or "该数据源未登记 CT 投影编译能力")
            self._show_template(entry)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            self.source_info.setPlainText(f"无法加载生成模板\n{exc}")

    def accept(self):
        if (self.next.isEnabled() and self._verified_current and self.source_ref
                and self.source.currentData() != "gems:mines"
                and self.source_template_sha256 == self.source_ref.get("sha256")):
            super().accept()

    def _build_mines(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.directory = QLineEdit()
        self.directory.setPlaceholderText("MINES 本地数据库目录（只读核验）")
        self.directory.returnPressed.connect(self._inspect)
        self.directory.textChanged.connect(self._directory_changed)
        browse = self.browse_button = QPushButton("选择目录…")
        browse.clicked.connect(self._browse)
        check = self.check_button = QPushButton("核验目录")
        check.clicked.connect(self._inspect)
        row.addWidget(self.directory, 1)
        row.addWidget(browse)
        row.addWidget(check)
        layout.addLayout(row)
        branch_row = QHBoxLayout()
        self.branch_label = QLabel("相分支")
        branch_row.addWidget(self.branch_label)
        self.branch = QComboBox()
        self.branch.addItem("withoutss · 无固溶体", "withoutss")
        self.branch.addItem("withss · 含固溶体", "withss")
        branch_row.addWidget(self.branch, 1)
        layout.addLayout(branch_row)
        self.counts = plain("")
        layout.addWidget(self.counts)
        self.info = plain("请选择目录后核验。")
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.mines_cell = QPushButton("闭合单格原生核验…")
        self.mines_cell.setEnabled(False)
        self.mines_cell.setToolTip(
            "使用已登记的单格配方编译器；不启用通用 CT 网格投影或生产提交")
        self.mines_cell.clicked.connect(self._open_mines_cell)
        layout.addWidget(self.mines_cell)
        body = QHBoxLayout()
        left = QVBoxLayout()
        left.addWidget(QLabel("目录分类"))
        self.kinds = QListWidget()
        self.kinds.currentRowChanged.connect(self._filter)
        left.addWidget(self.kinds, 1)
        right = QVBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("筛选记录")
        self.search.textChanged.connect(self._filter)
        right.addWidget(self.search)
        self.records = QPlainTextEdit()
        self.records.setReadOnly(True)
        right.addWidget(self.records, 1)
        body.addLayout(left, 1)
        body.addLayout(right, 2)
        layout.addLayout(body, 1)
        self.branch.currentIndexChanged.connect(self._branch_changed)
        self.pages.addWidget(page)

    def _configure_library_page(self, entry):
        gemsdb = entry.get("kind") == "gemsdb"
        self.branch_label.setVisible(not gemsdb)
        self.branch.setVisible(not gemsdb)
        self.branch.setEnabled(not gemsdb)
        self.browse_button.setVisible(not gemsdb)
        self.check_button.setVisible(not gemsdb)
        self.directory.setReadOnly(gemsdb)
        self.directory.setVisible(not gemsdb)
        self.mines_cell.setVisible(not gemsdb)
        if gemsdb:
            record = entry.get("record") or {}
            with QSignalBlocker(self.directory):
                self.directory.setText(str(record.get("path") or ""))
            self.mines_cell.setToolTip(
                "GEMBASE 快照请使用下方「独立化学建模…」完成闭合单格核验")
        else:
            with QSignalBlocker(self.directory):
                self.directory.setText(self._mines_directory)
            self.mines_cell.setToolTip(
                "使用已登记的单格配方编译器；不启用通用 CT 网格投影或生产提交")

    def _inspect_gembase(self, entry):
        from ..core import gem_gembase as gembase
        record = entry.get("record") or {}
        path = self.directory.text().strip() or str(record.get("path") or "")
        try:
            if not path:
                raise ValueError("缺少 GEMBASE 数据目录")
            data = gembase.inspect_source(path, record.get("id"), record.get("branch"))
            if record.get("fingerprint") and data["fingerprint"] != record["fingerprint"]:
                raise ValueError("GEMBASE 目录内容已变化，请重新选择来源")
            self.groups = _groups(data)
            self._gembase_record = dict(record)
            self._gembase_record.update(path=str(Path(path).resolve()),
                                        fingerprint=data["fingerprint"],
                                        sha256=data["fingerprint"],
                                        branch=data["branch"])
            self._mines_sha = data["fingerprint"]
            entry["record"] = dict(self._gembase_record)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.info.setText(f"核验失败 · {exc}")
            return
        review = _recipe_review(self.recipes, data["ic_symbols"],
                                data.get("aqueous_formula_tokens"))
        self.info.setText(("\n".join([
            f"GEMBASE 只读快照 · {data['profile']} · 分支 {data['branch']}",
            f"已核验 {len(data['files'])} 对文件 · 数据许可需单独核对",
            f"源记录 SHA-256  {data['fingerprint']}",
            f"独立组分 ({len(data['ic_symbols'])})  {'  '.join(data['ic_symbols'])}",
            f"水相 DC {len([k for k in data['dcomp_keys'] if k.startswith('a:')])} · "
            f"固相/相 {len(data['phase_keys'])} · 反应 {len(data['reacdc_keys'])}",
            "原生能力：闭合单格水相 D/H/1；独立气相仅 gas=-；通用 CT 投影未登记。",
            review,
        ])).strip())
        self._show_counts(data)
        self.search.clear()
        for name, rows in self.groups:
            self.kinds.addItem(f"{name}  {len(rows)}")
        self.kinds.setCurrentRow(0)
        self.design.setEnabled(True)

    def _show_counts(self, data):
        self.info.hide()
        self.details.show()
        conflicts = len(data.get("conflicts") or [])
        self.counts.setText(
            f"独立组分 {len(data['ic_symbols'])}     物种 {len(data['dcomp_keys'])}     相 {len(data['phase_keys'])}"
            + (f"     引用冲突 {conflicts} 类" if conflicts else "")
            + ("     供液需复核" if _recipe_review(self.recipes, data["ic_symbols"]) else ""))
        self.counts.show()

    def _browse(self):
        path = QFileDialog.getExistingDirectory(
            self, "选择 MINES 数据库目录", self.directory.text().strip())
        if path:
            self.directory.setText(path)
            self._inspect()

    def _folders(self):
        from .gem_database_folders import GemDatabaseFolders
        dialog = GemDatabaseFolders(self)
        if dialog.exec() == QDialog.Accepted:
            source_id = dialog.selected_source()
            path = dialog.paths.currentText()
            index = self.source.findData(source_id)
            if source_id == "gems:mines":
                self._mines_directory = path
            elif source_id and self.plan is None:
                from ..core.gem_gembase import PROFILES
                profile = PROFILES[source_id]
                record = dict(id=source_id, path=path, title=profile["title"], branch=profile["branch"])
                if index < 0:
                    index = len(self._entries)
                    self.source.addItem(record["title"], source_id)
                    self._entries.append(dict(kind="gemsdb", record=record))
                    self._populate_catalog_tree()
                else:
                    self._entries[index]["record"] = record
            if source_id and index >= 0:
                with QSignalBlocker(self.source):
                    self.source.setCurrentIndex(index)
                self._source_changed()
        dialog.deleteLater()

    def _reset_mines(self):
        self.details.setChecked(False)
        self.details.hide()
        self.info.show()
        self.counts.hide()
        self._mines_sha = None
        self._gembase_record = None
        entry = (self._entries[self.source.currentIndex()]
                 if 0 <= self.source.currentIndex() < len(self._entries) else {})
        if entry.get("kind") in ("mines", "gemsdb"):
            self.design.setEnabled(False)
        self.groups = []
        self.kinds.clear()
        self.records.clear()
        self.info.setText("请选择目录后核验。" if entry.get("kind") != "gemsdb"
                          else "请选择已登记 GEMBASE 来源。")
        if hasattr(self, "mines_cell"):
            self.mines_cell.setEnabled(False)

    def _directory_changed(self):
        if self.source.currentData() == "gems:mines":
            self._mines_directory = self.directory.text().strip()
        # Never leave records or counts from a previously inspected directory
        # visible against the new path; the user explicitly inspects again.
        self._reset_mines()

    def _branch_changed(self):
        if self.source.currentData() == "gems:mines":
            self._sync_tree_from_combo(self.source.currentIndex())
            self._inspect()

    def _inspect(self):
        from ..core.gem_mines import inspect_mines
        self._reset_mines()
        path = self.directory.text().strip()
        if not path:
            return
        try:
            data = inspect_mines(path, branch=self.branch.currentData())
            self.groups = _groups(data)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.info.setText(f"核验失败 · {exc}")
            return
        self.info.setText((f"分支 {data['branch']} · 已核验 {len(data['files'])} 对文件 · 数据许可需单独核对\n"
                           f"源记录 SHA-256  {data['fingerprint']}\n"
                           f"独立组分  {'  '.join(data['ic_symbols'])}\n"
                           + _recipe_review(self.recipes, data['ic_symbols'], data.get('aqueous_formula_tokens'))).strip())
        self._show_counts(data)
        self.search.clear()
        for name, rows in self.groups:
            self.kinds.addItem(f"{name}  {len(rows)}")
        self.kinds.setCurrentRow(0)
        self.mines_cell.setEnabled(True)
        self._mines_sha = data["fingerprint"]
        if self.source.currentData() == "gems:mines":
            self.design.setEnabled(True)

    def _open_full_catalog(self, initial_elements=None):
        from .gem_thermo_catalog import GemFullCatalogDialog
        dialog = GemFullCatalogDialog(self, initial_elements=initial_elements)
        dialog.exec()
        entry = dialog.open_entry
        dialog.deleteLater()
        if entry is not None:
            self._launch_design(entry)

    def _open_user_library(self):
        from .gem_thermo_catalog import GemUserLibraryDialog
        dialog = GemUserLibraryDialog(self)
        dialog.exec()
        dialog.deleteLater()

    def _launch_design(self, entry):
        from .gem_chemical_design import GemChemicalDesign
        dialog = GemChemicalDesign(entry, self)
        dialog.exec()
        dialog.deleteLater()

    def _open_design(self):
        """A chemistry draft never accepts the picker or touches the parent CT."""
        if not self.design.isEnabled() or self.source.currentIndex() < 0:
            return
        from .gem_chemical_design import GemChemicalDesign
        from ..core import gem_source_registry as registry
        from PySide6.QtWidgets import QMessageBox
        try:
            entry = self._entries[self.source.currentIndex()]
            if entry["kind"] == "mines":
                record = registry.mines_source_record(self.directory.text().strip(),
                                                      self.branch.currentData())
                if record["sha256"] != self._mines_sha:
                    self._reset_mines()
                    raise ValueError("MINES 内容已变化，请重新核验目录。")
                entry = dict(kind="mines", record=record)
            elif entry["kind"] == "gemsdb":
                record = self._gembase_record
                if not record or record.get("fingerprint") != self._mines_sha:
                    self._reset_mines()
                    raise ValueError("GEMBASE 内容已变化，请重新核验来源。")
                fresh = registry.gembase_source_record(
                    record["path"], record["id"], record["branch"])
                if fresh["fingerprint"] != record.get("fingerprint"):
                    self._reset_mines()
                    raise ValueError("GEMBASE 内容已变化，请重新核验来源。")
                entry = dict(kind="gemsdb", record=record)
            else:
                resolved = registry.resolve_ct_source(
                    self.source_ref, require_supported=False)
                if (not resolved.get("supported") and
                        (registry.capability(resolved, "closed_cell") or {}).get(
                            "compiler") != "frreact.gem_supcrtbl_full"):
                    registry.resolve_ct_source(self.source_ref, require_supported=True)
                entry = resolved
            dialog = GemChemicalDesign(entry, self)
            dialog.exec()
            dialog.deleteLater()
        except (ValueError, OSError, TypeError, KeyError, RuntimeError) as exc:
            QMessageBox.warning(self, "无法打开独立化学体系", str(exc))

    def _open_mines_cell(self):
        entry = (self._entries[self.source.currentIndex()]
                 if 0 <= self.source.currentIndex() < len(self._entries) else {})
        if not self.groups or entry.get("kind") != "mines":
            return
        from .gem_mines_cell import MinesCellDialog
        dialog = MinesCellDialog(self.directory.text().strip(),
                                 self.branch.currentData(), self)
        dialog.exec()
        dialog.deleteLater()

    def _filter(self):
        i = self.kinds.currentRow()
        if not 0 <= i < len(self.groups):
            return
        term = self.search.text().casefold().strip()
        rows = self.groups[i][1]
        self.records.setPlainText("\n".join(r for r in rows if term in r.casefold()))
