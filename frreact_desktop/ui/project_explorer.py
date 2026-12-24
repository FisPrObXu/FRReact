"""Left dock: Project Explorer over the scientific object graph."""
from __future__ import annotations

from collections import defaultdict

import json

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction, QColor, QFont, QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMenu, QMessageBox, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget,
)

from ..core.model_copy import (TEMPLATE_KINDS, delete_unreferenced_revision,
                               duplicate_revision_as_model, revision_references,
                               template_payload)

STATUS_COLORS = {
    "CANCELLED": "#526070",
    "COMPLETED": "#2f855a", "RUNNING": "#2b6cb0", "PAUSED": "#b7791f",
    "FAILED": "#c53030", "REJECTED": "#c53030", "QUEUED": "#805ad5",
    "DRAFT": "#718096", "ARCHIVED": "#718096", "SUPERSEDED": "#718096",
}
STATUS_LABELS = {
    "CANCELLED": "已取消",
    "COMPLETED": "已完成", "RUNNING": "运行中", "PAUSED": "已暂停",
    "FAILED": "失败", "REJECTED": "已拒绝", "QUEUED": "排队中",
    "DRAFT": "草稿", "ARCHIVED": "已归档", "SUPERSEDED": "已被取代",
    "PREFLIGHT": "预检",
}


class ProjectExplorer(QWidget):
    selectionChanged = Signal(str, str)   # object type, object id

    def __init__(self, context, parent: QWidget | None = None):
        super().__init__(parent)
        self.context = context
        self._result_rows = None
        self._include_archived_projects = False
        self._build()
        self.rename_shortcut = QShortcut(QKeySequence("F2"), self.tree)
        self.rename_shortcut.setContext(Qt.WidgetShortcut)
        self.rename_shortcut.activated.connect(self._rename_project)
        context.catalogChanged.connect(self.reload)
        self.reload()

    # -------------------------------------------------------------------- UI
    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("筛选项目、样品、运行…")
        self.filter.setClearButtonEnabled(True)
        self.filter.textChanged.connect(self._apply_filter)
        layout.addWidget(self.filter)

        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setAlternatingRowColors(False)
        self.tree.setIndentation(14)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._context_menu)
        self.copy_shortcut = QShortcut(QKeySequence.Copy, self.tree)
        self.copy_shortcut.activated.connect(self._copy_selected)
        self.delete_shortcut = QShortcut(QKeySequence.Delete, self.tree)
        self.delete_shortcut.activated.connect(self._delete_selected)
        self.paste_shortcut = QShortcut(QKeySequence.Paste, self.tree)
        self.paste_shortcut.activated.connect(self._paste_clipboard)
        self.tree.itemSelectionChanged.connect(self._on_selection)
        self.tree.itemDoubleClicked.connect(self._on_double_click)
        layout.addWidget(self.tree, 1)


    # ---------------------------------------------------------------- content
    def set_result_rows(self, rows=None, include_archived_projects: bool = False) -> None:
        self._result_rows = rows
        self._include_archived_projects = include_archived_projects
        self.reload()

    def reload(self) -> None:
        expanded = self._expanded_paths()
        selected = self._selected_path()
        self.tree.blockSignals(True)
        self.tree.clear()

        project_root = QTreeWidgetItem(["科研项目"])
        project_root.setData(0, Qt.UserRole, ("group", "projects"))
        self.tree.addTopLevelItem(project_root)

        rows = self._result_rows
        if rows is None:
            rows = self.context.catalog.list_runs(
                scientific_overview=True, observations=False,
                include_archived_projects=False, limit=800)
        runs_by_project = defaultdict(list)
        for row in rows:
            runs_by_project[row["project_id"]].append(row)
        projects = self.context.catalog.list_projects(include_archive=True)
        from ..core.task_scope import archived_project, formal_history
        formal = formal_history(self.context.catalog)
        archived = [p for p in projects if archived_project(p, formal)]
        project_root.setText(0, f"科研项目 ({len(projects)-len(archived)})")
        archive_root = QTreeWidgetItem([f"归档项目 ({len(archived)})"])
        archive_root.setData(0, Qt.UserRole, ("group","archives"))
        if archived:
            self.tree.addTopLevelItem(archive_root)
        for project in projects:
            project_item = QTreeWidgetItem([project["title"] or project["name"]])
            project_item.setData(0, Qt.UserRole, ("project", project["id"]))
            project_item.setToolTip(0, project["description"] or "")
            font = project_item.font(0)
            font.setBold(True)
            project_item.setFont(0, font)
            if archived_project(project, formal):
                archive_root.addChild(project_item)
                project_item.setData(0, Qt.UserRole, ("archive_project",project["id"]))
                if not self._include_archived_projects:
                    continue
            else:
                project_root.addChild(project_item)

            sample_rows = self.context.catalog.query(
                "SELECT * FROM samples WHERE project_id=? ORDER BY name", (project["id"],))
            sample_item = self._category(project_item, f"样品 ({len(sample_rows)})", "samples")
            for sample in sample_rows:
                child = QTreeWidgetItem([sample["name"]])
                child.setData(0, Qt.UserRole, ("sample", sample["id"]))
                sample_item.addChild(child)

            models = self.context.catalog.query(
                "SELECT * FROM models WHERE project_id=? ORDER BY created", (project["id"],))
            model_root = self._category(project_item, f"模型 ({len(models)})", "models")
            for model in models:
                model_item = QTreeWidgetItem([model["title"] or model["name"]])
                model_item.setData(0, Qt.UserRole, ("model", model["id"]))
                model_root.addChild(model_item)
                revisions = [row for row in self.context.project_service.list_revisions(project["id"])
                             if row["model_id"] == model["id"]]
                revision_item = self._category(model_item, f"版本 ({len(revisions)})", "revisions")
                for revision in revisions:
                    child = QTreeWidgetItem([f"{revision['name']} · {revision['title']}"])
                    child.setData(0, Qt.UserRole, ("revision", revision["id"]))
                    child.setToolTip(0, revision.get("content_hash", "")[:24])
                    revision_item.addChild(child)
                revision_item.setExpanded(len(revisions) <= 3)
            model_root.setExpanded(True)

            from ..core.geological_model import is_preparation
            removed = {r[0] for r in self.context.catalog.query(
                "SELECT object_id FROM desktop_removed WHERE kind='prepared_design'")}
            previews = [r for r in self.context.project_service.list_revisions(project["id"])
                        if r["id"] not in removed and is_preparation(r["spec"])]
            experiments = self.context.catalog.query(
                "SELECT * FROM desktop_experiments WHERE project_id=? ORDER BY name", (project["id"],))
            experiment_item = self._category(project_item, f"实验计划 ({len(experiments)+len(previews)})", "experiments")
            for revision in previews:
                child = QTreeWidgetItem([f"G → W → N · {revision['name']} · 待登记"])
                child.setData(0, Qt.UserRole, ("prepared_design",revision["id"]))
                experiment_item.addChild(child)
            for experiment in experiments:
                child = QTreeWidgetItem([experiment["title"] or experiment["name"]])
                child.setData(0, Qt.UserRole, ("experiment", experiment["id"]))
                scenarios = self.context.catalog.query(
                    "SELECT * FROM desktop_scenarios WHERE experiment_id=? ORDER BY branch",
                    (experiment["id"],))
                for scenario in scenarios:
                    prefix = f"分支 {scenario['branch']} · " if scenario["branch"] else ""
                    scenario_item = QTreeWidgetItem([prefix + (scenario["title"] or scenario["name"])])
                    scenario_item.setData(0, Qt.UserRole, ("scenario", scenario["id"]))
                    child.addChild(scenario_item)
                experiment_item.addChild(child)
                child.setExpanded(len(scenarios) <= 8)

            runs = runs_by_project[project["id"]]
            label = "结果浏览器当前筛选" if self._result_rows is not None else "科研计算"
            run_item = self._category(project_item, f"{label} ({len(runs)})", "runs")
            for run in runs:
                status = str(run["status"])
                label = f"{run['title'] or run['name']}"
                child = QTreeWidgetItem([label])
                child.setData(0, Qt.UserRole, ("run", run["id"]))
                child.setForeground(0, QColor(STATUS_COLORS.get(status, "#4a5568")))
                child.setText(0, ("● " if status == "COMPLETED" else
                                  "◐ " if status == "RUNNING" else
                                  "○ " if status in ("FAILED", "REJECTED") else "· ")
                             + label)
                child.setToolTip(0, f"{STATUS_LABELS.get(status, status)} · "
                                    f"{run['accepted_s'] or 0:.3g} s · 网格 {run['grid'] or '—'}")
                run_item.addChild(child)

            analyses = self.context.catalog.list_analyses(project["id"])
            analysis_item = self._category(project_item, f"分析方案 ({len(analyses)})", "analyses")
            for analysis in analyses:
                child = QTreeWidgetItem([analysis["title"] or analysis["name"]])
                child.setData(0, Qt.UserRole, ("analysis", analysis["id"]))
                analysis_item.addChild(child)

            if self.context.current_project_id == project["id"]:
                project_item.setExpanded(True)

        database_root = QTreeWidgetItem(["热力学数据库"])
        database_root.setData(0, Qt.UserRole, ("group", "databases"))
        self.tree.addTopLevelItem(database_root)
        systems = QTreeWidgetItem(["GEMS3K"])
        systems.setData(0, Qt.UserRole, ("gem_systems", "gem-systems"))
        database_root.addChild(systems)
        for database in self.context.catalog.list_databases():
            child = QTreeWidgetItem([database["title"] or database["name"]])
            child.setData(0, Qt.UserRole, ("database", database["id"]))
            child.setToolTip(0, (database["sha256"] or "")[:24])
            database_root.addChild(child)

        self._restore_expanded(expanded)
        if selected:
            self._select_path(selected)
        self.tree.blockSignals(False)
        self._apply_filter(self.filter.text())

    def _category(self, parent: QTreeWidgetItem, label: str, key: str) -> QTreeWidgetItem:
        item = QTreeWidgetItem([label])
        item.setData(0, Qt.UserRole, ("category", key))
        item.setForeground(0, QColor("#4a5568"))
        parent.addChild(item)
        return item

    # --------------------------------------------------------------- filtering
    def _apply_filter(self, text: str) -> None:
        text = text.strip().lower()
        for index in range(self.tree.topLevelItemCount()):
            self._filter_item(self.tree.topLevelItem(index), text)

    def _filter_item(self, item: QTreeWidgetItem, text: str) -> bool:
        from .language import tr
        own = not text or text in item.text(0).lower() or text in tr(item.text(0)).lower()
        child_visible = False
        for index in range(item.childCount()):
            child_visible |= self._filter_item(item.child(index), text)
        visible = own or child_visible or not text
        item.setHidden(not visible)
        if text and child_visible:
            item.setExpanded(True)
        return visible

    # --------------------------------------------------------------- selection
    def _current_payload(self) -> tuple[str, str] | None:
        items = self.tree.selectedItems()
        if not items:
            return None
        data = items[0].data(0, Qt.UserRole)
        return tuple(data) if data else None  # type: ignore[return-value]

    def _on_selection(self) -> None:
        payload = self._current_payload()
        if not payload:
            return
        kind, object_id = payload
        if kind == "project":
            self.context.set_project(object_id)
        elif kind == "run":
            self.context.set_run(object_id)
        self.selectionChanged.emit(kind, object_id)

    def _on_double_click(self, item: QTreeWidgetItem, column: int) -> None:
        data = item.data(0, Qt.UserRole)
        if not data:
            return
        kind, object_id = data
        if kind=="archive_project":
            self.context.open_tab("results",{"archive_id":object_id})
        elif kind == "run":
            self.context.open_tab("run", {"run_id": object_id})
        elif kind in ("database","gem_systems"):
            self.context.open_tab("databases", {"database_id": object_id})
        elif kind == "revision":
            self.context.open_tab("model", {"revision_id": object_id})
        elif kind == "model":
            versions = self.context.project_service.list_revisions(self._project_of_model(object_id))
            latest = next((v for v in versions if v["model_id"]==object_id), None)
            self.context.open_tab("model", {"revision_id":latest["id"]} if latest else {})
        elif kind == "sample":
            self.context.open_tab("view3d", {"sample_id": object_id})

    def _context_menu(self, position) -> None:
        item = self.tree.itemAt(position)
        if not item:
            return
        self.tree.setCurrentItem(item)
        payload = self._current_payload()
        if not payload:
            return
        kind, object_id = payload
        menu = QMenu(self)
        if kind == "run":
            open_action = QAction("打开结果", self)
            open_action.triggered.connect(
                lambda: self.context.open_tab("run", {"run_id": object_id}))
            menu.addAction(open_action)
            row = self.context.catalog.get_run(object_id)
            if row and json.loads(row["meta_json"] or "{}").get("campaign_role")=="geohistory":
                design = QAction("查看地史实验设计…", self)
                design.triggered.connect(lambda: self.context.open_tab("experiments", {"project_id":row["project_id"]}))
                menu.addAction(design)
            view_action = QAction("三维查看", self)
            view_action.triggered.connect(
                lambda: self.context.open_tab("view3d", {"run_id": object_id}))
            menu.addAction(view_action)
            mark = QAction("标记为收藏 / 取消收藏", self)
            mark.triggered.connect(lambda: self._toggle_favorite(object_id))
            menu.addAction(mark)
        elif kind == "project":
            menu.addAction("重命名项目…", lambda: self._rename_project(object_id))
            self._project_model_actions(menu, object_id)
            export_action = QAction("导出项目…", self)
            export_action.triggered.connect(lambda: self._export_project(object_id))
            menu.addAction(export_action)
        elif kind == "model":
            revisions = self.context.project_service.list_revisions(self._project_of_model(object_id))
            latest = next((v for v in revisions if v["model_id"]==object_id), None)
            open_main = QAction("打开模型编辑器", self)
            open_main.triggered.connect(lambda: self.context.open_tab(
                "model", {"revision_id": latest["id"]} if latest else {}))
            menu.addAction(open_main)
            open_window = QAction("在新窗口打开", self)
            open_window.triggered.connect(lambda: self._open_model_window(
                self._project_of_model(object_id), latest["id"] if latest else ""))
            menu.addAction(open_window)
            if latest:
                compare_action = QAction("与其他模型比较…", self)
                compare_action.triggered.connect(
                    lambda: self._compare_revision(latest["id"]))
                menu.addAction(compare_action)
                duplicate = QAction("复制模型（生成副本）", self)
                duplicate.triggered.connect(
                    lambda: self._duplicate_revision(latest["id"]))
                menu.addAction(duplicate)
                template_action = QAction("保存为模型模板…", self)
                template_action.triggered.connect(
                    lambda: self._save_revision_template(latest["id"]))
                menu.addAction(template_action)
                history = QAction("查看版本历史", self)
                history.triggered.connect(
                    lambda: self._show_revision_history(latest["id"]))
                menu.addAction(history)
        elif kind == "revision":
            open_main = QAction("打开模型编辑器", self)
            open_main.triggered.connect(lambda: self.context.open_tab(
                "model", {"revision_id": object_id}))
            menu.addAction(open_main)
            open_window = QAction("在新窗口打开", self)
            open_window.triggered.connect(lambda: self._open_model_window(
                self._project_of_revision(object_id), object_id))
            menu.addAction(open_window)
            readonly = QAction("只读对照窗口", self)
            readonly.triggered.connect(lambda: self._open_model_window(
                self._project_of_revision(object_id), object_id, read_only=True))
            menu.addAction(readonly)
            copy_action = QAction("复制参数到其他项目…", self)
            copy_action.triggered.connect(lambda: self._open_copy_wizard(object_id))
            menu.addAction(copy_action)
            compare_action = QAction("与其他模型比较…", self)
            compare_action.triggered.connect(lambda: self._compare_revision(object_id))
            menu.addAction(compare_action)
            copy_model = QAction("复制模型（生成副本）", self)
            copy_model.triggered.connect(lambda: self._duplicate_revision(object_id))
            menu.addAction(copy_model)
            template_action = QAction("保存为模型模板…", self)
            template_action.triggered.connect(lambda: self._save_revision_template(object_id))
            menu.addAction(template_action)
            history = QAction("查看版本历史", self)
            history.triggered.connect(lambda: self._show_revision_history(object_id))
            menu.addAction(history)
            archive = QAction("归档/取消归档", self)
            archive.triggered.connect(lambda: self._toggle_revision_archive(object_id))
            menu.addAction(archive)
            provenance = QAction("查看复制来源/追溯", self)
            provenance.triggered.connect(lambda: self._show_provenance(object_id))
            menu.addAction(provenance)
            delete_action = QAction("删除未引用草案", self)
            delete_action.triggered.connect(lambda: self._delete_revision(object_id))
            menu.addAction(delete_action)
        elif kind in ("experiment", "scenario", "prepared_design") or payload == ("category", "experiments"):
            labels = {"category": "删除全部实验计划…", "experiment": "删除实验矩阵…",
                      "scenario": "删除方案…", "prepared_design": "删除待登记计划…"}
            if kind != "category" or item.childCount():
                menu.addAction(labels[kind], self._delete_selected)
        elif kind == "database":
            compare_action = QAction("数据库对比", self)
            compare_action.triggered.connect(
                lambda: self.context.open_tab("databases", {"database_id": object_id}))
            menu.addAction(compare_action)
        if kind in ("project", "run"):
            menu.addSeparator()
            remove = QAction("删除项目…" if kind == "project" else "删除计算结果…", self)
            remove.triggered.connect(lambda: self._remove(kind, object_id))
            menu.addAction(remove)
        if not menu.isEmpty():
            menu.exec(self.tree.viewport().mapToGlobal(position))

    # ------------------------------------------------------------ model actions
    def _rename_project(self, project_id=None):
        if not project_id:
            kind, project_id = self._current_payload() or ("", "")
            if kind != "project":
                return
        project = self.context.catalog.get_project(project_id)
        if not project:
            return
        title, ok = QInputDialog.getText(self, "重命名项目", "项目显示名称",
                                         text=project["title"] or project["name"])
        if ok and title.strip() != project["title"]:
            try:
                self.context.catalog.rename_project(project_id, title)
            except ValueError as exc:
                QMessageBox.warning(self, "重命名项目", str(exc))
                return
            self.context.changed()

    def _project_of_revision(self, revision_id: str) -> str:
        rows = self.context.catalog.query(
            "SELECT m.project_id FROM model_revisions rv JOIN models m ON m.id=rv.model_id"
            " WHERE rv.id=?", (revision_id,))
        return str(rows[0]["project_id"]) if rows else ""

    def _project_of_model(self, model_id: str) -> str:
        rows = self.context.catalog.query("SELECT project_id FROM models WHERE id=?",
                                          (model_id,))
        return str(rows[0]["project_id"]) if rows else ""

    def _project_model_actions(self, menu: QMenu, project_id: str) -> None:
        revisions = self.context.project_service.list_revisions(project_id)
        latest = revisions[0] if revisions else None
        open_window = QAction("在新窗口打开模型", self)
        open_window.triggered.connect(lambda: self._open_model_window(
            project_id, latest["id"] if latest else ""))
        menu.addAction(open_window)
        if latest:
            readonly = QAction("只读对照窗口", self)
            readonly.triggered.connect(
                lambda: self._open_model_window(project_id, latest["id"], read_only=True))
            menu.addAction(readonly)
            copy_action = QAction("复制模型参数到其他项目…", self)
            copy_action.triggered.connect(lambda: self._open_copy_wizard(latest["id"]))
            menu.addAction(copy_action)
        delete_draft = QAction("删除未引用模型草案…", self)
        delete_draft.triggered.connect(self._delete_project_drafts)
        menu.addAction(delete_draft)

    def _open_model_window(self, project_id: str, revision_id: str = "",
                           read_only: bool = False) -> None:
        manager = getattr(self.context, "model_windows", None)
        if manager is None:
            self.context.notify("模型窗口管理器不可用")
            return
        try:
            manager.open(project_id, revision_id, read_only=read_only)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "无法打开模型窗口", str(exc))

    def _open_copy_wizard(self, source_revision_id: str = "") -> None:
        from .model_copy_wizard import ModelCopyWizard
        wizard = ModelCopyWizard(
            self.context, self,
            default_target_project=self.context.current_project_id or "",
            default_source_revision=source_revision_id)
        wizard.exec()
        if wizard.result:
            self.reload()

    def _show_provenance(self, revision_id: str) -> None:
        rows = self.context.catalog.query(
            "SELECT meta_json FROM model_revisions WHERE id=?", (revision_id,))
        meta = {}
        if rows:
            try:
                meta = json.loads(rows[0]["meta_json"] or "{}")
            except (TypeError, ValueError):
                meta = {}
        provenance = meta.get("model_copy")
        if not provenance:
            QMessageBox.information(self, "复制来源", "该模型版本不是通过跨项目复制生成。")
            return
        text = "\n".join([
            f"来源项目：{provenance.get('source_project', '')}",
            f"来源模型：{provenance.get('source_model', '')}",
            f"来源版本：{provenance.get('source_revision_name', '')}"
            f"（{provenance.get('source_revision', '')}）",
            f"复制标签页：{', '.join(provenance.get('tabs') or [])}",
            f"类别映射：{json.dumps(provenance.get('material_mapping') or {}, ensure_ascii=False)}",
            f"重新计算项：{len(provenance.get('recomputed') or [])}",
            f"时间：{provenance.get('created', '')}",
        ])
        QMessageBox.information(self, "复制来源/追溯", text)

    def _remove(self, kind, key):
        from .remove_dialog import confirm_delete
        confirm_delete(self, self.context, kind, [key])

    def _delete_selected(self) -> None:
        payload = self._current_payload()
        if not payload:
            return
        kind, object_id = payload
        if kind in ("project", "run"):
            self._remove(kind, object_id)
        elif kind in ("experiment", "scenario", "prepared_design") or payload == ("category", "experiments"):
            from .remove_dialog import confirm_design_delete
            item = self.tree.currentItem()
            selected = ([tuple(item.child(i).data(0, Qt.UserRole)) for i in range(item.childCount())]
                        if kind == "category" else [payload])
            confirm_design_delete(self, self.context, selected)
        elif kind == "revision":
            self._delete_revision(object_id)
        elif kind == "model":
            self.context.notify("模型对象本身不直接删除；请在版本节点上删除未引用草案")
        else:
            self.context.notify("当前对象类型不支持 Delete 删除；请使用右键菜单")

    def _delete_revision(self, revision_id: str) -> None:
        references = revision_references(self.context.catalog, revision_id)
        if references["runs"] or references["experiments"]:
            QMessageBox.warning(
                self, "无法删除",
                "该模型版本仍被引用，不能删除：\n"
                f"运行 {references['runs']} 个 · 实验计划 {references['experiments']} 个\n"
                "请先归档或解除登记。")
            return
        choice = QMessageBox.question(
            self, "删除未引用草案",
            "该草案没有被运行或实验引用。删除后不可恢复，确定？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if choice != QMessageBox.Yes:
            return
        result = delete_unreferenced_revision(self.context.catalog, revision_id)
        self.context.notify(result["reason"])
        if result["deleted"]:
            self.reload()

    def _delete_project_drafts(self) -> None:
        project_id = self.context.current_project_id or ""
        if not project_id:
            return
        revisions = self.context.project_service.list_revisions(project_id)
        deletable = [rev for rev in revisions
                     if not revision_references(self.context.catalog, rev["id"])["runs"]
                     and not revision_references(self.context.catalog, rev["id"])["experiments"]]
        if not deletable:
            QMessageBox.information(self, "删除草案", "该项目没有未被引用的模型草案。")
            return
        names = "、".join(rev["name"] for rev in deletable[:10])
        choice = QMessageBox.question(
            self, "删除未引用草案",
            f"将删除 {len(deletable)} 个未引用草案：{names}。不可恢复，确定？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if choice != QMessageBox.Yes:
            return
        removed = 0
        for revision in deletable:
            if delete_unreferenced_revision(self.context.catalog, revision["id"])["deleted"]:
                removed += 1
        self.context.notify(f"已删除 {removed} 个未引用草案")
        self.reload()

    def _compare_revision(self, revision_id: str) -> None:
        from .model_compare import ModelCompareDialog
        ModelCompareDialog(self.context, self, left_revision=revision_id).exec()

    def _duplicate_revision(self, revision_id: str) -> None:
        from PySide6.QtWidgets import QInputDialog
        name, ok = QInputDialog.getText(self, "复制模型", "新模型名称（留空自动命名）：")
        if not ok:
            return
        try:
            result = duplicate_revision_as_model(self.context.catalog, revision_id,
                                                 name.strip())
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "复制模型失败", str(exc))
            return
        self.context.notify(f"已生成模型副本：{result['revision'].name}")
        self.context.changed()

    def _save_revision_template(self, revision_id: str) -> None:
        import json
        from PySide6.QtWidgets import QInputDialog
        rows = self.context.catalog.query(
            "SELECT spec_json FROM model_revisions WHERE id=?", (revision_id,))
        if not rows:
            return
        spec = json.loads(rows[0]["spec_json"] or "{}")
        labels = [info["label"] for info in TEMPLATE_KINDS.values()]
        kinds = list(TEMPLATE_KINDS)
        label, ok = QInputDialog.getItem(self, "保存模型模板", "模板类型：", labels, 0, False)
        if not ok or not label:
            return
        kind = kinds[labels.index(label)]
        name, ok = QInputDialog.getText(self, "保存模型模板", "模板名称：")
        if not ok or not name.strip():
            return
        self.context.catalog.save_template(kind, name.strip(),
                                           template_payload(spec, kind), title=name.strip())
        self.context.notify(f"已保存{label}：{name}")

    def _show_revision_history(self, revision_id: str) -> None:
        rows = self.context.catalog.query(
            "SELECT rv.name, rv.title, rv.content_hash, m.title AS model_title,"
            " p.title AS project_title FROM model_revisions rv"
            " JOIN models m ON m.id=rv.model_id JOIN projects p ON p.id=m.project_id"
            " WHERE rv.model_id=(SELECT model_id FROM model_revisions WHERE id=?)"
            " ORDER BY rv.revision DESC", (revision_id,))
        if not rows:
            return
        lines = []
        for row in rows:
            marker = "  ← 当前" if row["name"] and row["content_hash"] else ""
            lines.append(f"{row['name']} · {row['title'][:70]} · {row['content_hash'][:12]}"
                         + marker)
        QMessageBox.information(
            self, "模型版本历史",
            f"项目：{rows[0]['project_title']}\n模型：{rows[0]['model_title']}\n\n"
            + "\n".join(lines))

    def _toggle_revision_archive(self, revision_id: str) -> None:
        import json
        rows = self.context.catalog.query(
            "SELECT meta_json, name FROM model_revisions WHERE id=?", (revision_id,))
        if not rows:
            return
        meta = {}
        try:
            meta = json.loads(rows[0]["meta_json"] or "{}")
        except (TypeError, ValueError):
            meta = {}
        meta["archived"] = not bool(meta.get("archived"))
        self.context.catalog.execute(
            "UPDATE model_revisions SET meta_json=? WHERE id=?",
            (json.dumps(meta, ensure_ascii=False), revision_id))
        self.context.notify(
            f"{rows[0]['name']} 已{'归档' if meta['archived'] else '取消归档'}")
        self.reload()

    def _paste_clipboard(self) -> None:
        text = QGuiApplication.clipboard().text().strip()
        revision_id = ""
        if text.startswith("frreact:revision:"):
            revision_id = text.split(":", 2)[2]
        elif text.startswith("frreact:model:"):
            model_id = text.split(":", 2)[2]
            rows = self.context.catalog.query(
                "SELECT id FROM model_revisions WHERE model_id=?"
                " ORDER BY revision DESC LIMIT 1", (model_id,))
            revision_id = str(rows[0]["id"]) if rows else ""
        if not revision_id:
            self.context.notify("剪贴板中没有可粘贴的模型/版本对象")
            return
        payload = self._current_payload()
        target_project = self.context.current_project_id or ""
        if payload:
            kind, object_id = payload
            if kind == "project":
                target_project = object_id
            elif kind == "model":
                target_project = self._project_of_model(object_id) or target_project
            elif kind == "revision":
                target_project = self._project_of_revision(object_id) or target_project
        if not target_project:
            self.context.notify("请先选择一个目标项目")
            return
        try:
            result = duplicate_revision_as_model(
                self.context.catalog, revision_id,
                target_project_id=target_project)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "粘贴失败", str(exc))
            return
        self.context.notify(f"已从剪贴板复制模型到 {target_project}：{result['revision'].name}")
        self.context.changed()

    def _copy_selected(self) -> None:
        payload = self._current_payload()
        if not payload:
            return
        kind, object_id = payload
        text = f"frreact:{kind}:{object_id}"
        QGuiApplication.clipboard().setText(text)
        self.context.notify(f"已复制对象标识：{kind} {object_id}")

    def _toggle_favorite(self, run_id: str) -> None:
        rows = self.context.catalog.query(
            "SELECT favorite FROM run_overlays WHERE run_id=?", (run_id,))
        current = bool(rows[0]["favorite"]) if rows else False
        self.context.catalog.set_overlay(run_id, favorite=not current)
        self.context.notify("已更新收藏状态")
        self.reload()

    def _export_project(self, project_id: str) -> None:
        try:
            path = self.context.project_service.export_project(project_id)
            self.context.notify(f"项目已导出：{path.name if hasattr(path, 'name') else path}")
        except Exception as exc:  # noqa: BLE001
            self.context.notify(f"导出失败：{exc}")

    # ------------------------------------------------------------ state helper
    def _expanded_paths(self) -> set[str]:
        paths: set[str] = set()

        def walk(item: QTreeWidgetItem, prefix: str) -> None:
            path = f"{prefix}/{item.text(0)}"
            if item.isExpanded():
                paths.add(path)
            for index in range(item.childCount()):
                walk(item.child(index), path)

        for index in range(self.tree.topLevelItemCount()):
            walk(self.tree.topLevelItem(index), "")
        return paths

    def _restore_expanded(self, paths: set[str]) -> None:
        def walk(item: QTreeWidgetItem, prefix: str) -> None:
            path = f"{prefix}/{item.text(0)}"
            if path in paths:
                item.setExpanded(True)
            for index in range(item.childCount()):
                walk(item.child(index), path)

        for index in range(self.tree.topLevelItemCount()):
            root = self.tree.topLevelItem(index)
            root.setExpanded(root.data(0, Qt.UserRole) != ("group", "archives")
                             or self._include_archived_projects)
            walk(self.tree.topLevelItem(index), "")

    def _selected_path(self) -> str:
        items = self.tree.selectedItems()
        if not items:
            return ""
        parts = []
        item = items[0]
        while item is not None:
            parts.append(item.text(0))
            item = item.parent()
        return "/".join(reversed(parts))

    def _select_path(self, path: str) -> None:
        def walk(item: QTreeWidgetItem, prefix: str) -> bool:
            current = f"{prefix}/{item.text(0)}"
            if current == path:
                self.tree.setCurrentItem(item)
                return True
            for index in range(item.childCount()):
                if walk(item.child(index), current):
                    return True
            return False

        for index in range(self.tree.topLevelItemCount()):
            if walk(self.tree.topLevelItem(index), ""):
                break
