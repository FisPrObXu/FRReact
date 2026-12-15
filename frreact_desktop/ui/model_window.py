"""Independent model-editor windows bound to a specific project/revision."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QGuiApplication
from PySide6.QtWidgets import QMainWindow, QWidget, QVBoxLayout

from .model_builder import ModelBuilderPage


class ModelEditorWindow(QMainWindow):
    """One model editor window = one project/model/revision identity."""

    def __init__(self, context, *, project_id: str, revision_id: str = "",
                 read_only: bool = False, blank_draft: bool = False, parent=None):
        super().__init__(parent)
        self.context = context
        self.project_id = str(project_id)
        self.revision_id = str(revision_id)
        self.read_only = bool(read_only)
        self.page = ModelBuilderPage(context, self, project_id=project_id,
                                     revision_id=revision_id, read_only=read_only,
                                     blank_draft=blank_draft)
        container = QWidget(self)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.page)
        self.setCentralWidget(container)
        self._update_title()
        self.page.revision_combo.currentIndexChanged.connect(self._update_title)
        self.resize(1180, 780)
        self._build_menu()

    def _build_menu(self) -> None:
        menubar = self.menuBar()
        file_menu = menubar.addMenu("文件(&F)")
        close_action = QAction("关闭窗口", self)
        close_action.setShortcut("Ctrl+W")
        close_action.triggered.connect(self.close)
        file_menu.addAction(close_action)
        model_menu = menubar.addMenu("模型(&M)")
        save_action = QAction("保存为新版本…", self)
        save_action.triggered.connect(self.page.save_revision)
        save_action.setEnabled(not self.read_only)
        model_menu.addAction(save_action)
        compare_action = QAction("与上一版本比较", self)
        compare_action.triggered.connect(self.page.compare_with_previous)
        model_menu.addAction(compare_action)
        validate_action = QAction("校验模型", self)
        validate_action.triggered.connect(self.page.validate)
        model_menu.addAction(validate_action)
        help_menu = menubar.addMenu("帮助(&H)")
        help_action = QAction("F1 科研操作手册", self)
        help_action.setShortcut("F1")
        def _help() -> None:
            from .manual import ManualDialog
            ManualDialog(self).exec()
        help_action.triggered.connect(_help)
        help_menu.addAction(help_action)

    def _update_title(self) -> None:
        catalog = self.context.catalog
        project = catalog.get_project(self.project_id)
        project = dict(project) if project else {}
        revision_id = self.page.revision_combo.currentData() or ""
        model_name = sample_name = ""
        if revision_id:
            rows = catalog.query(
                "SELECT m.name AS model_name, m.title AS model_title, m.sample_id,"
                " s.name AS sample_name, s.title AS sample_title"
                " FROM model_revisions rv JOIN models m ON m.id=rv.model_id"
                " LEFT JOIN samples s ON s.id=m.sample_id WHERE rv.id=?", (revision_id,))
            if rows:
                row = dict(rows[0])
                model_name = row.get("model_title") or row.get("model_name") or ""
                sample_name = row.get("sample_title") or row.get("sample_name") or ""
        revision_name = self.page.revision_combo.currentText() or "新建模型草案"
        readonly = "（只读对照）" if self.read_only else ""
        parts = [project.get("title") or project.get("name") or self.project_id]
        if sample_name:
            parts.append(sample_name)
        if model_name:
            parts.append(model_name)
        parts.append(revision_name)
        self.setWindowTitle(" | ".join(parts) + f"{readonly} — FRReact 模型编辑器")
        self.window_identity = f"{self.project_id} · {revision_id or 'new'}"

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.read_only or not self.page.is_dirty():
            self.context.model_windows._forget(self)
            event.accept()
            return
        from PySide6.QtWidgets import QMessageBox

        choice = QMessageBox.question(
            self, "未保存的模型修改",
            "该窗口有未保存的修改。关闭将丢弃这些修改；"
            "如需保留，请先“保存为新版本”。\n\n确定关闭？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if choice != QMessageBox.Yes:
            event.ignore()
            return
        self.context.model_windows._forget(self)
        event.accept()
