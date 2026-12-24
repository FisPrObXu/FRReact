"""Manager for independent model-editor windows (open/tile/restore)."""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import QObject
from PySide6.QtWidgets import QApplication, QDialog

from .. import paths
from .model_window import ModelEditorWindow


class ModelWindowManager(QObject):
    def __init__(self, context, parent=None):
        super().__init__(parent)
        self.context = context
        self.windows: list[ModelEditorWindow] = []
        self.state_path = paths.VAR_DIR / "state" / "model_windows.json"
        self.state_path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ open
    def open(self, project_id: str, revision_id: str = "", *, read_only: bool = False,
             blank_draft: bool = False, notify: bool = True) -> ModelEditorWindow:
        if not project_id:
            raise ValueError("缺少项目 ID")
        for window in self.windows:
            if (window.project_id == project_id
                    and window.page.revision_combo.currentData() == (revision_id or None)):
                window.raise_(); window.activateWindow()
                return window
        window = ModelEditorWindow(self.context, project_id=project_id,
                                   revision_id=revision_id, read_only=read_only,
                                   blank_draft=blank_draft)
        self.windows.append(window)
        window.destroyed.connect(lambda *_: self._drop_reference(window))
        self._place(window)
        window.show()
        self._save_state()
        if notify:
            self.context.notify(f"已打开模型窗口：{window.windowTitle()}")
        return window

    def open_current(self, *, new_window: bool = True) -> ModelEditorWindow | None:
        project_id = self.context.current_project_id or ""
        if not project_id:
            self.context.notify("请先选择一个项目")
            return None
        return self.open(project_id)

    # -------------------------------------------------------------- layout
    def _place(self, window: ModelEditorWindow) -> None:
        count = len(self.windows)
        screen = QApplication.primaryScreen().availableGeometry()
        width = max(620, int(screen.width() * 0.46))
        height = max(480, int(screen.height() * 0.7))
        offset = (count - 1) % 6
        window.resize(width, height)
        window.move(screen.x() + 30 + offset * 40, screen.y() + 40 + offset * 30)

    def tile(self) -> None:
        if not self.windows:
            return
        screen = QApplication.primaryScreen().availableGeometry()
        count = len(self.windows)
        columns = 2 if count > 1 else 1
        rows = (count + columns - 1) // columns
        width = max(520, screen.width() // columns)
        height = max(360, screen.height() // rows)
        for index, window in enumerate(self.windows):
            row, column = divmod(index, columns)
            window.resize(width, height)
            window.move(screen.x() + column * width, screen.y() + row * height)
            window.showNormal()

    def tile_horizontal(self) -> None:
        self._tile_axis(vertical=True)

    def tile_vertical(self) -> None:
        self._tile_axis(vertical=False)

    def _tile_axis(self, *, vertical: bool) -> None:
        if not self.windows:
            return
        screen = QApplication.primaryScreen().availableGeometry()
        count = len(self.windows)
        if vertical:
            width = max(520, screen.width() // count)
            height = screen.height()
        else:
            width = screen.width()
            height = max(360, screen.height() // count)
        for index, window in enumerate(self.windows):
            window.resize(width, height)
            if vertical:
                window.move(screen.x() + index * width, screen.y())
            else:
                window.move(screen.x(), screen.y() + index * height)
            window.showNormal()

    def maximize_current(self) -> None:
        window = QApplication.activeWindow()
        if isinstance(window, ModelEditorWindow):
            window.showMaximized()

    def switch_dialog(self) -> None:
        from PySide6.QtWidgets import QInputDialog
        titles = [window.windowTitle() for window in self.windows]
        if not titles:
            self.context.notify("当前没有打开的模型窗口")
            return
        title, ok = QInputDialog.getItem(self.windows[0], "切换模型窗口",
                                         "窗口：", titles, 0, False)
        if ok and title:
            index = titles.index(title)
            window = self.windows[index]
            window.showNormal()
            window.raise_()
            window.activateWindow()

    def close_session(self) -> bool:
        """Remember the open revisions and honour a cancelled editor close."""
        if not self.windows:
            return True
        self._save_state()
        self._ending_session = True
        try:
            for window in list(self.windows):
                if not window.close():
                    return False
            return True
        finally:
            self._ending_session = False
            if self.windows:
                self._save_state()

    def close_all(self) -> None:
        for window in list(self.windows):
            window.close()
        self._save_state()

    # --------------------------------------------------------------- state
    def _forget(self, window: ModelEditorWindow) -> None:
        if window in self.windows:
            self.windows.remove(window)
        self._save_state()

    def _drop_reference(self, window: ModelEditorWindow) -> None:
        if window in self.windows:
            self.windows.remove(window)

    def _save_state(self) -> None:
        if getattr(self, "_ending_session", False):
            return
        payload = {"schema": "frreact.model-windows/1", "windows": []}
        for window in self.windows:
            update = window.page.undo_stack.isClean() and not window.page.is_dirty()
            payload["windows"].append({
                "project_id": window.project_id,
                "revision_id": window.page.revision_combo.currentData() or "",
                "read_only": window.read_only,
                "unsaved": not update,
                "geometry": [window.x(), window.y(), window.width(), window.height()],
            })
        try:
            self.state_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
        except OSError:
            pass

    def restore(self) -> int:
        """Reopen windows from the last session; skip unavailable models safely."""
        if not self.state_path.is_file():
            self.context.notify("没有可恢复的模型窗口记录")
            return 0
        try:
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.context.notify("模型窗口记录损坏，已跳过恢复")
            return 0
        opened = 0
        skipped = []
        for entry in payload.get("windows") or []:
            project_id = str(entry.get("project_id") or "")
            revision_id = str(entry.get("revision_id") or "")
            project = self.context.catalog.get_project(project_id)
            if not project:
                skipped.append(project_id)
                continue
            if revision_id:
                rows = self.context.catalog.query(
                    "SELECT id FROM model_revisions WHERE id=?", (revision_id,))
                if not rows:
                    skipped.append(f"{project_id}/{revision_id}")
                    continue
            try:
                self.open(project_id, revision_id, read_only=bool(entry.get("read_only")),
                          notify=False)
                opened += 1
            except Exception:  # noqa: BLE001
                skipped.append(project_id)
        if opened:
            self.context.notify(f"已恢复 {opened} 个模型窗口"
                                + (f"；跳过 {len(skipped)} 个不可访问条目" if skipped else ""))
        elif skipped:
            self.context.notify(f"上次的模型窗口均不可访问（{len(skipped)} 项），未恢复")
        return opened


class OpenModelDialog(QDialog):
    """Pick project + revision to open in an independent editor window."""

    def __init__(self, context, parent=None):
        super().__init__(parent)
        from PySide6.QtWidgets import (QComboBox, QDialogButtonBox, QFormLayout,
                                       QVBoxLayout)
        self.context = context
        self.setWindowTitle("打开模型窗口")
        self.resize(560, 220)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.project = QComboBox()
        for row in context.catalog.list_projects():
            self.project.addItem(row["title"] or row["name"], row["id"])
        self.revision = QComboBox()
        form.addRow("项目", self.project)
        form.addRow("模型版本", self.revision)
        layout.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.Open | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.project.currentIndexChanged.connect(self._refresh)
        self._refresh()

    def _refresh(self) -> None:
        self.revision.clear()
        self.revision.addItem("（新建模型草案）", "")
        project_id = str(self.project.currentData() or "")
        for revision in self.context.project_service.list_revisions(project_id):
            self.revision.addItem(f"{revision['name']} · {revision['title']}",
                                  revision["id"])

    def selection(self) -> tuple[str, str]:
        return str(self.project.currentData() or ""), str(self.revision.currentData() or "")
