"""Menu-driven electronic manual rendered inside the Qt desktop application.

The manual is a single content system (``docs/manual_manifest.json`` + Markdown
topics).  Qt renders the Markdown natively, supports full-text search, previous /
next navigation, F1 contextual help through stable topic ids and PDF export.
"""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QKeySequence, QShortcut, QTextDocument
from PySide6.QtWidgets import (QDialog, QFileDialog, QHBoxLayout, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem,
                               QMessageBox, QPushButton, QSplitter, QTextBrowser,
                               QVBoxLayout, QWidget)

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "docs" / "manual_manifest.json"

#: page-key -> manual topic id (stable ids shared with preflight messages)
PAGE_TOPICS = {
    "project": "start", "model": "minerals", "experiment": "experiment",
    "compute": "compute", "results": "results", "view3d": "results",
    "analysis": "analysis", "compare": "compare", "dispatch": "compute",
}


class ManualDialog(QDialog):
    def __init__(self, parent=None, topic_id: str = ""):
        super().__init__(parent)
        self.setWindowTitle("FRReact 科研操作手册")
        self.resize(1180, 760)
        self.manifest = self._load_manifest()
        self.topics = self.manifest.get("topics") or []
        self.index = 0

        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        title = QLabel(self.manifest.get("title") or "FRReact 科研操作手册")
        title.setStyleSheet("font-size: 16px; font-weight: 600;")
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索手册（中文/英文术语）…")
        self.search.returnPressed.connect(self._search)
        find = QPushButton("查找")
        find.clicked.connect(self._search)
        header.addWidget(title)
        header.addWidget(self.search, 1)
        header.addWidget(find)
        layout.addLayout(header)

        splitter = QSplitter(Qt.Horizontal)
        self.list = QListWidget()
        self.list.setMinimumWidth(260)
        current_group = None
        for topic in self.topics:
            group = topic.get("group") or ""
            if group and group != current_group:
                current_group = group
                head = QListWidgetItem(group)
                head.setFlags(Qt.NoItemFlags)
                head.setForeground(Qt.gray)
                self.list.addItem(head)
            item = QListWidgetItem("    " + (topic.get("title") or topic.get("id", "")))
            item.setData(Qt.UserRole, topic.get("id", ""))
            self.list.addItem(item)
        self.list.currentItemChanged.connect(self._topic_selected)
        splitter.addWidget(self.list)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        self.browser = QTextBrowser()
        self.browser.setOpenExternalLinks(True)
        self.browser.setSearchPaths([str(ROOT / "docs")])
        right_layout.addWidget(self.browser, 1)
        nav = QHBoxLayout()
        self.prev_button = QPushButton("上一页")
        self.next_button = QPushButton("下一页")
        self.pdf_button = QPushButton("导出 PDF…")
        self.topic_label = QLabel("")
        self.prev_button.clicked.connect(lambda: self._step(-1))
        self.next_button.clicked.connect(lambda: self._step(+1))
        self.pdf_button.clicked.connect(self._export_pdf)
        nav.addWidget(self.prev_button)
        nav.addWidget(self.next_button)
        nav.addWidget(self.topic_label, 1)
        nav.addWidget(self.pdf_button)
        right_layout.addLayout(nav)
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, 1)

        close = QPushButton("关闭")
        close.clicked.connect(self.accept)
        bottom = QHBoxLayout()
        bottom.addStretch(1)
        bottom.addWidget(close)
        layout.addLayout(bottom)

        self.shortcut_find = QShortcut(QKeySequence.Find, self)
        self.shortcut_find.activated.connect(self.search.setFocus)
        self.initial_topic = topic_id
        self._show_index(0, topic_id=topic_id)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _load_manifest() -> dict:
        from .language import current
        lang = current()
        manifest = MANIFEST.with_name("manual_manifest_en.json") if lang and lang.code == "en" else MANIFEST
        try:
            return json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"title": "FRReact 科研操作手册", "topics": []}

    def _topic_by_id(self, topic_id: str):
        for index, topic in enumerate(self.topics):
            if topic.get("id") == topic_id:
                return index
        return None

    def _select_row(self, index: int) -> None:
        row = 0
        for position in range(self.list.count()):
            item = self.list.item(position)
            if item.data(Qt.UserRole) is not None:
                if row == index:
                    self.list.setCurrentItem(item)
                    return
                row += 1

    def _step(self, delta: int) -> None:
        self._show_index(max(0, min(len(self.topics) - 1, self.index + delta)))

    def _show_index(self, index: int, topic_id: str = "") -> None:
        if not self.topics:
            self.browser.setPlainText("手册内容尚未安装：docs/manual_manifest.json 缺失。")
            return
        if topic_id:
            found = self._topic_by_id(topic_id)
            if found is not None:
                index = found
        self.index = max(0, min(index, len(self.topics) - 1))
        topic = self.topics[self.index]
        path = ROOT / "docs" / str(topic.get("file") or "")
        self.topic_label.setText(f"{self.index + 1} / {len(self.topics)} · {path.name}")
        if not path.is_file():
            self.browser.setPlainText(f"缺少手册文件：{path}")
            return
        markdown = path.read_text(encoding="utf-8")
        self.browser.document().setMarkdown(markdown)
        section = str(topic.get("section") or "")
        if section:
            cursor = self.browser.textCursor()
            cursor.movePosition(cursor.MoveOperation.Start)
            self.browser.setTextCursor(cursor)
            if self.browser.find(section):
                self.browser.ensureCursorVisible()
        self._select_row(self.index)

    def _topic_selected(self, current, _previous) -> None:
        if current is None:
            return
        topic_id = current.data(Qt.UserRole)
        if topic_id is None:
            return
        found = self._topic_by_id(topic_id)
        if found is not None and found != self.index:
            self._show_index(found)

    # ------------------------------------------------------------------ actions
    def _search(self) -> None:
        text = self.search.text().strip()
        if not text:
            return
        if self.browser.find(text):
            return
        for index, topic in enumerate(self.topics):
            path = ROOT / "docs" / str(topic.get("file") or "")
            try:
                content = path.read_text(encoding="utf-8")
            except OSError:
                continue
            if text.lower() in content.lower() or text in content:
                self._show_index(index)
                if not self.browser.find(text):
                    self.browser.moveCursor(self.browser.textCursor().MoveOperation.Start)
                    self.browser.find(text)
                return
        QMessageBox.information(self, "未找到", f"手册中没有找到“{text}”。")

    def _export_pdf(self) -> None:
        target, _ = QFileDialog.getSaveFileName(self, "导出手册 PDF",
                                                str(Path.home() / "frreact-manual.pdf"),
                                                "PDF (*.pdf)")
        if not target:
            return
        try:
            from PySide6.QtGui import QPdfWriter
            writer = QPdfWriter(target)
            document = QTextDocument()
            markdown = self.browser.toMarkdown() if hasattr(self.browser, "toMarkdown") else ""
            document.setMarkdown(markdown or self.browser.toPlainText())
            document.print_(writer)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "导出失败", str(exc))
            return
        QMessageBox.information(self, "导出完成", target)


def open_manual(parent=None, topic_id: str = "") -> ManualDialog:
    dialog = ManualDialog(parent, topic_id=topic_id)
    dialog.show()
    return dialog
