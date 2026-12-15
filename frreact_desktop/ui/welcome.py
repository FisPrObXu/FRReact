"""Welcome / dashboard page with safety status and quick entry points."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget,
)


class StatCard(QFrame):
    def __init__(self, title: str, value: str = "—"):
        super().__init__()
        self.setObjectName("statCard")
        self.setFrameShape(QFrame.StyledPanel)
        self.setStyleSheet(
            "QFrame#statCard{background:#ffffff; border:1px solid #e2e8f0; border-radius:8px;}"
            "QFrame#statCard QLabel{background:transparent; border:none;}")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 10)
        label = QLabel(title)
        label.setStyleSheet("color:#718096; font-size:12px;")
        self.value = QLabel(value)
        self.value.setStyleSheet("font-size:24px; font-weight:600; color:#1a202c;")
        layout.addWidget(label)
        layout.addWidget(self.value)


class WelcomePage(QWidget):
    def __init__(self, context, parent: QWidget | None = None):
        super().__init__(parent)
        self.context = context
        self._build()
        context.catalogChanged.connect(self.refresh)
        self.refresh()

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        title = QLabel("FRReact Desktop · 科研工作台")
        title.setStyleSheet("font-size:24px; font-weight:600; color:#1a202c;")
        layout.addWidget(title)
        grid = QGridLayout()
        grid.setSpacing(10)
        self.cards = {
            "projects": StatCard("当前项目"),
            "runs": StatCard("总运行记录"),
            "completed": StatCard("已完成结果"),
            "variables": StatCard("动态变量"),
            "databases": StatCard("数据库"),
            "field_sets": StatCard("场数据集"),
        }
        order = ["projects", "runs", "completed", "variables", "databases", "field_sets"]
        for index, key in enumerate(order):
            grid.addWidget(self.cards[key], index // 3, index % 3)
        layout.addLayout(grid)

        actions = QHBoxLayout()
        for label, key in (("打开结果浏览器", "results"),
                           ("实验设计器", "experiments"),
                           ("Analysis Studio", "analysis"),
                           ("模型编辑器", "model"),
                           ("数据库管理器", "databases"),
                           ("计算管理器", "compute")):
            button = QPushButton(label)
            button.setMinimumHeight(34)
            button.clicked.connect(lambda _=False, target=key: self.context.open_tab(target, {}))
            actions.addWidget(button)
        self.archives = QPushButton()
        self.archives.setMinimumHeight(34)
        self.archives.clicked.connect(lambda: self.context.open_tab("results", {"archive_id":"*"}))
        actions.addWidget(self.archives)
        actions.addStretch(1)
        layout.addLayout(actions)

        layout.addStretch(1)

    def refresh(self) -> None:
        summary = self.context.catalog.summaries()
        active = len(self.context.catalog.list_projects())
        self.cards["projects"].value.setText(str(active))
        self.archives.setText(f"归档项目  {summary['projects']-active}")
        self.cards["runs"].value.setText(str(summary["runs"]))
        self.cards["completed"].value.setText(str(summary["completed"]))
        self.cards["variables"].value.setText(str(summary["variables"]))
        self.cards["databases"].value.setText(str(summary["databases"]))
        self.cards["field_sets"].value.setText(str(summary["field_sets"]))
