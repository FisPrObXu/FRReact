"""Creation timestamps shared by Results and both Compute tables."""
from datetime import datetime

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHeaderView, QTableWidgetItem


def add_created_column(table, position):
    """Keep existing logical column IDs stable for selection and live updates."""
    column = table.columnCount()
    table.insertColumn(column)
    table.setHorizontalHeaderItem(column, QTableWidgetItem("创建时间"))
    table.setProperty("dataColumns", [*table.property("dataColumns"), column])
    header = table.horizontalHeader()
    header.setSectionResizeMode(column, QHeaderView.ResizeToContents)
    header.moveSection(header.visualIndex(column), position)
    return column


class CreatedItem(QTableWidgetItem):
    def __init__(self, created):
        super().__init__()
        self.set_created(created)

    def set_created(self, created):
        raw = str(created or "").strip()
        try:
            local = datetime.fromisoformat(raw).astimezone()
            stamp = local.timestamp()
        except (ValueError, OverflowError, OSError):
            self.setText("—")
            self.setData(Qt.UserRole, None)
            self.setToolTip(raw)
            return
        self.setText(local.strftime("%Y-%m-%d %H:%M:%S"))
        self.setData(Qt.UserRole, stamp)
        self.setToolTip(local.isoformat(sep=" ", timespec="seconds"))

    def __lt__(self, other):
        if not isinstance(other, CreatedItem):
            return super().__lt__(other)
        left, right = self.data(Qt.UserRole), other.data(Qt.UserRole)
        return left is not None and (right is None or left < right)
