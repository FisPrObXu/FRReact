"""Task metadata shared by the experiment designer and the compute manager."""
from math import isqrt

from PySide6.QtCore import Signal, QSignalBlocker
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QLineEdit, QSpinBox, QWidget


class JobSettings(QWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.title = QLineEdit()
        self.ranks = QSpinBox()
        self.ranks.setRange(1, 999999)
        self.ranks.setKeyboardTracking(False)
        self.groups = QComboBox()
        self.groups.setMinimumWidth(72)
        layout.addWidget(QLabel("任务名称"))
        layout.addWidget(self.title, 1)
        for label, box in (("申请 MPI 进程数", self.ranks), ("组分分组数", self.groups)):
            layout.addWidget(QLabel(label))
            layout.addWidget(box)
        self.ranks.valueChanged.connect(self._update_groups)
        self.groups.currentIndexChanged.connect(lambda *_: self.changed.emit())
        self.title.textChanged.connect(lambda *_: self.changed.emit())
        self._update_groups()

    def _update_groups(self, *_):
        ranks = self.ranks.value()
        previous = self.groups.currentData()
        divisors = {size for i in range(1, isqrt(ranks) + 1) if ranks % i == 0
                    for size in (i, ranks // i)}
        with QSignalBlocker(self.groups):
            self.groups.clear()
            for size in sorted(divisors):
                self.groups.addItem(str(size), size)
            self.groups.setCurrentIndex(max(0, self.groups.findData(previous)))
        self.changed.emit()

    def load_mpi(self, settings):
        self.ranks.setValue(settings.get("mpi_ranks") or 1)
        self.groups.setCurrentIndex(max(0, self.groups.findData(settings.get("component_groups") or 1)))

    def load(self, default_title, settings=None, *, research=True):
        settings = settings or {}
        self.title.setText(settings.get("title") or default_title)
        self.title.setPlaceholderText(default_title)
        self.ranks.setEnabled(research)
        self.groups.setEnabled(research)
        self.load_mpi(settings if research else {})

    def values(self):
        return dict(title=self.title.text().strip() or self.title.placeholderText(),
                    mpi_ranks=self.ranks.value() if self.ranks.isEnabled() else None,
                    requested_cores=self.ranks.value() if self.ranks.isEnabled() else 1,
                    component_groups=self.groups.currentData() if self.groups.isEnabled() else 1)
