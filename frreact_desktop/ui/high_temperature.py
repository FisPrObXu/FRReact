"""Browse the installed single-state PhreeqcRM files without changing a model."""
from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel,
    QPlainTextEdit, QPushButton, QVBoxLayout,
)

from ..core.high_temperature import PointTables
from .language import current


SOURCES = {
    "frreact_ht": "FRReact HT · SUPCRTBL",
    "llnl": "LLNL · PyGCC",
    "thermoddem_v1_10": "Thermoddem V1.10 · PyGCC",
    "phreeqc_dat": "phreeqc.dat · PyGCC",
    "pitzer": "Pitzer · PyGCC",
}


class HighTemperatureDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("高温定点库")
        self.resize(675, 465)
        layout = QVBoxLayout(self)
        selectors = QHBoxLayout()
        self.source = QComboBox()
        self.temperature = QComboBox()
        self.pressure = QComboBox()
        for label, combo in [("数据库", self.source), ("T", self.temperature), ("P", self.pressure)]:
            selectors.addWidget(QLabel(label))
            selectors.addWidget(combo, 2 if combo is self.source else 1)
        layout.addLayout(selectors)
        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        layout.addWidget(self.detail, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        self.copy = QPushButton("复制文件路径")
        self.copy.setEnabled(False)
        self.copy.clicked.connect(lambda: QApplication.clipboard().setText(self.path))
        buttons.addButton(self.copy, QDialogButtonBox.ActionRole)
        layout.addWidget(buttons)
        try:
            self.tables = PointTables()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._error(exc)
            return
        for key, label in SOURCES.items():
            if any(src == key for src, _, _ in self.tables.rows):
                self.source.addItem(label, key)
        self.source.currentIndexChanged.connect(self._temperatures)
        self.temperature.currentIndexChanged.connect(self._pressures)
        self.pressure.currentIndexChanged.connect(self._show)
        if current():
            current().changed.connect(self._show)
        self._temperatures()

    @staticmethod
    def _fill(combo, values, fmt):
        previous = combo.currentData()
        with QSignalBlocker(combo):
            combo.clear()
            for value in sorted(values):
                combo.addItem(fmt.format(value), value)
            combo.setCurrentIndex(max(0, combo.findData(previous)))

    def _temperatures(self):
        src = self.source.currentData()
        values = {t for s, t, _ in self.tables.rows if s == src}
        self._fill(self.temperature, values, "{:g} °C")
        self._pressures()

    def _pressures(self):
        src, temp = self.source.currentData(), self.temperature.currentData()
        values = {p for s, t, p in self.tables.rows if (s, t) == (src, temp)}
        self._fill(self.pressure, values, "{:.2f} MPa")
        self._show()

    def _error(self, exc):
        self.copy.setEnabled(False)
        self.path = ""
        message = "无法核验定点库" if getattr(current(), "code", "en") == "zh_CN" else "Cannot verify table"
        self.detail.setPlainText(f"{message}\n{exc}")

    def _show(self):
        src = self.source.currentData()
        try:
            entry, db = self.tables.read(src, self.temperature.currentData(), self.pressure.currentData())
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._error(exc)
            return
        zh = getattr(current(), "code", "en") == "zh_CN"
        def tr(en, cn):
            return cn if zh else en
        lines = [tr("Read-only reference at this T and P. For new calculations use Continuous T/P databases…",
                    "只读验证基准，仅适用于标定温压。新计算请使用“连续温压库…”。")]
        if entry["role"] == "frozen_reference":
            lines += [tr("Frozen reference · 23 phases · Requires the FRReact HT adapter.",
                         "冻结参考表 · 23 相 · 需使用 FRReact HT 适配器。"),
                      " · ".join(f"{u['sample']} {u['stage']}" for u in entry["uses"])]
            if entry["ti_extrapolated"]:
                lines.append(tr("Ti(IV) above 300 °C uses a conditional extrapolation.",
                                "300 °C 以上的 Ti(IV) 使用条件性外推。"))
        else:
            missing = entry["unmatched"]
            count = len(self.tables.targets) - len(missing)
            lines += [tr("Research only · PyGCC 1.5.4 · SPEQ23 · JN91 · equilibrium subset",
                         "仅供研究 · PyGCC 1.5.4 · SPEQ23 · JN91 · 平衡反应子集"),
                      tr("Readback tests do not establish high-temperature accuracy.",
                         "读回检查不能证明高温预测精度。"),
                      tr("Exact name matches", "同名矿物") + f"  {count}/23",
                      tr("Unmatched", "未匹配") + "  " + ", ".join(missing),
                      tr("Checked reactions", "核验反应数") + f"  {entry['checked_logK']}   "
                      + tr("Max |Δlog K|", "最大 |Δlog K|") + f"  {entry['max_abs_logK']:.3g}"]
            if src == "pitzer":
                lines.append(tr("Pitzer interactions lack a new high-temperature brine fit.",
                                "Pitzer 相互作用参数未针对高温卤水重新拟合。"))
            lines.append("Awolayo & Tutolo (2022) · doi:10.1016/j.chemgeo.2022.120984")
        self.path = str(db.source_path)
        lines += ["", tr("Mineral phases", "矿物相") + f"  {len(db.minerals)}",
                  ", ".join(db.minerals), "", "SHA-256  " + db.sha256, self.path]
        self.detail.setPlainText("\n".join(lines))
        self.copy.setEnabled(True)
