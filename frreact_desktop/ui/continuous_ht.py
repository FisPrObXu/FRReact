"""Continuous HT calculations in the existing database manager."""
import json
from pathlib import Path

from PySide6.QtCore import QProcess
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFileDialog, QFormLayout, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget)

from frreact_core.geochemistry import continuous_ht as ht
from ..paths import FRREACT_HOME
from .language import current


def tr_text(en, zh):
    return zh if getattr(current(), "code", "en") == "zh_CN" else en


def description(source):
    if source == ht.PRIMARY:
        return tr_text(
            "New HT histories · 23 minerals · 225–340 °C · 17–20 MPa absolute\n"
            "Direct SUPCRTBL evaluation. Ti(IV) above 300 °C is extrapolated. "
            "The aqueous preview mixes fresh feeds at the specified temperature without mineral transfer.",
            "新高温地史默认库 · 23 种矿物 · 225–340 °C · 绝对压力 17–20 MPa\n"
            "直接求取 SUPCRTBL 参数。300 °C 以上 Ti(IV) 为条件外推。水相预览按指定温压混合新鲜进液，不进行矿物转移。")
    text = tr_text(
        "PyGCC equilibrium subset · 225–340 °C · 17.70–18.68 MPa absolute\n"
        "For aqueous and compatible batch calculations. The check uses 0.1 mol/L NaCl with Ca and C. "
        "Export covers one pressure and the indicated temperature band.",
        "PyGCC 平衡反应子集 · 225–340 °C · 绝对压力 17.70–18.68 MPa\n"
        "用于水相和相容的批量反应。测试水为含 Ca 和 C 的 0.1 mol/L NaCl。导出文件只覆盖选定压力和标示温度段。")
    if source == "pitzer_HT":
        text += tr_text("\nNo O(0) master or new brine fit.", "\n缺少 O(0) 主物种，未重新拟合高温卤水参数。")
    return text


def spin(value, low, high, decimals=4):
    field = QDoubleSpinBox()
    field.setDecimals(decimals)
    field.setRange(low, high)
    field.setValue(value)
    field.setSingleStep(.05 if high < 100 else 1)
    return field


class ContinuousDialog(QDialog):
    def __init__(self, selected=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("连续温压库")
        self.resize(710, 480)
        layout = QVBoxLayout(self)
        self.inputs = QWidget()
        form = QVBoxLayout(self.inputs)
        form.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.source = QComboBox()
        self.source.addItems([ht.PRIMARY, *ht.PARENTS])
        self.source.setCurrentText(selected or ht.PRIMARY)
        self.tc, self.mpa = spin(300, -273, 1000), spin(18.6, 0, 1000, 6)
        for text, field in [("数据库",self.source), ("T  °C",self.tc), ("P  MPa",self.mpa)]:
            row.addWidget(QLabel(text))
            row.addWidget(field, 1)
        form.addLayout(row)
        self.mixture = QWidget()
        mix = QHBoxLayout(self.mixture)
        mix.setContentsMargins(0, 0, 0, 0)
        mix.addWidget(QLabel("配方水质量分数"))
        self.fractions = [spin(x, 0, 1) for x in (0,1,0)]
        for name, field in zip("GWN", self.fractions):
            mix.addWidget(QLabel(name))
            mix.addWidget(field, 1)
        form.addWidget(self.mixture)
        self.note = QLabel()
        self.note.setWordWrap(True)
        form.addWidget(self.note)
        layout.addWidget(self.inputs)
        self.result = QPlainTextEdit()
        self.result.setReadOnly(True)
        layout.addWidget(self.result, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        self.run = QPushButton("计算水相")
        self.export = QPushButton("导出温度段…")
        self.prepare = QPushButton("生成地史输入…")
        for button in (self.run, self.export, self.prepare):
            buttons.addButton(button, QDialogButtonBox.ActionRole)
        layout.addWidget(buttons)
        self.run.clicked.connect(self._calculate)
        self.export.clicked.connect(self._export)
        self.prepare.clicked.connect(self._prepare)
        self.proc = QProcess(self)
        self.proc.setWorkingDirectory(str(FRREACT_HOME))
        self.proc.finished.connect(self._finish)
        self.proc.errorOccurred.connect(self._failure)
        self.source.currentTextChanged.connect(self._reset)
        for field in (self.tc, self.mpa, *self.fractions):
            field.valueChanged.connect(self._reset)
        if current():
            current().changed.connect(self._reset)
        self._reset()

    def _reset(self):
        db = self.source.currentText()
        primary = db == ht.PRIMARY
        self.mixture.setVisible(primary)
        self.prepare.setVisible(primary)
        self.export.setVisible(not primary)
        self.note.setText(description(db))
        if self.proc.state() != QProcess.NotRunning:
            return
        try:
            ht.check_tp(db, self.tc.value(), self.mpa.value())
            if primary:
                text = tr_text("Calculate an isothermal mixture, or prepare a new history from a frozen "
                               "CT input. History conditions are set separately. Neither action submits a job.",
                               "计算等温混合水，或从冻结 CT 输入生成新地史。地史温压另行设置。两种操作均不提交工单。")
            else:
                lo, hi = ht.interval(self.tc.value())
                text = f"{db}.dat   ·   {lo}–{hi} °C   ·   {self.mpa.value()} MPa"
            self.result.setPlainText(text)
            self.run.setEnabled(True)
            self.export.setEnabled(True)
        except ValueError as exc:
            self.result.setPlainText(str(exc))
            self.run.setEnabled(False)
            self.export.setEnabled(False)

    def _busy(self, state):
        for w in (self.inputs, self.run, self.export, self.prepare):
            w.setEnabled(not state)

    def _start(self, args):
        self._busy(True)
        self.history = args[0] == "native"
        self.result.setPlainText(tr_text("Calculating…", "计算中…"))
        self.proc.start(str(FRREACT_HOME/"bin/frreact"), args)

    def _calculate(self, checked=False, *, export=None):
        source = self.source.currentText()
        args = ["chemistry", "ht", "--source", source,
                "--temperature", str(self.tc.value()), "--pressure-mpa", str(self.mpa.value())]
        if source == ht.PRIMARY:
            args.extend(["--mix", *(str(f.value()) for f in self.fractions)])
        elif export:
            args.extend(["--export", export])
        self._start(args)

    def _export(self):
        name, _ = QFileDialog.getSaveFileName(self, tr_text("New PHREEQC file", "新建 PHREEQC 文件"),
                                              self.source.currentText()+".dat", "PHREEQC (*.dat)")
        if name:
            self._calculate(export=name)

    def _prepare(self):
        source, _ = QFileDialog.getOpenFileName(self, tr_text("Frozen 23-phase CT input", "冻结的 23 相 CT 输入"),
                                                "", "JSON (*.json)")
        if not source:
            return
        try:
            parent = json.loads(Path(source).read_bytes())
            plan = parent["plan"]
            if (plan["model"]["chemistry_engine"] != "GEMS3K" or
                    plan["inputs"]["source"]["sha256"] != ht.catalogue()[ht.PRIMARY]["sha256"]):
                raise ValueError(tr_text("Select the frozen finite-redox GEMS3K input.",
                                         "请选择原始有限氧化还原 GEMS3K 冻结输入。"))
            dialog = QDialog(self)
            dialog.setWindowTitle("生成地史输入…")
            form = QFormLayout(dialog)
            form.addRow(QLabel(f'{plan["model"]["specimen"]}    ·    SUPCRTBL_HT'))
            rows = []
            for stage in parent["schedule"]:
                table = plan["points"][stage["point"]]["table"] if stage.get("point") else plan["table"]
                row = QHBoxLayout()
                tc = spin(table["T_K"]-273.15, -273, 1000, 6)
                p = spin(table["P_Pa"]/1e6, 0, 1000, 6)
                tc.setSuffix(" °C")
                p.setSuffix(" MPa")
                row.addWidget(tc)
                row.addWidget(p)
                form.addRow(stage["bath"], row)
                rows.append((stage["bath"], tc, p))
            buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
            buttons.accepted.connect(dialog.accept)
            buttons.rejected.connect(dialog.reject)
            form.addRow(buttons)
            if not dialog.exec():
                return
            target = QFileDialog.getExistingDirectory(self, tr_text("New input directory", "新输入保存目录"))
            if target:
                args = ["native", "rm-ht", "prepare", source, target]
                for name, tc, p in rows:
                    ht.check_tp(ht.PRIMARY, tc.value(), p.value())
                    args.extend(["--stage-tp", name, str(tc.value()), str(p.value())])
                self._start(args)
        except (KeyError, ValueError, TypeError, OSError) as exc:
            self.result.setPlainText(str(exc))

    def _failure(self, error):
        if error == QProcess.FailedToStart:
            self._busy(False)
            self.result.setPlainText(self.proc.errorString())

    def _finish(self, code, status):
        self._busy(False)
        self._reset()
        result = bytes(self.proc.readAllStandardOutput()).decode(errors="replace").strip()
        err = bytes(self.proc.readAllStandardError()).decode(errors="replace")
        if code or status != QProcess.NormalExit:
            self.result.setPlainText(err[-1200:] or self.proc.errorString())
            return
        if self.history:
            self.result.setPlainText(tr_text("Input saved. No job submitted.\n", "已保存输入，未提交工单。\n")+result)
            return
        try:
            data = json.loads(result)
            if "saturation" in data:
                lines = [f'pH   {data["pH"]:.5f}      Δq   {data["charge_eq"]:.3g} eq',
                         tr_text("Saturation index", "饱和指数")]
                lines += [f"{k}    {v:+.5f}" if v is not None else f"{k}    —"
                          for k, v in data["saturation"].items()]
            else:
                values = data["recipes"]["NaCl"]["selected"]
                lines = [self.result.toPlainText(), f'pH   {values["pH"]:.5f}',
                         "SHA-256   "+data["database_sha256"]]
                if "export" in data:
                    lines.append(data["export"])
            self.result.setPlainText("\n".join(lines))
        except (ValueError, KeyError, TypeError):
            self.result.setPlainText(result or err[-1200:])

    def reject(self):
        if self.proc.state() == QProcess.NotRunning:
            super().reject()
