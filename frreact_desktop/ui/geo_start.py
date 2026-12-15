"""Intake and explicit handoff to the completion-ordered production queue."""
from __future__ import annotations

import subprocess
import csv
import json
from pathlib import Path

from PySide6.QtCore import QProcess, QTimer, Qt
from PySide6.QtWidgets import (QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout,
    QLabel, QLineEdit, QMessageBox, QPushButton, QVBoxLayout, QWidget)

from ..core import geo_request as geo


def observations(path):
    if not path:
        return []
    p = Path(path)
    if p.suffix.lower()=='.csv':
        with p.open(encoding='utf-8-sig',newline='') as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            for k in ('limit','lower','upper'):
                if row.get(k):
                    row[k]=float(row[k])
            for k in ('csv_cell','xlsx_cell'):
                if row.get(k):
                    row[k]=json.loads(row[k])
                else:
                    row.pop(k,None)
    else:
        rows = json.loads(p.read_bytes())
    if not isinstance(rows,list) or not rows or any(not isinstance(r,dict) for r in rows):
        raise ValueError("观测明细需要非空的逐项记录")
    return rows


class StartHistory(QDialog):
    def __init__(self,spec,parent=None):
        super().__init__(parent)
        self.spec = spec
        self.sample = geo.preparation(spec)["sample"]
        self.draft = geo.draft_path(spec)
        self.latest = self.draft.with_suffix(".submitted")
        self.path = None
        self.process = None
        self.setWindowTitle("地史计算 · "+self.sample)
        self.resize(670,430)
        layout = QVBoxLayout(self)
        title = QLabel(f"{self.sample}    G → W → N    100 + 500 + 100 年")
        title.setStyleSheet("font-weight:600; padding:6px")
        layout.addWidget(title)
        self.fields = QWidget()
        form = QFormLayout(self.fields)
        form.setContentsMargins(0,6,0,6)
        self.editors = {}
        stored = json.loads(self.draft.read_bytes()) if self.draft.is_file() else {}
        for key,label in geo.FIELDS.items():
            if key=="observation_stage":
                editor = QComboBox()
                editor.addItem("请选择","")
                for item in "GWN":
                    editor.addItem(item,item)
                editor.setCurrentIndex(max(0,editor.findData(stored.get(key))))
                editor.currentIndexChanged.connect(self.invalidate)
            else:
                editor = QLineEdit(stored.get(key,""))
                editor.textChanged.connect(self.invalidate)
            self.editors[key]=editor
            form.addRow(label,editor)
        for key,label in [*geo.SOURCES.items(),("observations","逐项观测表（可选）")]:
            row=QHBoxLayout()
            self.editors[key]=editor=QLineEdit(stored.get(key,""))
            editor.textChanged.connect(self.invalidate)
            row.addWidget(editor,1)
            browse=QPushButton("选择…")
            browse.clicked.connect(lambda _=False,k=key:self.choose(k))
            row.addWidget(browse)
            form.addRow(label,row)
        layout.addWidget(self.fields)
        self.status=QLabel()
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.status,1)
        actions=QHBoxLayout()
        self.save=QPushButton("保存草稿")
        self.save.clicked.connect(self.save_draft)
        self.check=QPushButton("检查输入")
        self.check.clicked.connect(self.preflight)
        self.start=QPushButton("开始计算")
        self.start.setEnabled(False)
        self.start.clicked.connect(self.launch)
        close=QPushButton("关闭")
        close.clicked.connect(self.reject)
        for b in (self.save,self.check,self.start,close):
            b.setAutoDefault(False)
            actions.addWidget(b)
        layout.addLayout(actions)
        self.watch=QTimer(self)
        self.watch.setInterval(3000)
        self.watch.timeout.connect(self.refresh)
        if self.latest.is_file():
            self.watch.start()
            self.refresh()

    def refresh(self):
        try:
            state=geo.last_status(self.spec)
            self.status.setText(" · ".join(str(x) for x in (state.get('state'),state.get('error'),
                                state.get('task'),state.get('updated_at','')[:19].replace("T"," ")) if x))
            if state['state'] in ("已提交正式队列","提交失败"):
                self.watch.stop()
        except (OSError, ValueError, KeyError) as exc:
            self.status.setText(str(exc))

    def invalidate(self):
        self.path=None
        self.watch.stop()
        self.start.setEnabled(False)
        self.status.clear()

    def choose(self,key):
        chosen,_=QFileDialog.getOpenFileName(self,"选择文件","",
                         "逐项观测 (*.csv *.json)" if key=='observations' else "所有文件 (*)")
        if chosen:
            self.editors[key].setText(chosen)

    def values(self):
        return {k:e.currentData() if isinstance(e,QComboBox) else e.text().strip() for k,e in self.editors.items()}

    def save_draft(self):
        try:
            geo.store(self.draft,geo.encode(self.values()))
            self.status.setText("已保存草稿")
        except OSError as exc:
            self.status.setText(str(exc))

    def preflight(self):
        self.invalidate()
        try:
            values=self.values()
            values['rows']=observations(values['observations'])
            path=geo.request(self.spec,values)
            cmd=geo.command("check",path)
            geo.store(self.draft,geo.encode(self.values()))
        except (ValueError,KeyError,OSError,TypeError,csv.Error) as error:
            self.status.setText(str(error))
            return
        self.status.setText("正在检查样品、配方与观测记录…")
        self.fields.setEnabled(False)
        self.check.setEnabled(False)
        proc=self.process=QProcess(self)
        def done(code):
            if self.process is not proc:
                return
            self.process=None
            self.fields.setEnabled(True)
            self.check.setEnabled(True)
            out=bytes(proc.readAllStandardOutput()).decode(errors='replace')
            err=bytes(proc.readAllStandardError()).decode(errors='replace')
            proc.deleteLater()
            try:
                if code:
                    raise ValueError((err or out or proc.errorString())[-500:])
                data=json.loads(out.strip().splitlines()[-1])
                if data['sample']!=self.sample or data["stage"]!=values["observation_stage"]:
                    raise ValueError("样品或观测节点不匹配")
                self.status.setText(f"输入已核对 · {data['sample']} · 观测 {data['stage']} 末 · "
                                    f"{data['rows']} 项明细 · {data['flow']:.9g} m³/s")
                self.path=path
                self.start.setEnabled(True)
            except (ValueError,KeyError,IndexError,TypeError) as exc:
                self.status.setText("输入待核 · "+str(exc))
        proc.finished.connect(lambda code,_:done(code))
        proc.errorOccurred.connect(lambda e:done(1) if e==QProcess.FailedToStart else None)
        proc.start(cmd[0],cmd[1:])

    def launch(self):
        if not self.path:
            return
        question=(f"{self.sample} · {self.editors['observation_stage'].currentData()} 末观测\n"
                  "已有任务结束后接入已核对的材料读入版本，建立本样品 A0 并独立读回。"
                  "验收通过后登记 G → W → N 计算，目标 700 年，30 个 MPI 进程。确认提交？")
        if QMessageBox.question(self,"提交正式地史计算",question,QMessageBox.Yes|QMessageBox.No,
                                QMessageBox.No)!=QMessageBox.Yes:
            return
        try:
            geo.submit(self.spec,self.path)
            self.start.setEnabled(False)
            self.status.setText("已发送准备请求 · 等待正式队列")
            self.watch.start()
        except (ValueError,OSError,subprocess.SubprocessError) as exc:
            self.status.setText(str(exc))

    def reject(self):
        if self.process is not None:
            self.process.kill()
            self.process.waitForFinished(1000)
        super().reject()
