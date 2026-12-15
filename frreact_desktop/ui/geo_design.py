"""Create a four-domain geological design. Submission stays in StartHistory."""
import json
from sqlite3 import Error as DatabaseError

from PySide6.QtCore import QProcess, Qt
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QHBoxLayout, QHeaderView,
                               QLabel, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)
from ..core import geo_design as design


class CreateHistory(QDialog):
    def __init__(self, service, source, parent=None):
        super().__init__(parent)
        self.service = service
        self.source = source
        self.revision_id = None
        self.process = None
        self.setWindowTitle("新建地史方案")
        self.resize(712, 525)
        layout = QVBoxLayout(self)
        ct = service.model_spec(source["revision_id"])["ct_source"]
        title = QLabel(f"{source['sample']}     /     r0001     /     {ct['roi_id']}")
        title.setTextFormat(Qt.PlainText)
        title.setStyleSheet("font-weight:600; font-size:16px; padding:6px 0")
        layout.addWidget(title)
        layout.addWidget(QLabel("四区材料   ·   55R 条件物性   ·   统一原岩"))
        self.regions = table = self._table(["CT 区", "体素数", "材料与初态"],4)
        self.boxes = {}
        for i,(key,n) in enumerate(sorted(ct["class_voxel_counts"].items(),key=lambda x:int(x[0]))):
            table.setItem(i,0,QTableWidgetItem(key))
            table.setItem(i,1,QTableWidgetItem(f"{n:,}"))
            box = self.boxes[key] = QComboBox()
            box.addItem("请选择","")
            for slot,label in design.ROLES.items():
                box.addItem(label+{"4":" · 完全去充填","5":" · 化学隔离"}.get(slot,""),slot)
            table.setCellWidget(i,2,box)
            box.currentIndexChanged.connect(self.validate)
        layout.addWidget(table)
        layout.addWidget(QLabel("G → W → N     ·     Thermoddem V1.10     ·     22 相     ·     25³     ·     初始平衡水 W"))
        plan = self._table(["边界配方", "历时（年）", "累计（年）", "温度 / 压力"],3)
        for i,(name,duration,end) in enumerate([("G_S010",100,100),("W_Ron11_background",500,600),("N_S140",100,700)]):
            for j,field in enumerate((name,duration,end,"300 °C / 20 MPa")):
                plan.setItem(i,j,QTableWidgetItem(str(field)))
        layout.addWidget(plan)
        layout.addWidget(QLabel("x− → x+      ·      定流量      ·      共同 Darcy 通量 1.18111431 × 10⁻⁸ m/s"))
        self.message = QLabel()
        self.message.setTextFormat(Qt.PlainText)
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        actions = QHBoxLayout()
        actions.addStretch()
        self.cancel = QPushButton("取消")
        self.save = QPushButton("保存并打开方案")
        self.save.clicked.connect(self.build)
        self.cancel.clicked.connect(self.reject)
        for button in (self.cancel,self.save):
            button.setAutoDefault(False)
            actions.addWidget(button)
        layout.addLayout(actions)
        self.validate()

    @staticmethod
    def _table(labels,n):
        table = QTableWidget(n,len(labels))
        table.setHorizontalHeaderLabels(labels)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.verticalHeader().hide()
        table.verticalHeader().setDefaultSectionSize(32)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(len(labels)-1,QHeaderView.Stretch)
        table.setMinimumHeight(34+32*n)
        return table

    def validate(self):
        slots = [b.currentData() for b in self.boxes.values() if b.currentData()]
        conflict = len(slots) != len(set(slots))
        self.message.setText("每种材料只能指定一次，请检查重复项。" if conflict else "")
        self.save.setEnabled(not conflict and set(slots) == set(design.ROLES))

    def reject(self):
        if self.process is None:
            super().reject()

    def build(self):
        self.source["codes"] = {k:box.currentData() for k,box in self.boxes.items()}
        self.message.setText("正在核对原始 CT，计算孔喉、有限库存和本样品流量…")
        for widget in (self.regions,self.save,self.cancel):
            widget.setEnabled(False)
        proc = self.process = QProcess(self)
        def done(code):
            if self.process is not proc:
                return
            self.process = None
            for widget in (self.regions,self.save,self.cancel):
                widget.setEnabled(True)
            proc.deleteLater()
            try:
                if code:
                    raise ValueError(bytes(proc.readAllStandardError()).decode(errors="replace")[-500:] or proc.errorString())
                result = json.loads(bytes(proc.readAllStandardOutput()).splitlines()[-1])
                self.revision_id = design.save_revision(self.service,self.source,result)
            except (ValueError, OSError, KeyError, IndexError, TypeError, DatabaseError) as exc:
                self.message.setText(f"未保存 · {exc}")
                return
            self.accept()
        proc.finished.connect(lambda code,_:done(code))
        proc.errorOccurred.connect(lambda err:done(1) if err==QProcess.FailedToStart else None)
        proc.start(str(design.geo.PYTHON),["-B",str(design.BUILDER),json.dumps(self.source)])
