"""Inspect one signed Darcy field through the normal result page."""
import csv
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
from PySide6.QtCore import Qt,QRectF,QObject,QRunnable,QThreadPool,Signal,Slot
from PySide6.QtGui import QColor,QPainter
from PySide6.QtWidgets import (QDialog,QWidget,QPushButton,QSpinBox,QComboBox,QVBoxLayout,
    QHBoxLayout,QLabel,QFileDialog,QMessageBox)


class Result(QObject):
    done=Signal(object)


class Reader(QRunnable):
    def __init__(self,cp):
        super().__init__()
        self.cp=cp
        self.result=Result()

    def run(self):
        try:
            from geochemistry.v250.gem_faces import read
            data=read(self.cp)
        except Exception as exc:
            data=str(exc)
        from shiboken6 import isValid
        if isValid(self.result):
            self.result.done.emit(data)


def export(data,stage,path,root):
    dest=Path(path)
    if dest.suffix.lower()!='.csv' or dest.is_symlink() or dest.resolve().is_relative_to(root.resolve()):
        raise ValueError('请在计算归档之外保存 CSV 文件')
    tmp=None
    try:
        with NamedTemporaryFile('w',dir=dest.parent,encoding='utf-8-sig',newline='',delete=False) as out:
            tmp=Path(out.name)
            w=csv.writer(out)
            w.writerow(['request','sample','stage','seconds','checkpoint','source','axis','x','y','z','net_m3_s'])
            header=[data['request'],data['sample'],stage,data['clock'],data['checkpoint'],
                    'archived' if data['exact'] else 'static']
            count=0
            for d,q in enumerate(data['full']):
                for ijk,v in np.ndenumerate(q):
                    if d!=2 and ijk[d] in (0,q.shape[d]-1):
                        continue
                    w.writerow([*header,'zyx'[d],*ijk[::-1],float(v)])
                    count+=1
        os.replace(tmp,dest)
        return count
    finally:
        if tmp and tmp.exists():
            tmp.unlink()


class Slice(QWidget):
    def __init__(self,parent):
        super().__init__(parent)
        self.setMinimumSize(245,245)
        self.setMouseTracking(True)
        self.data=None

    def bounds(self):
        n=min(self.width(),self.height())-6
        return QRectF((self.width()-n)/2,3,n,n)

    def paintEvent(self,event):
        if self.data is None:
            return
        p=QPainter(self)
        rect=self.bounds()
        n=self.data.shape[0]
        width=rect.width()/n
        for (i,j),v in np.ndenumerate(self.data):
            ratio=np.arcsinh(100*abs(v)/self.limit)/np.arcsinh(100.)
            c=np.array([177,55,26]) if v>0 else np.array([24,82,152])
            rgb=np.rint(c*ratio+np.array([249,249,246])*(1-ratio)).astype(int)
            p.fillRect(QRectF(rect.x()+width*j,rect.y()+width*(n-i-1),width+.2,width+.2),
                       QColor(*map(int,rgb)))
        p.setPen(QColor('#506574'))
        p.drawRect(rect)
        p.end()

    def mouseMoveEvent(self,event):
        if self.data is None:
            return
        rect=self.bounds()
        point=event.position()
        if not rect.contains(point):
            return
        n=len(self.data)
        j=min(int((point.x()-rect.x())/rect.width()*n),n-1)
        i=n-1-min(int((point.y()-rect.y())/rect.height()*n),n-1)
        idx=[i,j]
        idx.insert(self.axis,self.cut)
        self.value.setText(f"面坐标 (x, y, z) = {tuple(idx[::-1])}    {self.data[i,j]:+.9g} m³/s")


class FaceRates(QDialog):
    def __init__(self,cp,stage,parent):
        super().__init__(parent)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setWindowTitle('所选阶段 · 面流量')
        self.resize(725,630)
        self.cp=cp
        self.stage=stage
        self.data=None
        self.status=QLabel('正在核对归档面流量…' if 'darcy.npz' in cp.manifest['artifacts']
                           else '旧端点没有逐面数组。正在从保存的孔体与孔喉静态重建，不推进研究时钟。')
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.PlainText)
        layout=QVBoxLayout(self)
        layout.addWidget(self.status)
        self.tools=QWidget()
        row=QHBoxLayout(self.tools)
        row.setContentsMargins(0,0,0,0)
        self.axis=QComboBox()
        self.axis.addItems(['x 法向 · YZ 面','y 法向 · XZ 面','z 法向 · XY 面'])
        self.cut=QSpinBox()
        self.cut.setRange(0,25)
        self.button=QPushButton('导出全部面流量 CSV…')
        row.addWidget(self.axis)
        row.addWidget(QLabel('面序号'))
        row.addWidget(self.cut)
        row.addStretch()
        row.addWidget(self.button)
        layout.addWidget(self.tools)
        self.tools.setEnabled(False)
        self.plot=Slice(self)
        layout.addWidget(self.plot,1)
        self.legend=QLabel()
        self.legend.setWordWrap(True)
        layout.addWidget(self.legend)
        self.plot.value=QLabel('将指针移到网格上查看坐标和带符号流量')
        layout.addWidget(self.plot.value)
        self.axis.currentIndexChanged.connect(self.draw)
        self.cut.valueChanged.connect(self.draw)
        self.button.clicked.connect(self.save)
        self.reader=Reader(cp)
        self.reader.result.done.connect(self.loaded)
        QThreadPool.globalInstance().start(self.reader)

    @Slot(object)
    def loaded(self,data):
        if isinstance(data,str):
            self.status.setText('无法核验本阶段面流量。'+data)
            return
        self.data=data
        method='端点已保存的内面流量' if data['exact'] else f"静态重建，K 相对差 {data['relative_K_error']:.2g}"
        self.status.setText(f"{data['sample']}  ·  {self.stage}  ·  {data['clock']:g} s  ·  {method}\n"
                            f"Q = {data['Q']:.6g} m³/s    K = {data['K']:.6g} m²    x 端面由水量平衡还原，不含储水交换")
        self.tools.setEnabled(True)
        self.draw()

    def draw(self):
        if not self.data:
            return
        d=2-self.axis.currentIndex()
        q=self.data['full'][d]
        self.cut.blockSignals(True)
        self.cut.setRange(0 if d==2 else 1,q.shape[d]-1 if d==2 else q.shape[d]-2)
        self.cut.blockSignals(False)
        self.plot.axis=d
        self.plot.cut=self.cut.value()
        v=self.plot.data=np.take(q,self.cut.value(),axis=d)
        self.plot.limit=max(np.max(abs(q)),np.finfo(float).tiny)
        self.plot.value.setText('将指针移到网格上查看坐标和带符号流量')
        axes=['x 向右，y 向上','x 向右，z 向上','y 向右，z 向上'][d]
        self.legend.setText(f"{axes}    截面净流量 {v.sum():+.7g} m³/s\n"
                            f"蓝色负向，红色正向。当前法向全场共用反双曲正弦色阶，范围 ±{self.plot.limit:.5g} m³/s。")
        self.plot.update()

    def save(self):
        root=self.cp.directory.parents[1]
        file,_=QFileDialog.getSaveFileName(self,'导出面流量',root.name[:16]+'-'+self.stage+'-faces.csv','CSV (*.csv)')
        if file:
            try:
                count=export(self.data,self.stage,file,root)
                self.plot.value.setText(f'已导出 {count:,} 个面的流量')
            except (ValueError,OSError) as exc:
                QMessageBox.warning(self,'无法导出面流量',str(exc))
