"""Query and export signed solid changes in the existing stage balance view."""
import numpy as np
from PySide6.QtCore import Qt,QAbstractTableModel
from PySide6.QtWidgets import (QDialog,QTableView,QLabel,QComboBox,QFileDialog,QMessageBox,
    QAbstractItemView,QHBoxLayout,QVBoxLayout,QPushButton,QHeaderView)
from ..core.gem_fields import change_csv,mineral_pairs
from .cell_fields import CellFields


class ChangeRows(QAbstractTableModel):
    labels=['格号','X','Y','Z','阶段初 (pmol)','阶段末 (pmol)','净变化 (pmol)','基质体素','膜水']

    def __init__(self,fields,parent):
        super().__init__(parent)
        self.fields=list(fields.values())
        self.ids=fields['cell']
        self.col=0
        self.order=Qt.AscendingOrder

    def rowCount(self,parent=None):
        return len(self.ids)

    def columnCount(self,parent=None):
        return len(self.labels)

    def headerData(self,section,orientation,role):
        if orientation==Qt.Horizontal and role==Qt.DisplayRole:
            return self.labels[section]

    def data(self,index,role):
        if not index.isValid():
            return
        if role==Qt.TextAlignmentRole:
            return Qt.AlignRight|Qt.AlignVCenter
        if role not in (Qt.DisplayRole,Qt.ToolTipRole):
            return
        j=index.column()
        v=self.fields[j][self.ids[index.row()]]
        if j==8:
            return '有' if v else '无'
        if 4<=j<=6:
            if role==Qt.ToolTipRole:
                return f'{v:.17g} mol'
            return f'{v*1.e12:.8g}'
        return str(v)

    def sort(self,column,order=Qt.AscendingOrder):
        if column<0:
            return
        self.col,self.order=column,order
        self.filter(self.ids)

    def filter(self,ids):
        x=self.fields[self.col][ids]
        order=np.lexsort((ids,x if self.order==Qt.AscendingOrder else -x))
        self.beginResetModel()
        self.ids=ids[order]
        self.endResetModel()


class CellChanges(QDialog):
    def __init__(self,result,parent):
        super().__init__(parent)
        self.result=result
        data,meta,_=result
        self.setWindowTitle('阶段收支 · 固相逐格变化')
        self.resize(946,580)
        layout=QVBoxLayout(self)
        head=QLabel(f"{meta['sample']}    {meta['start_stage']} → {meta['stage']}    ·    {meta['variable']}    ·    可反应固相")
        head.setToolTip(f"{meta['run']}   {meta['revision']}\n{meta['parent']} → {meta['checkpoint']}")
        layout.addWidget(head)
        row=QHBoxLayout()
        layout.addLayout(row)
        self.sign=QComboBox()
        self.sign.addItems(['全部格','净增','净减','不变','从零转正','从正转零','阶段初为正','阶段末为正',
                            '两端均为正','两端均为零'])
        self.sign.setToolTip('按两个已保存状态筛选。两端均为正无法证明中途一直存在。')
        self.info=QLabel()
        self.info.setWordWrap(True)
        self.save=QPushButton('导出筛选结果 CSV…')
        row.addWidget(self.sign)
        row.addWidget(self.info,1)
        row.addWidget(self.save)
        extra=QHBoxLayout()
        layout.addLayout(extra)
        extra.addWidget(QLabel('同格矿物'))
        self.phase=QComboBox()
        self.phase.addItem('不限')
        self.phase.addItems(result[2][0].manifest['metadata']['model']['phases'])
        self.condition=QComboBox()
        self.condition.addItems(['阶段末为正','阶段初为正','两端均为正','从零转正','从正转零','两端均为零'])
        self.pairs=None
        self.summary=QLabel()
        self.summary.setWordWrap(True)
        extra.addWidget(self.phase)
        extra.addWidget(self.condition)
        extra.addWidget(self.summary,1)
        self.table=QTableView()
        self.rows=ChangeRows(data,self.table)
        self.table.setModel(self.rows)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        for j,width in enumerate((67,40,40,40,137,137,137,94,56)):
            if j not in (4,5,6):
                self.table.horizontalHeader().setSectionResizeMode(j,QHeaderView.Fixed)
                self.table.setColumnWidth(j,width)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(0,Qt.AscendingOrder)
        layout.addWidget(self.table,1)
        bottom=QHBoxLayout()
        layout.addLayout(bottom)
        note=QLabel(f"基质体素按原始标签 {meta['matrix_labels']} 计，每格共 {meta['voxels_per_cell']} 个体素。"
                    "表中单位 pmol，CSV 为 mol。")
        note.setWordWrap(True)
        bottom.addWidget(note,1)
        self.first=QPushButton('查看阶段初')
        self.last=QPushButton('查看阶段末')
        bottom.addWidget(self.first)
        bottom.addWidget(self.last)
        self.first.clicked.connect(lambda:self.inspect(0))
        self.last.clicked.connect(lambda:self.inspect(1))
        self.save.clicked.connect(self.export)
        self.sign.currentIndexChanged.connect(self.refresh)
        self.phase.currentIndexChanged.connect(self.refresh)
        self.condition.currentIndexChanged.connect(self.refresh)
        self.table.doubleClicked.connect(lambda:self.inspect(1))
        self.table.selectionModel().selectionChanged.connect(self.active)
        self.rows.modelReset.connect(self.active)
        self.refresh()

    def active(self):
        ok=bool(self.table.selectionModel().selectedRows())
        self.first.setEnabled(ok)
        self.last.setEnabled(ok)

    def refresh(self):
        data=self.result[0]
        a,b,d=[data[k] for k in ('start_mol','end_mol','delta_mol')]
        mask=[np.ones_like(d,bool),d>0,d<0,d==0,(a==0)&(b>0),(a>0)&(b==0),a>0,b>0,
              (a>0)&(b>0),(a==0)&(b==0)][self.sign.currentIndex()]
        use=self.phase.currentIndex()>0
        self.condition.setEnabled(use)
        self.summary.setText('按同一格号核对另一矿物的两个端点。')
        self.export_result=self.result
        if use:
            name=self.phase.currentText()
            try:
                if self.pairs is None:
                    self.pairs=mineral_pairs(self.result)
                u,v=self.pairs[name]
            except (KeyError,OSError,ValueError,RuntimeError) as exc:
                self.rows.filter(data['cell'][:0])
                self.save.setEnabled(False)
                self.info.setText('无法核对同格矿物')
                self.summary.setText(str(exc))
                self.active()
                return
            mask&=[v>0,u>0,(u>0)&(v>0),(u==0)&(v>0),(u>0)&(v==0),(u==0)&(v==0)][self.condition.currentIndex()]
            totals=[x[mask].sum()*1.e12 for x in (u,v)]
            self.summary.setText(f'所选格合计 {totals[0]:.8g} → {totals[1]:.8g} pmol')
            meta=dict(self.result[1],primary_filter=self.sign.currentText(),filter_mineral=name,
                      mineral_filter=self.condition.currentText())
            self.export_result=(dict(data,filter_start_mol=u,filter_end_mol=v),meta,self.result[2])
        ids=data['cell'][mask]
        self.rows.filter(ids)
        self.info.setText(f'当前 {len(ids):,} / {len(d):,} 格    ·    净变化合计 {d[ids].sum()*1.e12:.9g} pmol')
        self.save.setEnabled(bool(len(ids)))
        if len(ids):
            self.table.selectRow(0)
            self.table.scrollToTop()
        self.active()

    def inspect(self,side):
        current=self.table.selectionModel().selectedRows()
        if not current:
            return
        cell=int(self.rows.ids[current[0].row()])
        _,meta,cp=self.result
        dialog=CellFields(cp[side],meta['stage' if side else 'start_stage'],self)
        dialog.index.setValue(cell)
        dialog.exec()
        dialog.deleteLater()

    def export(self):
        m=self.export_result[1]
        suffix='_'+m['filter_mineral']+'_'+m['mineral_filter'] if 'filter_mineral' in m else ''
        name=f"{m['run']}_{m['stage']}_{m['variable']}{suffix}.csv"
        path,_=QFileDialog.getSaveFileName(self,'保存筛选结果',name,'CSV (*.csv)')
        if path:
            try:
                change_csv(self.export_result,self.rows.ids,path)
            except (OSError,ValueError) as exc:
                QMessageBox.warning(self,'导出失败',str(exc))
