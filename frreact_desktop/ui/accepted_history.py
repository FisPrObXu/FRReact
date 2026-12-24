"""Explore accepted CT inventories between fixed endpoints."""
import csv
from PySide6.QtCore import Qt,QPointF,QRectF,QTimer
from PySide6.QtGui import QPainter,QColor,QPen
from PySide6.QtWidgets import (QWidget,QComboBox,QLabel,QHBoxLayout,QVBoxLayout,
                               QFileDialog,QPushButton,QMessageBox,QSlider)
from ..core.gem_progress import accepted_history
from .language import current,variable_label

INTERVAL_FIELDS = {
    'dt_days': '化学更新间隔 (天)',
    'step_pore_volumes': '本步进水量 / 步初孔容 (倍)',
    'step_dose_m3': '本步进水量 (m³)',
    'transport_substeps': '本步输运子步数',
}


PAIR_FIELDS = {f'{zone}_whole_paired': f'{zone}_oxide_paired' for zone in ('mixed','only')}
DENSITY_FIELDS = {}
MATERIAL_FIELDS = {}
for phase,mineral in [('Pyrite','黄铁矿'),('Magnetite','磁铁矿'),('Ilmenite','钛铁矿'),('Rutile','金红石')]:
    key=f'oxide_{phase}_net_mol_m3'
    DENSITY_FIELDS[key]=f'other_{phase}_net_mol_m3'
    MATERIAL_FIELDS[key]=f'全域 · {mineral} 净变化 / 初始固体体积 (mol/m³)'
for zone, label in [('mixed','混合格'), ('only','仅含矿岩类的格子')]:
    MATERIAL_FIELDS[f'{zone}_whole_paired'] = label+' · 黄铁矿、金红石增且钛铁矿减（格）'
    for phase, mineral in [('Pyrite','黄铁矿'), ('Magnetite','磁铁矿'), ('Ilmenite','钛铁矿'), ('Rutile','金红石')]:
        MATERIAL_FIELDS[f'{zone}_oxide_{phase}_net_nmol'] = f'{label} · 含矿材料 {mineral} 净变化 (nmol)'


def missing_steps(rows, key):
    """Summarize absent measurements, excluding the A0 reference and keeping real zeros."""
    spans=[]
    for row in rows:
        step=row['step']
        if not step or key in row:
            continue
        if spans and step==spans[-1][1]+1:
            spans[-1][1]=step
        else:
            spans.append([step,step])
    text='、'.join(str(a) if a==b else f'{a}–{b}' for a,b in spans[:3])
    return text+(f' 等 {len(spans)} 段' if len(spans)>3 else '')


class Chart(QWidget):
    LEFT = 110
    RIGHT = 60

    def plot_width(self):
        return max(1, self.width()-self.LEFT-self.RIGHT)

    def __init__(self,parent):
        super().__init__(parent)
        self.page=parent
        self.setMinimumHeight(132)
        self.setAccessibleName('接受步曲线，单击定位到所选区间或最近的接受步')

    def mousePressEvent(self,e):
        if self.page.rows:
            frac=(e.position().x()-self.LEFT)/self.plot_width()
            target=frac*self.page.rows[-1]['clock_s']
            if self.page.field.currentData() in INTERVAL_FIELDS:
                index=next((i for i,row in enumerate(self.page.rows) if row['clock_s']>=target),
                           len(self.page.rows)-1)
                self.page.cursor.setValue(index)
                return
            self.page.cursor.setValue(min(range(len(self.page.rows)),
                key=lambda i:abs(self.page.rows[i]['clock_s']-target)))

    def paintEvent(self,event):
        r=self.page.rows
        key=self.page.field.currentData()
        if not r or not key:
            return
        p=QPainter(self)
        try:
            p.setRenderHint(QPainter.Antialiasing)
            p.fillRect(self.rect(),QColor('#fbfcfd'))
            left,top,width,height=self.LEFT,27,self.plot_width(),max(self.height()-65,1)
            scale,unit=self.page.scale
            duration=r[-1]['clock_s']
            interval=key in INTERVAL_FIELDS
            values=[row.get(key) for row in r]
            secondary=PAIR_FIELDS.get(key) or DENSITY_FIELDS.get(key)
            second=[row.get(secondary) for row in r] if secondary else []
            plotted=[v for v in values+second if v is not None]
            if not plotted:
                return
            lo,hi=min(plotted),max(plotted)
            def point(i, series=values):
                x=left+width*r[i]['clock_s']/max(1,duration)
                if series[i] is None:
                    return QPointF(x,top+height)
                y=top+height*(.5 if hi==lo else (hi-series[i])/(hi-lo))
                return QPointF(x,y)
            selected=self.page.cursor.value()
            if interval and selected:
                start=point(selected-1).x()
                p.fillRect(QRectF(start,top,point(selected).x()-start,height),QColor('#e1edf6'))
            for j in range(5):
                y=top+height*j/4
                x=left+width*j/4
                p.setPen(QColor('#dfe7ee'))
                p.drawLine(QPointF(left,y),QPointF(left+width,y))
                p.setPen(QColor('#274354'))
                if hi!=lo or j==2:
                    p.drawText(QRectF(0,y-10,left-9,20),Qt.AlignRight|Qt.AlignVCenter,
                               f'{hi-(hi-lo)*j/4:.6g}')
                if (duration or not j) and (width>=440 or j in (0,2,4)):
                    p.drawText(QRectF(x-55,top+height+6,110,20),Qt.AlignCenter,
                               f'{duration*j/(4*scale):.5g} {unit}')
            for i in range(1,len(r)):
                a,b=point(i-1),point(i)
                color=QColor({'G':'#a43b1e','W':'#146899','N':'#007768'}.get(r[i]['stage'],'#354858'))
                if i==1 or r[i-1]['stage']!=r[i]['stage']:
                    p.setPen(color)
                    p.drawText(QPointF(a.x()+3,18),r[i]['stage'])
                    p.setPen(QPen(color,1,Qt.DashLine))
                    p.drawLine(QPointF(a.x(),top),QPointF(a.x(),top+height))
                p.setPen(QPen(color,2))
                if key in MATERIAL_FIELDS:
                    for series, ink, style in ((values,'#155887',Qt.SolidLine),(second,'#b94b00',Qt.DashLine)):
                        if not series or series[i] is None:
                            continue
                        q=point(i,series)
                        p.setPen(QPen(QColor(ink),2,style))
                        if series[i-1] is not None:
                            p.drawLine(point(i-1,series),q)
                        p.setPen(Qt.NoPen)
                        p.setBrush(QColor(ink))
                        if series is values:
                            p.drawEllipse(q,3.4,3.4)
                        else:
                            p.drawRect(QRectF(q.x()-2,q.y()-2,4,4))
                    continue
                if interval:
                    if i>1 and a.y()!=b.y():
                        p.setPen(QPen(color,1,Qt.DotLine))
                        p.drawLine(a,QPointF(a.x(),b.y()))
                        p.setPen(QPen(color,2))
                    p.drawLine(QPointF(a.x(),b.y()),b)
                elif key=='step':
                    corner=QPointF(b.x(),a.y())
                    p.drawLine(a,corner)
                    p.drawLine(corner,b)
                else:
                    p.drawLine(a,b)
                if len(r)<250:
                    p.setBrush(color)
                    p.drawEllipse(b,1.7,1.7)
            mark=point(selected)
            p.setPen(QPen(QColor('#253849'),1,Qt.DashLine))
            p.drawLine(QPointF(mark.x(),top),QPointF(mark.x(),top+height))
            p.setBrush(QColor('#172f46'))
            p.setPen(QPen(Qt.white,1.5))
            if values[selected] is not None:
                p.drawEllipse(mark,5,5)
        finally:
            p.end()


class AcceptedHistory(QWidget):
    def __init__(self,context,run_id):
        super().__init__()
        self.context=context
        self.run_id=run_id
        self.rows=[]
        self.scale=(86400,'天')
        box=QVBoxLayout(self)
        row=QHBoxLayout()
        self.field=QComboBox()
        if current():
            current().changed.connect(self.choose)
        row.addWidget(self.field,1)
        refresh=QPushButton('读最新接受步')
        self.export=QPushButton('导出接受步 CSV…')
        self.export.setEnabled(False)
        row.addWidget(refresh)
        row.addWidget(self.export)
        box.addLayout(row)
        self.note=QLabel()
        self.note.setWordWrap(True)
        box.addWidget(self.note)
        self.chart=Chart(self)
        box.addWidget(self.chart,1)
        self.cursor=QSlider(Qt.Horizontal)
        box.addWidget(self.cursor)
        self.detail=QLabel()
        self.detail.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.detail.setWordWrap(True)
        box.addWidget(self.detail)
        self.interval=QLabel()
        self.interval.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.interval.setWordWrap(True)
        self.interval.setToolTip('每个接受步末更新一次化学平衡。进水倍数按该步流量 × 间隔 ÷ 上一接受态总孔容计算，'
                                 '不含储水交换，不能代表逐格水龄或时间收敛。')
        box.addWidget(self.interval)
        self.field.currentIndexChanged.connect(self.choose)
        self.cursor.valueChanged.connect(self.choose)
        refresh.clicked.connect(self.reload)
        self.export.clicked.connect(self.save)
        self.timer=QTimer(self)
        self.timer.setInterval(15000)
        self.timer.timeout.connect(self.update_tip)

    def update_tip(self):
        if not self.isVisible() or self.cursor.isSliderDown():
            return
        run=self.context.catalog.get_run(self.run_id)
        if run and run['accepted_s'] is not None and (
                not self.rows or run['accepted_s']!=self.rows[-1]['clock_s']):
            self.reload()
        elif self.rows and run and self.rows[-1]['step']:
            # The observer publishes just after the balance commit.
            from ..core.gem_progress import material_directory
            row=self.rows[-1]
            if 'oxide_class_ids' not in row and 'phase_record_error' not in row:
                folder=material_directory()/row['request']
                filename=row['checkpoint']+'.json'
                if ((folder/'oxide'/filename).is_file() or
                        ('mixed_cells' not in row and (folder/filename).is_file())):
                    self.reload()

    def hideEvent(self,event):
        self.timer.stop()
        super().hideEvent(event)

    def showEvent(self,event):
        super().showEvent(event)
        self.reload()
        if self.context.catalog.get_run(self.run_id)['status'] in ('QUEUED','RUNNING'):
            self.timer.start()

    def reload(self):
        try:
            data=accepted_history(self.context.catalog,self.run_id)
        except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
            prefix='以下保留上次已核对的记录。' if self.rows else ''
            self.note.setText(prefix+'暂时无法加载逐步记录。'+str(exc))
            return
        old=self.field.currentData()
        selected=self.cursor.value()
        follow=not self.rows or selected==len(self.rows)-1
        marker=None if follow else self.rows[selected]['checkpoint']
        self.rows=data
        self.scale=(31557600,'年') if data[-1]['clock_s']>=31557600 else (86400,'天')
        self.field.blockSignals(True)
        self.field.clear()
        for k,t in (('K_m2','渗透率 (m²)'),('pore_m3','孔容 (m³)'),('throat_m3','孔喉沉淀体积 (m³)'),
                    ('step','累计化学更新次数'),
                    ('active_feld_umol','可反应长石 (µmol)'),('whole_feld_umol','全岩长石 (µmol)'),
                    ('whole_Mg_umol','全岩固相 Mg (µmol)'),('whole_Si_umol','全岩固相 Si (µmol)'),
                    ('whole_Al_umol','全岩固相 Al (µmol)'),('Al_wt_pct','干基 Al (wt%)'),('dry_mg','干岩质量 (mg)')):
            if k in data[0]:
                variable_label(self.field,t,k)
        if len(data)>1:
            for key,title in INTERVAL_FIELDS.items():
                variable_label(self.field,title,key)
        for key,title in MATERIAL_FIELDS.items():
            if any(key in r for r in data):
                variable_label(self.field,title,key)
        for key in data[0]:
            if key.endswith('_stock_umol'):
                variable_label(self.field,key.removesuffix('_stock_umol')+' 可反应库存 (µmol)',key)
        self.field.setCurrentIndex(max(0,self.field.findData(old)))
        self.field.blockSignals(False)
        self.cursor.blockSignals(True)
        self.cursor.setRange(0,len(data)-1)
        self.cursor.setValue(next((i for i,r in enumerate(data) if r['checkpoint']==marker),len(data)-1))
        self.cursor.blockSignals(False)
        self.export.setEnabled(True)
        self.base_note=f"已接受 {len(data)-1} 步，另含起点 A0。试算和拒步不入图。中途点不代表可恢复端点。"
        invalid=sum('phase_record_error' in r for r in data)
        if invalid:
            self.base_note+=f' {invalid} 步分区记录未通过核对，相关值留空。'
        if any('density_error' in r for r in data):
            self.base_note+=' 部分初始体积或库存未通过核对，单位体积净变化留空。'
        support=next((r for r in reversed(data) if 'mixed_cells' in r),{})
        if support.get('mixed_cells')==0:
            self.base_note+=' 网格中没有含矿岩类与其他岩类共存的混合格。'
        ids=next((r['oxide_class_ids'] for r in reversed(data) if 'oxide_class_ids' in r),'')
        definition='含矿材料按预平衡前的钛铁矿配矿划分'
        if ids:
            definition+='（CT 标签 '+ids.replace('|','、')+'）'
        self.material_notes={}
        if data[0].get('Ilmenite_stock_umol')==0:
            self.material_notes['Ilmenite_stock_umol']=' A0 钛铁矿库存为零，后续相对 A0 只能持平或增加。'
        for key in MATERIAL_FIELDS:
            if self.field.findData(key)<0:
                continue
            cells=support.get(key.split('_')[0]+'_cells')
            scope=f'{definition}，本区共 {cells} 格。' if cells else ''
            if key in DENSITY_FIELDS:
                note=definition+'。蓝色实线为含矿材料，橙色虚线为其余材料。各自相对 A0 的净变化除以各自初始固体体积。'
                gaps=missing_steps(data,key)
                if gaps:
                    note+=f'两线均缺步号 {gaps}。'
            elif key in PAIR_FIELDS:
                other=PAIR_FIELDS[key]
                n=sum(other in r for r in data)
                whole=sum(key in r for r in data)
                legend=f'橙色虚线为含矿材料（{n} 步）' if n else '暂无含矿材料记录'
                note=scope+f'相对 A0，蓝色实线为整格（{whole} 步），{legend}。'
                if data[0].get('Ilmenite_stock_umol')==0:
                    note+='A0 钛铁矿库存为零，三相判据无法成立。请分别查看黄铁矿和金红石的净变化。'
                gaps=missing_steps(data,key)
                extra=missing_steps(data,other) if n else ''
                if gaps and extra==gaps:
                    note+=f'两线均缺步号 {gaps}。'
                else:
                    if gaps:
                        note+=f'整格缺步号 {gaps}。'
                    if extra:
                        note+=f'含矿材料缺步号 {extra}。'
            else:
                note=scope+'相对 A0 的材料净变化。'
                gaps=missing_steps(data,key)
                if gaps:
                    note+=f'缺步号 {gaps}。'
            self.material_notes[key]=note+'缺记录处断线。'
        self.choose()

    def choose(self):
        k=self.field.currentData()
        if self.rows and k:
            v=self.rows[self.cursor.value()]
            scale,unit=self.scale
            value=f"{v[k]:.9g}" if k in v else '—'
            self.note.setText(self.base_note+self.material_notes.get(k,''))
            if k in MATERIAL_FIELDS:
                if not v['step']:
                    value='A0 参考态'
                elif k in DENSITY_FIELDS and k in v:
                    phase=k.split('_')[1]
                    value=(f"含矿材料 {v[k]:.7g}    其余材料 {v[DENSITY_FIELDS[k]]:.7g}"
                           f"\n净变化量 (nmol)    含矿材料 {v['oxide_'+phase+'_net_nmol']:.7g}"
                           f"    其余材料 {v['other_'+phase+'_net_nmol']:.7g}")
                elif k in PAIR_FIELDS:
                    value=f"整格 {v.get(k,'缺记录')}    含矿材料 {v.get(PAIR_FIELDS[k],'缺记录')}"
                    zone=k.split('_')[0]
                    if zone+'_both' in v:
                        value+=(f"\n两者均满足 {v[zone+'_both']} 格，"
                                f"仅整格 {v[zone+'_whole_only']} 格，仅含矿材料 {v[zone+'_oxide_only']} 格")
                    prefix=zone+'_oxide_paired_magnetite_'
                    if prefix+'gain' in v:
                        value+=(f"\n含矿材料满足判据的格子中，磁铁矿较 A0 增加 {v[prefix+'gain']} 格，"
                                f"减少 {v[prefix+'loss']} 格")
                elif k not in v:
                    value='缺记录'
            elif k not in INTERVAL_FIELDS and k!='step':
                value+=f"    相对 A0  {v[k]-self.rows[0][k]:+.7g}"
            self.detail.setText(f"{v['sample']}  ·  {v['stage']}  ·  第 {v['step']} 步  ·  {v['clock_s']/scale:.8g} {unit}"
                f"    {self.field.currentText()}  {value}\n"
                f"检查点编号  {v['checkpoint']}")
            if v['step']:
                start=self.rows[self.cursor.value()-1]['clock_s']/86400
                self.interval.setText(f"化学更新累计 {v['step']} 次，本阶段 {v['stage_step']} 次  ·  "
                                      f"第 {start:.10g} 至 {v['clock_s']/86400:.10g} 天"
                                      f"（{v['dt_days']:.8g} 天），输运 {v['transport_substeps']} 子步  ·  "
                                      f"进水量为步初孔容的 {v['step_pore_volumes']:.6g} 倍")
            else:
                self.interval.setText('A0 预平衡起点，累计化学更新 0 次。尚无进水区间。')
        self.chart.update()

    def save(self):
        path,_=QFileDialog.getSaveFileName(self,'导出已接受记录',self.run_id+'-accepted.csv','CSV (*.csv)')
        if path:
            try:
                with open(path,'w',newline='',encoding='utf-8-sig') as f:
                    writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in self.rows for k in row)))
                    writer.writeheader()
                    writer.writerows(self.rows)
            except OSError as exc:
                QMessageBox.warning(self,'无法导出',str(exc))
