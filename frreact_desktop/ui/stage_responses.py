"""Run-scoped material balances with explicit units and preceding endpoints."""
import csv
from io import StringIO

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QHBoxLayout, QLabel,
                               QLineEdit, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..core.stage_responses import INHERITANCE_VIEWS, PAIRED_VIEWS, mineral_field, stage_responses

CHANGES=[
    ('unit','单位'),('net','相对 A0 净变化'),('gain','各阶段增量之和'),('loss','各阶段减量之和'),
    ('within_site','同位置跨阶段抵消'),('between_sites','不同位置抵消'),
    ('last_offset_gain','本段抵消前期增量'),('last_offset_loss','本段抵消前期减量'),
    ('offset_prior_gain','累计抵消前期增量'),('offset_prior_loss','累计抵消前期减量'),
    ('remaining_positive','相对 A0 增量之和'),('remaining_negative','相对 A0 减量之和'),('sites','位置数')]

VIEWS={
    'minerals':('矿物库存','各相的阶段变化相对上一端点。占比变化按百分点计，等于库存贡献加总干重贡献。',[
        ('mineral','矿物'),('stage_mol','阶段净变化 (mol)'),('from_A0_mol','相对 A0 (mol)'),
        ('end_wt_pct','末态占比 (%)'),('change_pp','占比变化 (百分点)'),('stock_pp','库存贡献 (百分点)'),
        ('dry_mass_pp','总干重贡献 (百分点)'),('start_mol','阶段初 (mol)'),('end_mol','阶段末 (mol)'),
        ('A0_mol','A0 (mol)'),('stage_mol_per_initial_kg','净变化 (mol/kg 初始干岩)'),
        ('appeared','新增位置数'),('disappeared','消失位置数'),('native','数据库相名')]),
    'elements':('元素收支','元素量均以 mol 计。流入、流出分别为正值。水相硫按元素总量报告。',[
        ('element','元素'),('solid_delta_mol','固相变化'),('mobile_delta_mol','移动水变化'),
        ('film_delta_mol','界面水变化'),('advection_in_mol','平流入'),('advection_out_mol','平流出'),
        ('storage_in_mol','储水入'),('storage_out_mol','储水出'),('residual_mol','原始残差'),
        ('solid_from_A0_mol','固相相对 A0'),('cumulative_advection_out_mol','累计平流出'),
        ('sulfate_delta_mol','硫酸盐 S 变化'),('sulfide_delta_mol','硫化物 S 变化'),
        ('native_delta_mol','自然硫变化'),('chlorite_delta_mol','绿泥石 Mg 变化')]),
    'hosts':('元素宿主','按化学计量折算。占比为该矿物所含元素占全部固相中该元素的份额，范围 0 至 1。',[
        ('element','元素'),('mineral','宿主矿物'),('group','类别或库名'),('delta_mol','阶段变化 (mol)'),
        ('end_fraction_of_solid','末态固相占比'),('end_mol','阶段末 (mol)'),('start_mol','阶段初 (mol)'),
        ('from_A0_mol','相对 A0 (mol)'),('atoms','化学计量系数')]),
    'feedback':('孔渗与供液','PV 分母为初始移动水体积。W/R 按平流水质量与初始干岩质量之比计。',[
        ('K_end_over_start','K末 / K初'),('K_ratio','K末 / K₀'),('end_K_m2','末态 K (m²)'),
        ('end_drop_Pa','末态压降 (Pa)'),('mobile_delta_m3','移动水变化 (m³)'),('film_delta_m3','界面水变化 (m³)'),
        ('throat_occupied_fraction','孔喉占用率'),('stage_outlet_redistribution','出口流量再分配'),
        ('stage_PV','阶段 PV'),('PV','累计 PV'),('stage_WR','阶段 W/R'),('WR','累计 W/R'),
        ('stage_storage_in_kg','储水入 (kg)'),('stage_storage_out_kg','储水出 (kg)'),
        ('Q_m3_s','流量 (m³/s)'),('darcy_m_s','Darcy 通量 (m/s)'),('dry_A0_kg','初始干重 (kg)'),
        ('dry_end_kg','末态干重 (kg)')]),
    'mineral_change':('矿物逐格变化','同格先合并材料。增减取相邻端点之差，不能据此追踪单颗晶体。',[
        ('mineral','矿物'),*CHANGES,('native','数据库相名')]),
    'solid_change':('固相元素逐格变化','同格先汇总各矿物中的元素。移动水、界面水与出入量见元素收支。',[
        ('element','固相元素'),*CHANGES]),
    'flow_change':('孔体与面通量变化','体积按单元统计。面通量按内部面的固定正方向计，以入口 Q 归一化。跨截面求和不能当作出口份额。',[
        ('quantity','物理量'),*CHANGES]),
    'composition':('成分与渗透率','总干重包含矿物结构水。氧化物为元素折算量。wt% 差值用百分点表示。渗透率按指定轴向给出。',[
        ('analyte','指标'),('kind','类型'),('unit','单位'),('basis','基准'),
        ('end_value','末态'),('A0_value','本样品 A0'),('from_A0','末态 − A0')]),
    'aqueous':('水相差异','相对 L₂ 以 SciPy 为分母。坐标从 0 起算，界面水用所在网格。局部归一化分母取两侧绝对值与 10⁻⁴ 中的最大值。',[
        ('domain','水域'),('component','组分'),('unit','单位'),('max_abs','最大绝对差'),
        ('relative_L2','相对 L₂'),('z','峰值 Z'),('y','峰值 Y'),('x','峰值 X'),
        ('scipy_at_peak','SciPy 峰值点'),('petsc_at_peak','PETSc 峰值点'),
        ('scipy_L2','SciPy L₂'),('petsc_L2','PETSc L₂'),('delta_L2','差值 L₂'),
        ('sites','位置数'),('above_readback_scale','超过读回尺度数'),
        ('largest_count','差异最大 1% 位置数'),('squared_share','差平方和占比 (0–1)'),
        ('max_scaled','最大归一化差'),('scaled_z','归一化 Z'),('scaled_y','归一化 Y'),('scaled_x','归一化 X'),
        ('scipy_at_scaled','SciPy 归一化峰值点'),('petsc_at_scaled','PETSc 归一化峰值点')]),
    'phases':('矿相差异','按网格和材料类别逐项比较。出现指库存为正，微量指大于零且不超过 10⁻²² mol。读回尺度供比较。',[
        ('phase','矿相'),('max_abs_mol','最大绝对差 (mol)'),('relative_L2','相对 L₂'),
        ('positive_scipy','SciPy 出现数'),('positive_petsc','PETSc 出现数'),
        ('only_scipy','仅 SciPy'),('only_petsc','仅 PETSc'),('trace_scipy','SciPy 微量数'),
        ('trace_petsc','PETSc 微量数'),('above_readback_scale','超过读回尺度数')]),
    'charge':('累计电荷','单位 eq。两水域之和减去 A0 和累计流入，再加累计流出。限值占比取残差绝对值除以原限值。',[
        ('backend','求解器'),('recomputed_eq','储水后复算'),('recorded_eq','储水后记录'),('budget_eq','限值'),
        ('after_storage_fraction','储水后占比 (0–1)'),('before_storage_fraction','储水前占比 (0–1)'),
        ('initial_eq','A0'),('mobile_eq','移动水'),('interface_eq','界面水'),
        ('advection_in_eq','平流入'),('advection_out_eq','平流出'),('storage_in_eq','储水入'),
        ('storage_out_eq','储水出'),('inlet_eq','累计流入'),('outlet_eq','累计流出')]),
    'observations':('观测对照','只在预登记节点对照。同体积且口径一致的独立定量观测可算差值。检出限和区间只报告相对位置。',[
        ('analyte','指标'),('raw','原值'),('unit','单位'),('model','模型'),('model_minus_observed','模型 − 观测'),
        ('comparison','判读'),('qualifier','原值类型'),('lower','下界'),('upper','上界或检出限'),
        ('role','用途'),('support','空间范围'),('kind','类型'),('basis','基准'),('source','原件'),
        ('location','位置'),('field','字段'),('csv_cell','CSV 坐标'),('source_sha256','原件 SHA-256')])
}
GEM_VIEWS={
    'minerals':('矿物库存','可反应库存，单位 mol。按同格各材料的总量统计增减，减量取正值。孔喉库存已包含在内。',[
        ('mineral','矿物'),('stage_mol','阶段净变化'),('from_A0_mol','相对 A0'),('gain','各格增量之和'),
        ('loss','各格减量之和'),('start_mol','阶段初'),('end_mol','阶段末'),('A0_mol','A0'),
        ('appeared','从零转正格数'),('disappeared','从正转零格数')]),
    'elements':('元素库存','单位 mol。移动水与膜水列给出储水后库存变化。边界通量另计。S 为氧化硫，Sred 为还原硫。',[
        ('element','组分'),('stage_mol','固相净变化'),('from_A0_mol','固相相对 A0'),
        ('mobile_mol','移动水变化'),('film_mol','膜水变化'),('start_mol','固相阶段初'),('end_mol','固相阶段末')]),
    'feedback':('水力反馈','采用本样品端点的压力重解结果。孔喉占用量与可供沉淀的指定容量单列。',[
        ('quantity','物理量'),('unit','单位'),('start','阶段初'),('end','阶段末'),('delta','阶段净变化'),
        ('A0_value','本样品 A0')])
}
TEXT=set('domain component backend phase element mineral native group analyte kind unit basis raw comparison qualifier role support source location field csv_cell source_sha256 quantity'.split())
LABELS={
    'pore':'孔体积','throat_fill':'孔喉占用体积','qx':'X 向内面通量','qy':'Y 向内面通量','qz':'Z 向内面通量',
    'mobile':'移动水','interface':'界面水',
    'mineral':'矿相','element':'元素','oxide':'氧化物当量','hydraulic':'水力','other':'其他',
    'total_dry_solid':'固相总干重','validation':'独立验证','input':'模型输入','context':'背景',
    'same_volume':'同体积','same_interval':'同层段','adjacent':'邻近','regional':'区域',
    'input_only':'仅作输入','context_only':'仅作背景','different_support':'空间范围不同',
    'reported':'报告值','reported_difference':'可算差值','interval':'区间','below_limit':'低于检出限',
    'at_or_above_limit':'达到或超过检出限','below_interval':'低于区间','above_interval':'高于区间',
    'within_interval':'区间内','no_matching_basis':'口径不同','unrepresented':'模型未表示',
    'not_detected':'未检出','not_determined':'未测定','blank':'空白','ordinal':'等级','not_reported':'未报告'
}


def display(key,value):
    if key=='unit' and value=='m3':
        return 'm³'
    if key in ('domain','kind','comparison','qualifier','role','support','basis','quantity'):
        return LABELS.get(value,value)
    return value


class StageResponsePage(QWidget):
    targetChanged = Signal()

    def __init__(self):
        super().__init__()
        layout=QVBoxLayout(self)
        row=QHBoxLayout()
        self.stage=QComboBox()
        self.view=QComboBox()
        self.search=QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.setPlaceholderText('筛选矿物、元素、指标或来源')
        self.copy=QPushButton('复制当前表')
        self.copy.setToolTip('复制筛选后各行、原始数值及端点编号，可直接粘贴到电子表格')
        for w in (self.stage,self.view,self.search,self.copy):
            row.addWidget(w)
        layout.addLayout(row)
        self.note=QLabel()
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.PlainText)
        layout.addWidget(self.note)
        fields = QHBoxLayout()
        fields.addWidget(QLabel('三维与分析'))
        self.basis = QComboBox()
        for label,key in [('阶段净变化','change'),('阶段末库存','end'),
                          ('阶段初库存','start'),('本样品 A0 库存','A0')]:
            self.basis.addItem(label,key)
        self.target = QLabel()
        self.target.setTextFormat(Qt.PlainText)
        self.target.setWordWrap(True)
        fields.addWidget(self.basis)
        fields.addWidget(self.target,1)
        self.changes=QPushButton('固相逐格变化…')
        self.changes.hide()
        self.changes.clicked.connect(self._show_changes)
        fields.addWidget(self.changes)
        layout.addLayout(fields)
        self.table=QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        layout.addWidget(self.table,1)
        self.view.currentIndexChanged.connect(self._change_view)
        self.stage.currentIndexChanged.connect(self._render)
        self.search.textChanged.connect(self._render)
        self.copy.clicked.connect(self._copy)
        self.table.itemSelectionChanged.connect(self._update_target)
        self.basis.currentIndexChanged.connect(self._update_target)
        self.phase = ''
        self.visible_rows = []

    def load(self,job):
        self.gem=job.get('kind')=='gem-ct'
        self.job=job
        self.views=GEM_VIEWS if self.gem else VIEWS
        self.basis.model().item(0).setEnabled(not self.gem)
        if self.gem and self.basis.currentData()=='change':
            self.basis.setCurrentIndex(self.basis.findData('end'))
        selected=self.stage.currentData()
        view=self.view.currentData()
        self.view.blockSignals(True)
        self.view.clear()
        for key,(title,_,_) in self.views.items():
            if key in PAIRED_VIEWS and job.get('kind')!='benchmark':
                continue
            if key in INHERITANCE_VIEWS and job.get('kind')!='geohistory':
                continue
            if key!='observations' or job.get('kind')=='geohistory':
                self.view.addItem(title,key)
        self.view.setCurrentIndex(max(0,self.view.findData(view)) if view else 0)
        self.view.blockSignals(False)
        self.search.blockSignals(True)
        self.search.clear()
        self.search.blockSignals(False)
        self.stage.blockSignals(True)
        self.stage.clear()
        self.error=''
        try:
            if self.gem:
                from ..core.gem_fields import responses
                self.data=responses(job['catalog'],job['id'])
                if not self.data:
                    self.error='等待第一个阶段末归档。已发布的 A0 可从场数据打开。'
            else:
                self.data=stage_responses(job)
        except (OSError,ValueError,KeyError,TypeError,csv.Error) as exc:
            self.data=[]
            self.error=f'阶段收支待核 · {exc}'
        for item in self.data:
            marker=item['marker']
            t=marker['elapsed_s']
            stamp=f'{t/86400:g} 天' if t<31557600 else f'{t/31557600:g} 年'
            label=f"第 {marker['stage']} 段 · {marker['fluid']} · {stamp}"
            if job.get('observation_stage')==marker['fluid']:
                label+=' · 观测节点'
            self.stage.addItem(label,marker['checkpoint'])
        index=self.stage.findData(selected) if selected else -1
        self.stage.setCurrentIndex(index if index>=0 else self.stage.count()-1)
        self.stage.blockSignals(False)
        self._render()

    def _change_view(self):
        self.search.clear()
        self._render()

    def _render(self):
        view=self.view.currentData()
        _,hint,columns=self.views[view]
        previous = self.phase
        self.visible_rows=[]
        self.table.setRowCount(0)
        self.table.setColumnCount(len(columns))
        self.table.setHorizontalHeaderLabels([title for _,title in columns])
        self.note.setToolTip('')
        self.copy.setEnabled(False)
        self.search.setEnabled(view!='feedback')
        if not self.data:
            self.note.setText(self.error)
            self._update_target()
            return
        item=self.data[self.stage.currentIndex()]
        raw=item[view]
        term=self.search.text().strip().casefold()
        self.visible_rows=[r for r in raw if not term or any(term in r.get(k,'').casefold() or
                           term in display(k,r.get(k,'')).casefold() for k in TEXT)]
        self.table.setRowCount(len(self.visible_rows))
        for i,r in enumerate(self.visible_rows):
            for j,(key,_) in enumerate(columns):
                v=r[key]
                text=(display(key,v) if key in TEXT else format(float(v),'.8g')) if v else '—'
                cell=QTableWidgetItem(text)
                cell.setToolTip(v or '未建模、不适用或分母为零')
                if key not in TEXT:
                    cell.setTextAlignment(Qt.AlignRight|Qt.AlignVCenter)
                self.table.setItem(i,j,cell)
        self.table.resizeColumnsToContents()
        self.copy.setEnabled(bool(self.visible_rows))
        empty=item.get('observation_note') if view in ('composition','observations') else '该阶段没有可分配的宿主。'
        if view in PAIRED_VIEWS:
            empty=item.get('comparison_note','配对差异待核')
        origin=item['previous']
        if view in INHERITANCE_VIEWS:
            marker=item['marker']
            empty=item.get('inheritance_note','逐格变化待核')
            origin=item['feedback'][0]['A0']
            prefix='只有一个阶段，跨阶段抵消按定义为零。' if marker['stage']==1 else '先核同一位置的反向变化，再核不同位置的余量。'
            hint=f"本样品 A0 至 {marker['fluid']} 末。{prefix}减量以正值列出。{hint}"
        self.note.setText(hint if raw else empty or '该阶段没有逐项观测。')
        self.note.setToolTip(f"{origin} → {item['marker']['checkpoint']}")
        if view in ('minerals','mineral_change','hosts','phases') or (self.gem and view=='elements'):
            for i,row in enumerate(self.visible_rows):
                if len(self.visible_rows)==1 or (previous and previous==row.get('mineral',row.get('phase'))):
                    self.table.selectRow(i)
                    break
        self._update_target()

    def _update_target(self):
        selected = self.table.selectionModel().selectedRows()
        self.phase = ''
        self.change_row=None
        show=getattr(self,'gem',False) and self.view.currentData() in ('minerals','elements')
        self.changes.setVisible(show)
        if len(selected)==1 and selected[0].row()<len(self.visible_rows):
            row = self.visible_rows[selected[0].row()]
            self.phase = row.get('mineral') or row.get('phase','')
            if show:
                self.change_row=row
        self.changes.setEnabled(bool(self.change_row))
        self.basis.setEnabled(bool(self.phase))
        if self.phase:
            message = f'{self.phase} · {self.basis.currentText()} · mol 矿物（本运行，格内各材料合计）'
        elif show and self.view.currentData()=='elements' and self.visible_rows:
            message = '点固相逐格变化可查净增、净减和原始基质体素数。' if self.change_row else '选择元素后可查固相逐格变化。'
        elif self.view.currentData() in ('minerals','mineral_change','hosts','phases') and self.visible_rows:
            message = '选中一行矿物后，可用顶部按钮打开该矿物的场。'
        else:
            message = '请在矿物库存表选择矿物。其他变量可从场数据打开。'
        self.target.setText(message)
        self.targetChanged.emit()

    def _show_changes(self):
        from PySide6.QtWidgets import QMessageBox
        from ..core.gem_fields import cell_changes
        from .cell_changes import CellChanges
        if not self.gem or not self.change_row:
            return
        try:
            result=cell_changes(self.job['catalog'],self.job['id'],self.change_row)
        except (OSError,ValueError,KeyError,TypeError,IndexError,EOFError) as exc:
            QMessageBox.warning(self,'无法核验逐格变化',str(exc))
            return
        dialog=CellChanges(result,self)
        dialog.exec()
        dialog.deleteLater()

    def field_payload(self, catalog, run_id):
        if not self.phase or self.stage.currentIndex()<0:
            raise ValueError('请先选择阶段和矿物')
        item = self.data[self.stage.currentIndex()]
        if self.gem:
            from ..core.gem_fields import mineral_target
            return mineral_target(catalog,run_id,item,self.phase,self.basis.currentData())
        return mineral_field(catalog, run_id, item, self.phase, self.basis.currentData())

    def _copy(self):
        if not self.visible_rows:
            return
        columns=self.views[self.view.currentData()][2]
        ids=['task','sample','fluid','time_s','stage_start','checkpoint','database_sha256']
        if self.view.currentData() in ('minerals','hosts','feedback','elements'):
            ids+=['A0','checkpoint_sha256','backend']
        if self.view.currentData() in ('composition','observations'):
            ids+=['A0','checkpoint_sha256','observation_stage']
        if self.view.currentData() in PAIRED_VIEWS:
            ids+=['A0','scipy_checkpoint','petsc_checkpoint','scipy_sha256','petsc_sha256','comparison_sha256']
        if self.view.currentData() in INHERITANCE_VIEWS:
            ids+=['A0','checkpoint_sha256','inheritance_sha256']
        stream=StringIO()
        writer=csv.writer(stream,delimiter='\t',lineterminator='\n')
        writer.writerow([title for _,title in columns]+ids)
        for r in self.visible_rows:
            def literal(key):
                value=r[key]
                if key in TEXT and value.lstrip().startswith(('=','+','-','@')):
                    return "'"+value
                return value
            writer.writerow([literal(k) for k,_ in columns]+[r[k] for k in ids])
        QApplication.clipboard().setText(stream.getvalue())
