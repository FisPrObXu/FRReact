"""Read physical fields at a retained checkpoint without dispatching a job."""
import json
from pathlib import Path
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QLabel, QVBoxLayout, QSpinBox,
    QTableWidget, QHeaderView, QTableWidgetItem, QAbstractItemView, QFileDialog, QMessageBox, QInputDialog)
from .engine_settings import plain
from .. import paths
from frreact_core.geochemistry.v250.gem_system import GEMS, require
from frreact_core.geochemistry.v250.runtime_checkpoint import RollingStore


def physical_cell(checkpoint, cell):
    """Load one post-storage state. Never include the unreacted proposal."""
    row = next(checkpoint.read_cells(cell, cell+1))
    names = checkpoint.manifest["metadata"]["model"]
    phases = names["phases"]
    total = [sum(col) for col in zip(*row["solid_mol"],strict=True)]
    entries = [("水力","压力",row["pressure_Pa"],"Pa"),
               ("孔隙","孔容合计",sum(row["pore_m3"]),"m³")]
    entries.extend(("孔喉",k,x,"mol") for k,x in zip(row.get("throat_phases",phases[-2:]),row["throat_mol"],strict=True))
    entries.extend(("全格固相",k,x,"mol") for k,x in zip(phases,total,strict=True))
    for key, label in (("mobile","移动水"),("film","膜水")):
        if key in row:
            entries.append((label,"水域孔容",row[key]["volume_m3"],"m³"))
            entries.extend((label,k,x,"mol") for k,x in
                           zip(names["components"],row[key]["storage_mol"],strict=True))
    return entries


def snapshot_cells(row,meta):
    """Keep the verified grid available after its checkpoint rotates."""
    import numpy as np
    with np.load(row['path'],allow_pickle=False) as grid:
        columns=[(info['domain'],info['label'],grid[key].ravel(),info['unit'])
                 for key,info in meta['npz_views'].items()]
    def values(index):
        return [(domain,name,a[index],unit) for domain,name,a,unit in columns
                if np.isfinite(a[index])]
    return values


class CellFields(QDialog):
    def __init__(self, checkpoint, bath, parent, *, saved=None):
        super().__init__(parent)
        model = checkpoint.manifest["metadata"]["model"]
        self.setWindowTitle(f"{model['sample']} · 储水后同钟字段")
        self.resize(720,670)
        box = QVBoxLayout(self)
        top = QHBoxLayout()
        kind = "历史诊断" if model["scope"]=="CT_DIAGNOSTIC" else "已接受"
        top.addWidget(QLabel(f"{kind}第 {checkpoint.manifest['clock_s']/86400:g} 天　·　{bath}　·　全局格号"))
        self.index = QSpinBox()
        self.index.setRange(0,checkpoint.cells-1)
        top.addWidget(self.index)
        self.position = QLabel()
        top.addWidget(self.position,1)
        box.addLayout(top)
        self.table = QTableWidget(0,4)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setHorizontalHeaderLabels(["所属区域","物理量 / 组分","数值","单位"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        box.addWidget(self.table)
        box.addWidget(plain("孔喉沉淀已计入全格固相。未设膜水的格子不列膜水行。0 表示有效零值。"))
        if model.get("request"):
            box.addWidget(plain(f"工单 run_{model['request'][:16]}　·　检查点 {checkpoint.manifest['id']}"))
        def refresh(cell):
            self.table.setRowCount(0)
            self.position.clear()
            try:
                rows = saved(cell) if saved is not None else physical_cell(checkpoint,cell)
            except (KeyError,ValueError,OSError,TypeError,EOFError) as exc:
                self.position.setText("无法核验该格")
                self.position.setToolTip(str(exc))
                return
            _, ny, nx = checkpoint.manifest['shape_zyx']
            z, rem = divmod(cell,nx*ny)
            y, x = divmod(rem,nx)
            self.position.setText(f"　Z {z}　Y {y}　X {x}　（从 0 起）")
            self.table.setRowCount(len(rows))
            for i,(zone,name,value,unit) in enumerate(rows):
                for j,text in enumerate((zone,name,f"{value:.10g}",unit)):
                    self.table.setItem(i,j,QTableWidgetItem(text))
        self.index.valueChanged.connect(refresh)
        refresh(0)


def read_ct(root, index, key):
    generations = RollingStore(root).retained()
    require(0 <= index < len(generations), "没有这代试算记录")
    cp = generations[index]
    meta = cp.manifest["metadata"]
    clock, model = meta["controller"], meta["model"]
    flow = json.loads(cp.read_artifact("current-feedback.json"))
    trial = json.loads(cp.read_artifact("current-transport.json"))
    chem = json.loads(cp.read_artifact("native-chemical.json"))
    time = clock["physical_s"]
    if 'schedule' in model:
        schedule = model['schedule']
        require(len(schedule)==2 and schedule[0]['start_s']==0 and
                [r['bath'] for r in schedule]==['G','W'] and
                schedule[1]['start_s']>0, "换液计划不符")
        active = schedule[int(time>schedule[1]['start_s'])]
        bath = active['bath']
        require(clock['bath']==bath, "边界与时钟不符")
        if bath=='W':
            switched = json.loads(cp.read_artifact('incoming.json'))
            require(switched['trial_s']==time and switched['input']==model['switch_sha256']
                    and switched['inlet_sha256']==active['sha256']==trial['inlet_sha256']
                    and switched['bath']==bath==trial['bath'] and switched['accepted_s']==0
                    and switched['trial_sha256']==cp.manifest['artifacts']['incoming.npy'],
                    "换液归档不一致")
    else:
        bath = model["boundary"]
        require(bath=="G", "旧记录缺少换液计划")
    require(model["scope"] == "CT_DIAGNOSTIC" and model["chemistry_engine"] == GEMS
            and model["sample"] == "55R"
            and model["grid"] == "87a7fae80715951100cec27ff86ef4878ac4329a4516fddd589cc979a07d059c"
            and model["transport_backend"] == "PETSc" and flow["grid"] == model["grid"]
            and flow["state"] == "DIAGNOSTIC_ONLY" and flow["bath"] == bath
            and cp.manifest["clock_s"] == flow["chemical_time_s"] == time
            and trial["accepted_s"] == clock["formal_s"] == 0
            and trial["trial_s"] == clock["pending_transport_s"] == time + model["interval_s"]
            and chem == meta["chemistry"] and not any(r["failed"] for r in chem.values())
            and flow["chemical"] == cp.manifest["artifacts"]["native-chemical.json"],
            "诊断时钟、化学结果或归档来源不一致")
    return cp, len(generations), chem[key], flow, trial



def selected_state(root, index):
    cp = RollingStore(root).retained()[index]
    meta = cp.manifest['metadata']
    m = meta['model']
    if m['scope']=='CT_DIAGNOSTIC':
        cp,_,_,flow,_ = read_ct(root,index,'rock')
        return cp,flow['bath']
    if m['scope']=='CT_PRODUCTION' and 'request' in m:
        cp.verify()
        interval = json.loads(cp.read_artifact('interval.json'))
        require(interval['end_s']==cp.manifest['clock_s'] and interval['bath']==meta['bath']
                and interval['parent']==cp.manifest['parent'], '正式时钟不匹配')
        return cp,meta['bath']
    require(m['scope']=='CT_PRODUCTION' and meta['controller']['formal_s']==cp.manifest['clock_s']
            and meta['controller']['physical_s']==cp.manifest['clock_s'], '正式时钟不匹配')
    return cp,meta['controller']['bath']


def browse_fields(parent):
    path,_ = QFileDialog.getOpenFileName(parent,'选择 CT 结果的 HEAD.json',str(paths.RESEARCH_ROOT),
                                         '滚动检查点 (HEAD.json)')
    if not path:
        return
    try:
        root = Path(path).parent
        states = RollingStore(root).retained()
        require(states,'没有已保存的状态')
        choices = [f"{cp.manifest['metadata']['model']['sample']}  ·  {cp.manifest['clock_s']/86400:g} 天  ·  {cp.manifest['id']}" for cp in states]
        choice,ok = QInputDialog.getItem(parent,'逐格字段','状态与时钟',choices,0,False)
        if ok:
            i = choices.index(choice)
            cp,bath = selected_state(root,i)
            require(cp.manifest['id']==states[i].manifest['id'],'检查点已轮换，请重新选择')
            CellFields(cp,bath,parent).exec()
    except (ValueError,KeyError,TypeError,IndexError,OSError,EOFError,RuntimeError) as exc:
        QMessageBox.warning(parent,'无法读取 CT 状态',str(exc))
