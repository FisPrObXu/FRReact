"""Read a registered geological experiment from one desktop catalogue snapshot."""
from __future__ import annotations

import json
from html import escape
from ..core.geological_model import preparation

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QDialogButtonBox, QHBoxLayout, QHeaderView,
    QLabel, QPlainTextEdit, QPushButton, QTableWidget, QTableWidgetItem,
    QTextBrowser, QVBoxLayout, QWidget,
)

YEAR = 31557600


def years(seconds):
    return "—" if seconds is None else f"{seconds/YEAR:.7f}".rstrip("0").rstrip(".") + " 年"


def recipe_for(spec,plan,key):
    recipe=spec.get("fluids",{}).get(key)
    if recipe is not None:
        return recipe
    identity=plan.get("fluid_identity",{}).get(key,{})
    digest=identity.get("raw_sha256")
    matches={stage["fluid"] for stage in spec.get("stages",[])
             if digest and stage.get("prepared_solution_sha256")==digest
             and stage.get("fluid") in spec.get("solutions",{})}
    if len(matches)!=1:
        raise ValueError(f"{key} 供液摘要与模型修订不匹配")
    return dict(id=matches.pop(),source_row=identity.get("source",""))


def stages(plan, live, spec):
    """Pending cases can have only the registered durations and recipes."""
    identities = plan.get("fluid_identity", {})
    records = {e["stage"]: e for e in live["endpoints"] if e.get("cold_verified")}
    clock = 0
    for i, step in enumerate(plan["schedule"], 1):
        key = step["fluid"]
        recipe = recipe_for(spec,plan,key)
        identity = identities.get(key, recipe)
        start = step.get("start_s", clock)
        clock = step["end_s"] if "end_s" in step else start + step["duration_s"]
        duration = clock - start
        accepted = min(duration, max(0, live["accepted_clock_s"] - start))
        if i in records:
            state = "已冷读回"
        elif accepted == duration:
            state = "待冷验发布"
        elif i == live["stage"]:
            state = live["label"]
        else:
            state = "待接续"
        yield [key, recipe["id"], years(duration), years(clock), years(accepted),
               f"{identity['temperature_C']:g} °C / {identity['pressure_Pa']/1.e6:g} MPa", state]


class RegisteredDesign(QWidget):
    def __init__(self, context, parent=None):
        super().__init__(parent)
        self.context = context
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.PlainText)
        self.summary.setStyleSheet("font-weight:600; color:#185483; padding:7px; background:#eaf3fa")
        layout.addWidget(self.summary)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["阶段", "边界配方", "历时", "累计端点", "本段已接受", "温度 / 压力", "进度"])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.setFixedHeight(self.table.horizontalHeader().sizeHint().height()
                                  + 3*self.table.verticalHeader().defaultSectionSize()+5)
        layout.addWidget(self.table)
        self.detail = QTextBrowser()
        self.detail.setStyleSheet("QTextBrowser {padding:6px; font-size:14px}")
        layout.addWidget(self.detail, 1)
        bar = QHBoxLayout()
        self.actions = {}
        for label,key in (("模型设置","model"),("登记并启动…","start"),("查看计算","run"),("三维查看","view3d"),("分析","analysis"),
                          ("计算管理器","compute"),("登记参数与来源","raw"),("刷新登记状态","refresh")):
            btn = QPushButton(label)
            btn.clicked.connect(lambda checked=False, k=key: self.open(k))
            bar.addWidget(btn)
            self.actions[key] = btn
        bar.addStretch()
        layout.addLayout(bar)
        self.field = QLabel()
        self.field.setWordWrap(True)
        layout.addWidget(self.field)
        self.table.currentCellChanged.connect(self.select_field)

    def _mode(self, revision_id, run_id=None):
        self.revision_id = revision_id
        self.official_project = None
        self.run_id = None
        self.field_id = None
        with QSignalBlocker(self.table):
            self.table.setRowCount(0)
        self.run_id = run_id
        self.detail.clear()
        self.field.setVisible(bool(run_id))
        self.field.clear()
        for key in ("run","view3d","analysis","refresh"):
            self.actions[key].setVisible(bool(run_id))
        self.actions["start"].setVisible(not run_id)
        self.actions["start"].setEnabled(False)
        self.actions["start"].setText("登记并启动…")
        self.actions["raw"].setText("登记参数与来源" if run_id else "方案参数")

    def show_preparation(self, revision_id, spec):
        self._mode(revision_id)
        self.source = spec
        self.params = {}
        try:
            record = preparation(spec)
            self.params = {"comparison_input":record}
            self.actions["start"].setEnabled(True)
            from ..core.geo_request import last_status, draft_path
            latest = last_status(spec)
            current = self.context.catalog.scalar(
                "SELECT project_id FROM desktop_runs WHERE json_extract(meta_json,'$.campaign_role')='geohistory' "
                "AND json_extract(meta_json,'$.source_sample')=? LIMIT 1",(record['sample'],))
            self.official_project = current
            state = latest.get("state","待登记    ·    A0 待验")
            if current:
                self.actions["start"].setText("打开正式方案")
                state = "已登记"
            elif latest:
                self.actions["start"].setText("查看提交")
                if latest.get("experiment"):
                    state = latest["experiment"] + " · " + state
            self.summary.setText(f"{record['sample']}  ·  {state}")
            self.table.setRowCount(3)
            clock = 0
            for i, (name, row) in enumerate(zip("GWN",spec["stages"])):
                clock += row["duration_s"]
                items = (name,row["fluid"],years(row["duration_s"]),years(clock),"—",
                         f"{row['temperature_C']:g} °C / {spec['pressure_Pa']/1e6:g} MPa","待登记")
                for col, value in enumerate(items):
                    self.table.setItem(i,col,QTableWidgetItem(value))
            self.table.selectRow(0)
            db = self.context.database_manager.get(spec["database_id"])
            database = db["title"] if db else spec["database_id"]
            grid = " × ".join(str(spec["grid"][k]) for k in ("nx","ny","nz"))
            materials = "　 ·　".join(escape(str(m["label"])+" "+m["name"]) for m in spec["materials"])
            phases = "、".join(escape(v["name"]) for v in spec["minerals"])
            boundary = spec["boundary"]
            frame = spec["ct_source"]["coordinate_frame"]
            axes = "xyz".index(boundary["inlet"][0])
            area = 1.
            for i, (size, spacing) in enumerate(zip(spec["ct_source"]["native_shape_zyx"][::-1], frame["spacing_m_xyz"], strict=True)):
                if i != axes:
                    area *= size * spacing
            if area <= 0:
                raise ValueError("入口面积无效")
            flux = boundary["inlet_flow_m3_s"]/area
            fields = {"hole":"钻孔","interval":"孔段","depth":"深度","lithology":"岩性","observation_stage":"观测节点"}
            draft = draft_path(spec)
            saved = {}
            if draft.is_file():
                try:
                    values = json.loads(draft.read_bytes())
                    if isinstance(values,dict):
                        saved = values
                except (ValueError,OSError):
                    pass
            remaining = [v for k,v in fields.items() if not (saved.get(k) or record.get(k))]
            for key,title in (("mineralogy","矿物原表"),("whole_rock","全岩原表")):
                if not (saved.get(key) or record.get("sources",{}).get(key,{}).get("path")):
                    remaining.append(title)
            form = ("<b>待补资料</b>　"+"、".join(remaining) if remaining else
                    "<b>登记草稿</b>　"+escape(str(saved.get("interval") or record.get("interval","")))+
                    "　·　观测 "+escape(str(saved.get("observation_stage") or record.get("observation_stage","")))+" 末")
            self.detail.setHtml(
                f"<p><b>模型</b>　{escape(database)}　·　网格 {grid}</p>"
                f"<p><b>CT 分区</b>　{materials}</p>"
                f"<p><b>边界</b>　{escape(boundary['inlet'])} → {escape(boundary['outlet'])}　·　"
                f"Darcy 通量 {flux:.9g} m/s　·　流量 {boundary['inlet_flow_m3_s']:.9g} m³/s</p>"
                f"<p><b>矿相（{len(spec['minerals'])}）</b>　{phases}</p>"
                f"<p>{form}</p>")
        except (ValueError, KeyError, TypeError, OSError) as error:
            self.table.setRowCount(0)
            self.summary.setText(f"方案读取失败 · {error}")

    def show_run(self, run):
        self._mode(run["model_revision_id"],run["id"])

        self.params = json.loads(run["params_json"])
        live = self.params["live"]
        plan = self.params["physical_plan"]
        spec = self.context.project_service.model_spec(run["model_revision_id"])
        self.source = spec
        db = self.context.database_manager.get(run["database_id"])
        name = db["title"] if db else run["database_id"]
        self.summary.setText(
            f"{live['sample']}  ·  {live['label']}      "
            f"已接受 {years(live['accepted_clock_s'])} / {years(live['target_s'])}      "
            f"试算至 {years(live.get('attempted_end_s'))}      "
            f"截止 {self.params['cutoff'][:19].replace('T',' ')}")
        try:
            data = list(stages(plan,live,spec))
        except (KeyError,ValueError,TypeError) as exc:
            self.table.setRowCount(0)
            self.detail.clear()
            self.summary.setText(f"工单 {run['id']} 的阶段无法核对 · {exc}")
            self.select_field()
            return
        self.table.blockSignals(True)
        self.table.setRowCount(len(data))
        for i, items in enumerate(data):
            for col,value in enumerate(items):
                self.table.setItem(i,col,QTableWidgetItem(value))
            self.table.item(i,1).setToolTip(recipe_for(spec,plan,items[0]).get("source_row",""))
        self.table.blockSignals(False)
        self.table.selectRow(max(0, (live.get("stage") or 1)-1))
        clock = plan.get("clock", {})
        dt = (f"外层步长 {clock['minimum_s']/86400:g} 至 {clock['maximum_s']/86400:g} 天"
              if clock else "未启动")
        names = spec.get("phases") or [m["name"] for m in spec["minerals"]]
        phases = "、".join(escape(p) for p in names)
        self.detail.setHtml(
            f"<p><b>模型</b>　{escape(str(name))}　·　网格 {escape(str(run['grid']))}³　·　"
            f"观测对照 {escape(str(live['observation_stage']))} 末　·　A0 {escape(live['a0'])}</p>"
            f"<p><b>流动</b>　沿 {escape(live['axis'])} 方向　·　Darcy 通量 {live['darcy_m_s']:.8g} m/s　"
            f"× 外表面积 {live['area_m2']:.7g} m²　=　流量 {live['flow_m3_s']:.7g} m³/s</p>"
            f"<p><b>求解</b>　{escape(live['backend'])} + PhreeqcRM　·　计划 {live['mpi_ranks']} 个 MPI 进程"
            f"，{live['component_groups']} 组　·　当前 {live.get('active_ranks',0)} 个进程　·　"
            f"{escape(live['transport'])}　·　{dt}</p>"
            f"<p><b>矿相（{len(names)}）</b>　{phases}</p>"
            f"<p><b>耦合</b>　{escape(plan.get('coupling_strategy','执行时核对'))}　·　"
            f"界面水消元{'开启' if live.get('condense_films') else '关闭'}"
            "</p>"
            f"<p><b>任务</b>　{escape(live['id'])}</p>"
            f"<p><b>恢复入口</b>　{escape(live.get('recovery') or live['a0'])}</p>")
        self.select_field()

    def select_field(self, *_):
        if not self.run_id:
            return
        live = self.params["live"]
        stage = self.table.currentRow()+1
        marker = next((e for e in live["endpoints"] if e["stage"]==stage and e.get("cold_verified")),None)
        if marker:
            checkpoint, t = marker["checkpoint"], marker["elapsed_s"]
        elif stage == (live.get("stage") or 1):
            checkpoint = (live.get("recovery_head") or {}).get("id") or live["a0"]
            t = live["accepted_clock_s"]
        else:
            checkpoint, t = None, None
        self.field_id = next((r["id"] for r in self.context.catalog.field_sets(self.run_id)
                              if checkpoint and r["time_s"]==t and
                              json.loads(r["meta_json"]).get("accepted_checkpoint")==checkpoint), None)
        self.field.setText(f"场数据 · {years(t)}" if self.field_id else "场数据 · —")
        for key in ("view3d","analysis"):
            self.actions[key].setEnabled(bool(self.field_id))

    def open(self, key):
        if key == "start" and not self.run_id:
            if self.official_project:
                self.context.open_tab("experiments",{"project_id":self.official_project})
                return
            from .geo_start import StartHistory
            try:
                dialog = StartHistory(self.source,self)
                dialog.exec()
                dialog.deleteLater()
                self.show_preparation(self.revision_id,self.source)
            except (ValueError,OSError,KeyError,TypeError) as exc:
                self.context.notify(str(exc))
            return
        if key == "model":
            self.context.open_tab("model",{"revision_id":self.revision_id})
            return
        if not self.run_id and key not in ("raw","compute"):
            return
        if key == "refresh":
            row = self.context.catalog.get_run(self.run_id)
            if row:
                self.show_run(row)
            return
        if key != "raw":
            self.context.open_tab(key, {"run_id": self.run_id, "field_set_id":self.field_id})
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("模型与执行计划")
        layout = QVBoxLayout(dialog)
        text = QPlainTextEdit()
        text.setReadOnly(True)
        text.setPlainText(json.dumps(dict(**self.params,model=self.source),ensure_ascii=False,indent=2))
        layout.addWidget(text)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.resize(850,620)
        dialog.exec()
