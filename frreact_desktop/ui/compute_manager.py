"""Compute Manager: governed run submission, lifecycle and dependency inspection."""
from __future__ import annotations

import json
from pathlib import Path
import threading
import re
import sqlite3
from contextlib import contextmanager

from ..paths import frreact_source_root
from ..core.task_scope import formal_history, tasks

from PySide6.QtCore import Qt, QTimer, QSignalBlocker, QItemSelectionModel
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QDialogButtonBox, QFormLayout,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMenu, QMessageBox, QPlainTextEdit,
    QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ..core.governance import RunRequest
from ..core.object_model import RunKind, RunStatus
from .properties import STATUS_STYLE
from .run_time import CreatedItem, add_created_column
from .job_settings import JobSettings
from ..core import pending, experiment_queue, native_control, ct_dispatch, gem_progress
from ..core.removal import FINAL_STATES
from ..core.authoring import mpi_defaults


class NewRunDialog(QDialog):
    def __init__(self, context, parent: QWidget | None = None):
        super().__init__(parent)
        self.context = context
        self.setWindowTitle("新建计算请求")
        self.resize(720, 560)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.project_combo = QComboBox()
        for row in context.catalog.list_projects():
            self.project_combo.addItem(row["title"] or row["name"], row["id"])
        self.revision_combo = QComboBox()
        self.database_combo = QComboBox()
        self.database_combo.addItem("（未选择）", "")
        from ..core.databases import requires_ht_adapter
        for row in context.catalog.list_databases():
            if requires_ht_adapter(row["id"]):
                continue
            self.database_combo.addItem(row["title"] or row["name"], row["id"])
        self.job = JobSettings()
        self.title = self.job.title
        self.purpose = QLineEdit()
        self.purpose.setPlaceholderText("科学目的")
        self.kind_combo = QComboBox()
        for label, value in (("候选计算", RunKind.CANDIDATE.value),
                             ("正式科研",
                              RunKind.PRODUCTION.value),
                             ("诊断试验", RunKind.DIAGNOSTIC.value)):
            self.kind_combo.addItem(label, value)
        form.addRow("项目", self.project_combo)
        form.addRow("模型版本", self.revision_combo)
        form.addRow("数据库", self.database_combo)
        form.addRow(self.job)
        form.addRow("科学目的", self.purpose)
        form.addRow("类别", self.kind_combo)
        layout.addLayout(form)
        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setProperty("translateReport", True)
        self.preview.setPlaceholderText("")
        layout.addWidget(self.preview, 1)
        buttons = QHBoxLayout()
        self.preflight_button = QPushButton("预检")
        self.submit_button = QPushButton("登记计算请求")
        self.submit_button.setEnabled(False)
        buttons.addWidget(self.preflight_button)
        buttons.addStretch(1)
        buttons.addWidget(self.submit_button)
        box = QDialogButtonBox(QDialogButtonBox.Close)
        box.rejected.connect(self.reject)
        buttons.addWidget(box)
        layout.addLayout(buttons)
        self.project_combo.currentIndexChanged.connect(self._reload_revisions)
        self.revision_combo.currentIndexChanged.connect(self._revision_resources)
        self.preflight_button.clicked.connect(self.run_preflight)
        self.submit_button.clicked.connect(self.submit)
        for box in (self.revision_combo, self.database_combo, self.kind_combo):
            box.currentIndexChanged.connect(self._invalidate)
        self.job.changed.connect(self._invalidate)
        self.purpose.textChanged.connect(self._invalidate)
        self._report = None
        self._request = None
        index = self.project_combo.findData(context.current_project_id)
        if index >= 0:
            self.project_combo.setCurrentIndex(index)
        self._reload_revisions()

    def _invalidate(self, *_):
        self._report = self._request = None
        self.submit_button.setEnabled(False)
        self.preview.clear()

    def _reload_revisions(self) -> None:
        self._invalidate()
        self.revision_combo.clear()
        project_id = self.project_combo.currentData()
        project = self.context.catalog.get_project(project_id)
        self.job.load(self.project_combo.currentText() + " · 新计算",
                      research=bool(project and project["kind"] == "research"))
        for revision in self.context.project_service.list_revisions(str(project_id or "")):
            self.revision_combo.addItem(
                f"{revision['name']} · {revision['title']}", revision["id"])
        self.submit_button.setEnabled(False)

    def _revision_resources(self):
        key = self.revision_combo.currentData()
        if self.job.ranks.isEnabled() and key:
            spec = self.context.project_service.model_spec(key)
            self.job.load_mpi(mpi_defaults(self.context.catalog, key, spec))

    def _build_request(self) -> RunRequest | None:
        revision_id = self.revision_combo.currentData()
        if not revision_id:
            return None
        spec = self.context.project_service.model_spec(str(revision_id))
        stages = spec.get("stages") or []
        grid = int((spec.get("grid") or {}).get("nx") or 25)
        return RunRequest(
            project_id=str(self.project_combo.currentData()),
            model_revision_id=str(revision_id),
            sample_id=(spec.get("ct_source") or {}).get("sample_id", ""),
            database_id=str(self.database_combo.currentData() or spec.get("database_id") or ""),
            **self.job.values(),
            purpose=self.purpose.text().strip(),
            kind=str(self.kind_combo.currentData()),
            grid=grid,
            boundary=dict(spec.get("boundary") or {}),
            temperature_C=stages[0].get("temperature_C") if stages else None,
            stages=stages,
            fluid_sequence=[str(stage.get("fluid")) for stage in stages],
            physics={"hydraulic_feedback": spec.get("hydraulic_feedback"),
                     "porosity": spec.get("porosity"),
                     "permeability_m2": spec.get("permeability_m2")},
            spec=spec,
        )

    def run_preflight(self) -> None:
        request = self._build_request()
        if request is None:
            QMessageBox.information(self, "缺少模型", "请先创建模型版本。")
            return
        report = self.context.compute.preflight(request)
        lines = [f"身份指纹：{report.identity_hash[:32]}", ""]
        for check in report.checks:
            mark = {"ok": "✓", "warn": "!", "fail": "✗"}.get(check.status, "·")
            lines.append(f"{mark} {check.label}：{check.message}")
        if report.reusable_run_id:
            lines.append("")
            lines.append(f"可复用运行：{report.reusable_run_id}")
        lines.append("")
        lines.append("结论：" + ("可登记计算请求" if report.approved else
                               ("已存在合格结果，应直接复用" if report.duplicate
                                else "预检未通过")))
        self.preview.setPlainText("\n".join(lines))
        self._report = report
        self._request = request
        self.submit_button.setEnabled(report.approved and not report.duplicate)

    def submit(self) -> None:
        if self._request is None:
            self.run_preflight()
        if self._request is None or self._report is None:
            return
        if self._report.duplicate:
            QMessageBox.information(self, "复用已有结果",
                                    f"已有相同科学条件的合格结果：{self._report.reuse_label}")
            return
        result = self.context.compute.submit(self._request)
        if not result.accepted:
            QMessageBox.warning(self, "提交未接受", result.reason)
            return
        self.context.notify(f"计算已登记并进入队列：{result.run_id}")
        self.context.changed()
        self.accept()


def duration(seconds):
    if seconds is None:
        return "—"
    return f"{seconds/31557600:.9g} 年" if seconds >= 31557600 else f"{seconds/86400:.9g} 天"


class TaskCell(QTableWidgetItem):
    """Display localized units but sort times and resource values numerically."""
    def __init__(self, text, numeric=False, value=None):
        super().__init__(str(text))
        if numeric:
            self.key = (value is None, float(value or 0))
        else:
            self.key = tuple(int(v) if i % 2 else v.casefold()
                             for i,v in enumerate(re.split(r"(\d+)",str(text))))

    def __lt__(self, other):
        return self.key < other.key


@contextmanager
def refill(table, *, clear=True):
    # Sorting while setting a row one cell at a time can mix two jobs.
    with QSignalBlocker(table):
        table.setSortingEnabled(False)
        if clear:
            table.setRowCount(0)
        try:
            yield
        finally:
            table.setSortingEnabled(True)


class ComputeManagerPage(QWidget):
    def __init__(self, context, parent: QWidget | None = None):
        super().__init__(parent)
        self.context = context
        self._pause_flags: dict[str, threading.Event] = {}
        self._waiting = {}
        self._build()
        self._live_timer = QTimer(self, interval=15000)
        self._live_timer.timeout.connect(self._sync_clock)
        context.catalogChanged.connect(self.refresh)
        self.refresh()

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        header = QHBoxLayout()
        title = QLabel("计算管理器 · 统一调度与运行治理")
        title.setStyleSheet("font-size:16px; font-weight:600;")
        header.addWidget(title)
        header.addStretch(1)
        self.new_button = QPushButton("新建计算请求…")
        self.refresh_button = QPushButton("刷新")
        self.move_up = QPushButton("上移")
        self.move_down = QPushButton("下移")
        for button, step in ((self.move_up,-1),(self.move_down,1)):
            button.setEnabled(False)
            button.setToolTip("只调整同一引擎中排队任务的先后顺序，不中断当前计算。")
            button.clicked.connect(lambda checked=False, offset=step: self._move_waiting(offset))
            header.addWidget(button)
        header.addWidget(self.new_button)
        header.addWidget(self.refresh_button)
        layout.addLayout(header)
        self.scheduler_label = QLabel("")
        self.scheduler_label.setWordWrap(True)
        self.scheduler_label.setTextFormat(Qt.PlainText)
        self.scheduler_label.setStyleSheet(
            "color:#4a5568; background:#f7fafc; border:1px solid #e2e8f0;"
            "border-radius:4px; padding:4px;")
        layout.addWidget(self.scheduler_label)

        self.schedule = QTableWidget(0, 8)
        self.schedule.setProperty("dataColumns", [1, 3])
        self.schedule.setHorizontalHeaderLabels(["顺序", "研究任务", "进度", "流体", "已接受", "试算至", "完整目标", "原因或下一操作"])
        self.schedule.horizontalHeaderItem(0).setToolTip("各引擎独立编号，▶ 表示运行中，— 表示未排队。点击表头只改变显示顺序。")
        self.schedule.verticalHeader().hide()
        self.schedule.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.schedule.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.schedule.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.schedule.horizontalHeader().setSectionResizeMode(7, QHeaderView.Stretch)
        self.schedule_created_column = add_created_column(self.schedule, 3)
        self.schedule.setMaximumHeight(180)
        self.schedule.setSelectionMode(QAbstractItemView.SingleSelection)
        self.schedule.horizontalHeader().setSortIndicator(0, Qt.AscendingOrder)
        layout.addWidget(self.schedule)
        splitter = QSplitter(Qt.Horizontal)
        self.table = QTableWidget(0, 6)
        self.table.setProperty("dataColumns", [0, 5])
        self.table.setHorizontalHeaderLabels(
            ["运行", "状态", "类别", "来源", "网格", "科学目的"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        for column in (2, 3, 4):
            self.table.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(5, QHeaderView.Stretch)
        self.created_column = add_created_column(self.table, 2)
        self.table.horizontalHeader().setSortIndicator(-1, Qt.AscendingOrder)
        for table in (self.schedule, self.table):
            table.setContextMenuPolicy(Qt.CustomContextMenu)
            table.customContextMenuRequested.connect(lambda pos, t=table: self._menu(t, pos))
        self.schedule.itemSelectionChanged.connect(self._schedule_selected)
        splitter.addWidget(self.table)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setProperty("translateReport", True)
        self.detail.setPlaceholderText("选择运行查看治理信息与依赖关系。")
        self.gem_links=QWidget()
        links=QHBoxLayout(self.gem_links)
        links.setContentsMargins(0,0,0,0)
        for title,key in [('模型修订','model'),('实验输入','experiments'),('查看结果','run')]:
            button=QPushButton(title)
            links.addWidget(button)
            button.clicked.connect(lambda checked=False,k=key:self._open_gem(k))
            if key=='run':
                self.gem_result=button
        self.gem_links.hide()
        right_layout.addWidget(self.gem_links)
        from .snapshot_dialog import snapshots
        self.snapshot_button=QPushButton("场快照…")
        self.snapshot_button.clicked.connect(lambda: snapshots(self,self.selected_run()['id']))
        links.addWidget(self.snapshot_button)
        self.save_current=QPushButton("保存当前场")
        self.save_current.clicked.connect(lambda: snapshots(self,self.selected_run()['id'],now=True))
        self.save_current.hide()
        right_layout.addWidget(self.save_current)
        right_layout.addWidget(self.detail, 1)
        actions = QHBoxLayout()
        self.pause_button = QPushButton("暂停")
        self.resume_button = QPushButton("恢复")
        self.cancel_button = QPushButton("取消任务…")
        self.cancel_button.clicked.connect(self._cancel_paused)
        self.cancel_button.hide()
        self.archive_button = QPushButton("归档")
        self.delete_button = QPushButton("删除计算结果…")
        self.edit_button = QPushButton("修改名称与资源…")
        self.edit_button.clicked.connect(self._edit_pending)
        self.edit_button.hide()
        self.delete_button.clicked.connect(self._delete)
        self.delete_button.setEnabled(False)
        self.graph_button = QPushButton("依赖关系图")
        self.ticket_button = QPushButton("生成调度工单")
        self.execute_button = QPushButton("在沙盒中运行（合成项目）")
        for button in (self.execute_button, self.pause_button, self.resume_button, self.cancel_button,
                       self.edit_button, self.ticket_button):
            actions.addWidget(button)
        right_layout.addLayout(actions)
        results = QHBoxLayout()
        results.addWidget(self.graph_button)
        results.addWidget(self.archive_button)
        results.addStretch(1)
        results.addWidget(self.delete_button)
        right_layout.addLayout(results)
        splitter.addWidget(right)
        splitter.setSizes([700, 420])
        layout.addWidget(splitter, 1)


        self.new_button.clicked.connect(self._new_run)
        self.refresh_button.clicked.connect(self.refresh)
        self.table.itemSelectionChanged.connect(self._show_detail)
        self.pause_button.clicked.connect(self._pause)
        self.resume_button.clicked.connect(self._resume)
        self.archive_button.clicked.connect(self._archive)
        self.execute_button.clicked.connect(self._execute)
        self.graph_button.clicked.connect(self._show_graph)
        self.ticket_button.clicked.connect(self._create_ticket)

    # ------------------------------------------------------------------ data
    def _show_schedule(self, visible=None, submissions=(), *, formal_only=False):
        """Read the same cutoff as the published result catalog. Unassigned slots have no fake runs."""
        self.schedule.hide()
        self.scheduler_label.setToolTip("")
        path = frreact_source_root() / "var/run/ct/active-jobs.json"
        state = json.loads(path.read_bytes()) if path.is_file() else {}
        campaign = state.get("campaign_role") == "verification_geohistory"
        if not campaign:
            if not submissions:
                return
            state = dict(jobs=[], geology=[], running_tasks=0, configured_ranks=0)
        from frreact_core.completion_status import LABELS

        visible = dict(visible or {})
        ct = {r["task"]:r for r in state.get("queued_ct", [])}
        for record in ct.values():
            visible[record["id"]] = record.get("request_id")
        preparations = {}
        for row in submissions:
            ref = json.loads(row["params_json"])["dispatch"]
            if ref["task"] not in state.get("queue", {}) and ref["task"] not in ct:
                update = experiment_queue.status(ref)
                identity = ref["task"] if ref.get("route") == "experiment" else ref["sample"]
                preparations[identity] = (row, update)
                visible[identity] = row["id"]
        phase = state.get("phase_review") or {}
        upcoming = state.get("next")
        successor = state.get("queue", {}).get(upcoming, {})
        if successor.get("kind") in ("geohistory", "ct-experiment"):
            upcoming = successor["sample"]
        waiting = ("等待准备服务", "等待计算槽", "等待前序任务完成")
        if not upcoming:
            upcoming = next((r["title"] for r,u in preparations.values() if u["state"] in waiting), None)
        active = [json.loads(r["params_json"])["request"] for r,u in preparations.values()
                  if u["state"] in ("A0 构建中", "A0 独立冷读回", "正式运行", "阶段冷读回")
                  and json.loads(r["params_json"])["dispatch"].get("route") == "experiment"]
        pending = state.get("pending_dispatch", [])
        dispatch = []
        if pending:
            dispatch.append(f"新登记待接收 {len(pending)} 项")
        if state.get("pause_requested"):
            dispatch.append("已请求暂停" if state["running_tasks"] else "暂停中")
        if state.get("shared_fault"):
            dispatch.append("等待故障判定")
        heading = f"研究队列 · {state['updated_at'][:19].replace('T', ' ')}" if campaign else "实验队列"
        legacy = [j for j in ct.values() if "queues" not in state and j["state"]=="RUNNING"]
        summary = [
            f"{heading}    "
            f"运行 {state['running_tasks'] + len(active) + len(legacy)} 项    "
            f"使用 {state['configured_ranks'] + sum(r['mpi_ranks'] for r in active + legacy)} 个 MPI 进程    "
            f"下一项 {upcoming or '暂无就绪任务'}",
            "    ".join(dispatch),
            state.get("preparation_status"), phase.get("note"),
        ]
        self.scheduler_label.setText("\n".join(line for line in summary if line))
        self.scheduler_label.setToolTip(phase.get("reason") or phase.get("path", ""))
        self.schedule.setRowCount(0)
        benchmarks = state["jobs"]
        if formal_only:
            benchmarks = [j for j in benchmarks if j.get("state") in ("RUNNING","QUEUED","PAUSED")]
        jobs = benchmarks + state['geology'] + list(ct.values())
        jobs.extend(dict(id=k, state="WAIT_INPUT") for k in preparations if not any(j["id"]==k for j in jobs))
        run_ids = {visible.get(job["id"]) for job in jobs} - {None}
        created = {}
        if run_ids:
            placeholders = ",".join("?" for _ in run_ids)
            created = dict(self.context.catalog.query(
                f"SELECT id,created FROM desktop_runs WHERE id IN ({placeholders})", tuple(run_ids)))
        for job in jobs:
            key = job["id"]
            if key in preparations:
                request, update = preparations[key]
                params = json.loads(request["params_json"])
                if params["dispatch"].get("route") == "experiment":
                    stages = params["request"]["stages"]
                    job.update(update.get("job") or {})
                    job.update(id=request["title"], execution=update["state"],
                        target_s=sum(s["duration_s"] for s in stages),
                        reason=update.get("error") or " → ".join(s["fluid"] for s in stages))
                else:
                    job = dict(job, id=request["title"], execution=update["state"], target_s=700*31557600,
                               reason=update.get("error") or f"{key} · A0 独立读回后接续 G → W → N")
            elif job.get("preparation_sha256"):
                from ..core.geo_request import STUDY, last_status
                try:
                    update = last_status(json.loads((STUDY/"specimens"/key/"desktop-spec.json").read_bytes()))
                    if update:
                        job = dict(job,execution=update["state"],reason=update.get("error") or
                                   ("准备请求 · "+update.get("updated_at","")[:19].replace("T"," ")))
                except (ValueError,KeyError,OSError):
                    pass
            if job["state"]=="CANCELLED" or (key in visible and not visible[key] and job["state"]=="COMPLETED"):
                continue
            title = job['sample'] if job.get('kind')=='geohistory' else job['id']
            if visible.get(key) and job.get('kind')=='geohistory':
                source = self.context.catalog.get_run(visible[key])
                if source and source["source"]=="desktop":
                    title = source["title"].rsplit(" · ",2)[0]
            if job.get("kind") == "ct-experiment" and not job.get("reason"):
                ranks = job.get("active_ranks")
                job = dict(job, reason=f"已接受 {job.get('accepted_fluid') or '—'} · "
                           f"试算 {job.get('attempted_fluid') or '—'} · 下次推进 {job.get('next_fluid') or '—'} · "
                           f"实测进程 {ranks if ranks is not None else '未核实'}")
            row = self.schedule.rowCount()
            self.schedule.insertRow(row)
            for column, value in enumerate((
                    job.get('order', '—'), title, job.get('execution') or LABELS[job['state']],
                    job.get('fluid', '—'), duration(job.get('accepted_clock_s')),
                    duration(job.get('attempted_end_s')), duration(job.get('target_s')),
                    job.get('reason') or ('已独立读回' if job['state']=='COMPLETED' else '按登记顺序连续推进'))):
                units = {0:"order",4:"accepted_clock_s",5:"attempted_end_s",6:"target_s"}
                item = TaskCell(value, column in units, job.get(units.get(column)))
                if column == 0:
                    item.setData(Qt.UserRole, visible.get(key))
                item.setToolTip(str(value) + ("\n" + job['recovery'] if job.get('recovery') else ""))
                self.schedule.setItem(row, column, item)
            self.schedule.setItem(row, self.schedule_created_column, CreatedItem(created.get(visible.get(key))))
        self.schedule.show()

    def refresh(self) -> None:
        selected = self.run_ids()
        ct_dispatch.refresh(self.context.catalog)
        try:
            self.scheduler_label.setText(
                "" + self.context.production.campaign_summary_text()
                .splitlines()[0])
            jobs = self.context.catalog.query(
                "SELECT r.name,r.id,d.id FROM runs r LEFT JOIN desktop_runs d ON d.id=r.id "
                "WHERE json_extract(r.meta_json,'$.campaign_role') IN ('software_benchmark','geohistory')")
            visible = {r[0]:r[2] for r in jobs}
            submissions = self.context.catalog.query(
                "SELECT id,title,params_json FROM desktop_runs WHERE source='desktop' AND "
                "(status='QUEUED' OR json_extract(params_json,'$.dispatch.route')='experiment') "
                "AND json_extract(params_json,'$.dispatch.kind')=?", (experiment_queue.KIND,))
            with refill(self.schedule):
                self._show_schedule(visible, submissions, formal_only=formal_history(self.context.catalog))
        except Exception:  # noqa: BLE001
            self.scheduler_label.setText("生产调度状态：不可用")
        from ..core.rm_ht_queue import dashboard as rows
        jobs = rows(self.context.catalog)
        self._waiting = {}
        for r in jobs:
            if r['status']=='QUEUED':
                self._waiting.setdefault(r['solver'],[]).append(r['id'])
        for button in (self.move_up,self.move_down):
            button.setVisible(bool(jobs))
        self._clocks = self._clock_values(jobs)
        if jobs:
            self._update_gems(jobs,self._clocks,initial=True)
        with refill(self.table):
            self._populate()
        self.select_runs(selected)

    def showEvent(self,event):
        super().showEvent(event)
        self._live_timer.start()
        self._sync_clock()

    def hideEvent(self,event):
        self._live_timer.stop()
        super().hideEvent(event)

    def _clock_values(self,jobs):
        from pathlib import Path
        values={}
        for r in jobs:
            root=Path(r['output_dir'])
            state=gem_progress.activity(root,r)
            try:
                receipt_time=(root/'readbacks').stat().st_mtime_ns
            except FileNotFoundError:
                receipt_time=None
            values[r['id']]=(state,r['status'],r['accepted_s'],r['name'],receipt_time)
        return values

    def _sync_clock(self):
        """No submission, reconciliation or array reads on an unchanged clock."""
        if not self.isVisible():
            return
        from ..core.rm_ht_queue import dashboard as rows
        try:
            jobs=rows(self.context.catalog)
            clocks=self._clock_values(jobs)
            if tuple(clocks)!=tuple(self._clocks) or any(clocks[k][1]!=self._clocks[k][1] for k in clocks):
                self.refresh()
                return
            changed={rid for rid in clocks if clocks[rid]!=self._clocks[rid]}
            if not changed:
                return
            self._update_gems(jobs,clocks,changed=changed)
            self._clocks=clocks
            if changed.intersection(self.run_ids()):
                scroll=self.detail.verticalScrollBar()
                pos=scroll.value()
                self._show_detail()
                scroll.setValue(pos)
        except (sqlite3.Error,OSError,ValueError,KeyError) as exc:
            self.scheduler_label.setText("暂时无法核对工单时钟，保留上次记录。"+str(exc))

    def _update_gems(self,jobs,clocks,*,initial=False,changed=()):
        from PySide6.QtGui import QColor
        from ..core.gem_queue import held_by
        hold=held_by(jobs)
        active=[]
        for r in jobs:
            if r['status']=='RUNNING':
                _,trial,note=clocks[r['id']][0]
                active.append(r['name']+(' · '+note if trial and note!='试算中' else ''))
        waiting=sum(r['status']=='QUEUED' for r in jobs)
        self.scheduler_label.setText(f"CT  ·  {'、'.join(active) or '无在算'}  ·  排队 {waiting}")
        if hold:
            self.scheduler_label.setText(f"GEMS3K  ·  共享运行环境故障，请修复后恢复 {hold}  ·  等待 {waiting}")
        self.scheduler_label.setToolTip("打开此页时每 15 秒核对接受和试算时钟。")
        positions={} if initial else {self.schedule.item(i,0).data(Qt.UserRole):i
                                      for i in range(self.schedule.rowCount()) if self.schedule.item(i,0)}
        ranks={key:i for keys in self._waiting.values() for i,key in enumerate(keys,1)}
        parents={r['id']:r for r in jobs}
        with refill(self.schedule,clear=False):
            for i,r in enumerate(jobs):
                rid=r['id']
                if not initial and rid not in changed:
                    continue
                if initial:
                    self.schedule.insertRow(i)
                row=i if initial else positions[rid]
                bath,trial,note=clocks[rid][0]
                target=sum(s["duration_s"] for s in gem_progress.stages(self.context.catalog,rid))
                rank=0 if r['status']=='RUNNING' else ranks.get(rid)
                order='▶' if rank==0 else ('—' if rank is None else str(rank))
                numeric={0:rank,4:r["accepted_s"],5:trial,6:target}
                label=STATUS_STYLE.get(r['status'],(r['status'],))[0]
                dependency=json.loads(r['params_json']).get('dispatch',{}).get('after_success')
                if dependency and r['status']=='QUEUED':
                    parent=parents.get(dependency)
                    note="等待前置任务完成 · "+(parent['name'].split(' · ')[0] if parent else dependency)
                for j,value in enumerate((order,r['name'],label,bath,duration(r['accepted_s']),
                                          duration(trial),duration(target),note)):
                    if not initial and j==0:
                        continue
                    item=TaskCell(str(value),j in numeric,numeric.get(j))
                    item.setToolTip(str(value))
                    if not j:
                        item.setData(Qt.UserRole,rid)
                    self.schedule.setItem(row,j,item)
                if initial:
                    self.schedule.setItem(row,self.schedule_created_column,CreatedItem(r["created"]))
        if initial:
            self.schedule.show()
            if self.schedule.currentRow()<0:
                running={r['id'] for r in jobs if r['status']=='RUNNING'}
                for i in range(self.schedule.rowCount()):
                    cell=self.schedule.item(i,0)
                    if cell and cell.data(Qt.UserRole) in running:
                        self.schedule.scrollToItem(cell,QAbstractItemView.PositionAtCenter)
                        break
        else:
            with refill(self.table,clear=False):
                for i in range(self.table.rowCount()):
                    cell=self.table.item(i,0)
                    if not cell or cell.data(Qt.UserRole) not in changed:
                        continue
                    status=clocks[cell.data(Qt.UserRole)][1]
                    label,color,_=STATUS_STYLE.get(status,(status,"#4a5568",""))
                    item=TaskCell("已排队" if status=="QUEUED" else label)
                    item.setForeground(QColor(color))
                    self.table.setItem(i,1,item)

    def _populate(self):
        path = frreact_source_root() / "var/run/ct/active-jobs.json"
        try:
            registered = json.loads(path.read_bytes()).get("queued_ct", [])
        except (OSError, ValueError):
            registered = []
        rows = tasks(self.context.catalog, registered)
        for row in rows:
            index = self.table.rowCount()
            self.table.insertRow(index)
            item = TaskCell(row["title"] or row["name"])
            item.setData(Qt.UserRole, row["id"])
            self.table.setItem(index, 0, item)
            label, color, _ = STATUS_STYLE.get(str(row["status"]), (str(row["status"]), "#4a5568", ""))
            if row["status"] == "QUEUED" and row["source"] == "desktop":
                meta = json.loads(row["params_json"] or "{}")
                if (meta.get("dispatch") or {}).get("kind") == experiment_queue.KIND:
                    label = experiment_queue.status(meta["dispatch"])["state"]
                elif (meta.get("dispatch") or {}).get("kind") in ("gem-ct","rm-ht"):
                    label = "已排队"
                elif meta.get("dispatch"):
                    label = "已生成工单"
                elif pending.editable(row, meta):
                    project = self.context.catalog.get_project(row["project_id"])
                    if project and project["kind"] == "research":
                        label = "待入队" if experiment_queue.supported(row, meta) else "待生成工单"
            status_item = TaskCell(label)
            from PySide6.QtGui import QColor

            status_item.setForeground(QColor(color))
            self.table.setItem(index, 1, status_item)
            self.table.setItem(index, 2, TaskCell(row["kind"]))
            self.table.setItem(index, 3, TaskCell("导入" if row["source"] == "imported" else "桌面"))
            self.table.setItem(index, 4, TaskCell(row["grid"] or "—"))
            self.table.setItem(index, 5, TaskCell(row["purpose"] or ""))
            self.table.setItem(index, self.created_column, CreatedItem(row["created"]))

    def run_ids(self):
        return [self.table.item(i.row(),0).data(Qt.UserRole)
                for i in self.table.selectionModel().selectedRows() if self.table.item(i.row(),0)]

    def select_runs(self, ids):
        model = self.table.selectionModel()
        with QSignalBlocker(self.schedule):
            self.schedule.clearSelection()
            if len(ids)==1:
                for row in range(self.schedule.rowCount()):
                    cell = self.schedule.item(row,0)
                    if cell and cell.data(Qt.UserRole) in ids:
                        self.schedule.selectRow(row)
                        self.schedule.scrollToItem(cell,QAbstractItemView.PositionAtCenter)
                        break
        with QSignalBlocker(self.table):
            self.table.clearSelection()
            for i in range(self.table.rowCount()):
                item = self.table.item(i,0)
                if item.data(Qt.UserRole) in ids:
                    model.select(self.table.model().index(i,0), QItemSelectionModel.Rows|QItemSelectionModel.Select)
                    if len(ids)==1:
                        self.table.scrollToItem(item)
        self._show_detail()

    def _schedule_selected(self):
        rows = self.schedule.selectionModel().selectedRows()
        if rows:
            key = self.schedule.item(rows[0].row(),0).data(Qt.UserRole)
            self.select_runs([key] if key else [])

    def selected_run(self):
        keys = self.run_ids()
        row = self.context.catalog.get_run(keys[0]) if len(keys)==1 else None
        return dict(row) if row else None

    def _move_waiting(self, offset):
        from ..core.rm_ht_queue import move
        run=self.selected_run()
        if not run:
            return
        try:
            move(self.context.catalog,run['id'],offset,self._waiting.get(run['solver'],()))
            self.schedule.sortItems(0,Qt.AscendingOrder)
        except (OSError,ValueError,sqlite3.Error) as exc:
            QMessageBox.warning(self,"计算管理器",str(exc))
        self.refresh()

    def _menu(self, table, pos):
        index = table.indexAt(pos)
        if not index.isValid():
            return
        if not table.selectionModel().isRowSelected(index.row()):
            table.selectionModel().select(index, QItemSelectionModel.Rows | QItemSelectionModel.ClearAndSelect)
        if table is self.schedule:
            self._schedule_selected()
        keys = self.run_ids()
        if keys:
            menu = QMenu(self)
            for button in (self.move_up,self.move_down):
                if button.isEnabled():
                    menu.addAction(button.text(),button.click)
            if self.ticket_button.isEnabled():
                menu.addAction(self.ticket_button.text(), self._create_ticket)
            if not self.edit_button.isHidden():
                menu.addAction(self.edit_button.text(), self._edit_pending)
            for button, handler in ((self.pause_button,self._pause),(self.resume_button,self._resume),
                                    (self.cancel_button,self._cancel_paused)):
                if not button.isHidden() and button.isEnabled():
                    menu.addAction(button.text(),handler)
            if self.delete_button.isEnabled():
                menu.addAction(self.delete_button.text(), self._delete)
            menu.exec(table.viewport().mapToGlobal(pos))

    def _edit_pending(self):
        run = self.selected_run()
        if not run:
            return
        before = self.context.catalog.run_params(run["id"])["request"]
        dialog = QDialog(self)
        dialog.setWindowTitle("修改名称与资源")
        layout = QVBoxLayout(dialog)
        job = JobSettings()
        job.load(run["title"], before)
        layout.addWidget(job)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.resize(700, dialog.sizeHint().height())
        if dialog.exec() == QDialog.Accepted:
            self._update_request(run["id"], settings=job.values(), expected_input=before)

    def _update_request(self, key, **changes):
        try:
            pending.update(self.context, key, **changes)
        except (ValueError, OSError, KeyError, TypeError, RuntimeError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "未更新请求", str(exc))
            return
        if changes.get("withdraw") and self.context.current_run_id == key:
            self.context.current_run_id = self.context.current_field_set_id = ""
        self.context.changed()
        self.context.notify("已撤销并删除请求" if changes.get("withdraw") else "已更新请求")

    def _cancel_paused(self):
        from ..core.removal import cancel_paused
        keys = self.run_ids()
        if not keys:
            return
        names = "\n".join(f"{self.context.catalog.scalar('SELECT name FROM runs WHERE id=?',(k,))}  [{k}]" for k in keys)
        if QMessageBox.question(self,"取消暂停任务",
                f"{names}\n停止后续调度并保留已有结果、日志和检查点。取消后不能直接恢复。确认取消？",
                QMessageBox.Yes | QMessageBox.No,QMessageBox.No) != QMessageBox.Yes:
            return
        try:
            cancel_paused(self.context.project_service, keys)
        except (ValueError,OSError,KeyError,TypeError,RuntimeError) as exc:
            QMessageBox.warning(self,"取消未完成",str(exc))
            return
        self.context.changed()
        self.context.notify(f"已取消 {len(keys)} 条任务，计算结果保留")

    def _delete(self):
        run = self.selected_run()
        if self._native_action(run, "cancel"):
            return
        if run and run["status"] == "QUEUED" and not self.edit_button.isHidden():
            before = self.context.catalog.run_params(run["id"])["request"]
            if QMessageBox.question(self, "撤销并删除",
                    f"撤销并删除「{run['title']}」[{run['id']}]？\n保留模型、实验设计和输入 JSON。",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes:
                self._update_request(run["id"], withdraw=True, expected_input=before)
            return
        from .remove_dialog import confirm_delete
        confirm_delete(self,self.context,"run",self.run_ids())

    def _open_gem(self,key):
        run=self.selected_run()
        if not run:
            return
        payload={'run_id':run['id']} if key=='run' else {'revision_id':run['model_revision_id']}
        if key=='experiments':
            payload['gem_run_id']=run['id']
        self.context.open_tab(key,payload)

    def _show_detail(self) -> None:
        self.gem_links.hide()
        self.save_current.hide()
        self.detail.clear()
        keys = self.run_ids()
        self.cancel_button.setVisible(bool(keys) and all(
            self.context.catalog.scalar("SELECT status FROM runs WHERE id=? AND source='desktop'",(k,)) == "PAUSED"
            for k in keys))
        self.ticket_button.setEnabled(False)
        self.ticket_button.setText("生成调度工单")
        self.ticket_button.setStyleSheet("")
        self.ticket_button.setToolTip("")
        self.delete_button.setEnabled(bool(keys))
        self.delete_button.setText("删除计算结果…")
        self.pause_button.setText("暂停")
        self.edit_button.hide()
        run = self.selected_run()
        waiting=self._waiting.get(run['solver'],[]) if run else []
        pos=waiting.index(run['id']) if run and run['id'] in waiting else -1
        self.move_up.setEnabled(pos>0)
        self.move_down.setEnabled(0<=pos<len(waiting)-1)
        for action in (self.execute_button, self.pause_button, self.resume_button):
            action.setVisible(bool(run and run["kind"] == "synthetic"))
        self.archive_button.show()
        for action in (self.archive_button,self.graph_button,self.pause_button,self.resume_button,self.execute_button):
            action.setEnabled(bool(run))
        if not run:
            if keys:
                self.detail.setPlainText(f"已选 {len(keys)} 条计算")
            return
        lines = [
            f"运行：{run['title'] or run['name']}",
            f"状态：{run['status']}",
            f"类别：{run['kind']}  来源：{run['source']}",
            f"身份指纹：{run['identity_hash'] or '—'}",
            f"网格：{run['grid'] or '—'}",
            f"数据库：{run['database_id'] or '—'} (SHA {run['database_sha256'][:12] or '—'})",
            f"求解器：{run['solver']}",
            f"父检查点：{run['parent_checkpoint'] or '—'}",
        ]
        params = self.context.catalog.run_params(run["id"]) or {}
        if run["status"] == "CANCELLED":
            for button in (self.pause_button,self.resume_button,self.execute_button,self.archive_button):
                button.hide()
            self.detail.setPlainText("\n".join(lines + ["任务已取消。已有结果可查看或永久删除。"]))
            return
        if (params.get("dispatch") or {}).get("kind") in ("gem-ct","rm-ht"):
            root = Path(run['output_dir'])
            lines.insert(1,f"工单 {run['id']} · 项目 {run['project_id']} · 样品 {run['sample_id']}")
            self.delete_button.setEnabled(run["status"] in FINAL_STATES or run["status"]=="PAUSED")
            self.archive_button.setEnabled(run['status']=='COMPLETED')
            self.pause_button.setVisible(run['status'] in ('QUEUED','RUNNING'))
            self.resume_button.setVisible(run['status'] in ('FAILED','PAUSED','DRAFT','QUEUED'))
            self.resume_button.setText("开始调度" if run['status'] in ('DRAFT','QUEUED') else "恢复")
            # Keep both panes on a single status snapshot across a commit.
            sampled=self._clocks.get(run['id'])
            if sampled and sampled[1:3]==(run['status'],run['accepted_s']):
                bath,trial,note=sampled[0]
            else:
                bath,trial,note=gem_progress.activity(root,run)
            lines.append(f"模型修订 {run['model_revision_id']}")
            try:
                source = root/(run['identity_hash']+'.json')
                from ..core.rm_ht_queue import ct_request as registered
                request=registered(self.context.catalog,run['id'])
                plan=request['plan']
                lines.extend(["模型原生体系 "+plan['model']['system'],str(source)])
                for stage in request['schedule']:
                    point=plan.get('points',{}).get(stage.get('point'),plan)
                    table=point['table']
                    q=stage.get('inlet_flow_m3_s',plan['initial']['boundary']['inlet_flow_m3_s'])
                    digest=table['rm_ht']['identity'] if 'rm_ht' in table else point['template']['binding']['sha256'] if 'point' in stage else plan['model']['system']
                    lines.append(f"{stage['bath']}  ·  {table['T_K']-273.15:g} °C  ·  {table['P_Pa']/1e6:g} MPa  ·  {q:.6g} m³/s  ·  {digest[:16]}")
                self.gem_result.setEnabled(bool(self.context.catalog.field_sets(run['id'])))
                self.save_current.setVisible(run['accepted_s'] is not None)
                self.snapshot_button.setVisible(request['kind']=='history')
                self.gem_links.show()
            except (OSError,ValueError,KeyError,TypeError):
                lines.append("原生工单或模型修订待核对")
            lines.extend([f"已接受 {duration(run['accepted_s'])}  ·  {note}", "MPI 30  ·  PETSc"])
            if trial is not None:
                lines.append(f"{bath} 试算至 {duration(trial)}")
            if run['solver']=='PETSc + MPI + PhreeqcRM HT' and run['accepted_s']:
                from ..core.ct_step_monitor import summary,describe
                from .language import current
                try:
                    stats=summary(root,run['accepted_s'])
                    if stats:
                        lines.append(describe(stats,getattr(current(),'code','en')=='en'))
                except (OSError,ValueError,TypeError,KeyError):
                    pass
            lines.extend(gem_progress.endpoint_lines(self.context.catalog,run,duration))
            lines.extend(["双代恢复入口", str(root/'checkpoints/HEAD.json')])
            if run["error"]:
                lines.append(run["error"])
            self.detail.setPlainText("\n".join(lines))
            return
        self.resume_button.setText("恢复")
        ref = params.get("input")
        project = self.context.catalog.get_project(run["project_id"])
        if pending.editable(run, params) and project and project["kind"] == "research":
            self.edit_button.show()
            if run["kind"] in ("candidate", "diagnostic"):
                self.delete_button.setText("撤销并删除…")
            else:
                self.delete_button.setEnabled(False)
        request = params.get("request") or {}
        if request.get("mpi_ranks"):
            lines.append(f"申请资源  {request['mpi_ranks']} MPI 进程 · {request.get('component_groups', 1)} 组")
        elif request.get("requested_cores"):
            lines.append(f"申请资源  {request['requested_cores']} 核 · 未指定 MPI 进程数")
        if params.get("mpi_ranks"):
            lines.append(f"原生记录  {params['mpi_ranks']} MPI 进程")
        if ref:
            lines.append(f"实验输入  {ref['path']}")
        children = self.context.compute.children(run["id"])
        lines.append(f"子运行：{', '.join(children) if children else '无'}")
        if run["error"]:
            lines.append(f"失败原因：{run['error']}")
        decision = self.context.production.can_dispatch(run["id"])
        dispatch = params.get("dispatch") or {}
        native = dispatch.get("kind") == experiment_queue.KIND or experiment_queue.supported(run, params)
        if native:
            self.archive_button.hide()
            self.ticket_button.setStyleSheet(
                "QPushButton:enabled { color:white; background:#2169a9; border-radius:3px; padding:5px 14px; }"
                "QPushButton:hover:enabled { background:#175184; }")
        if dispatch.get("kind") == experiment_queue.KIND:
            update = experiment_queue.status(dispatch)
            lines[1] = "状态：" + update["state"]
            lines += ["样品来源  " + dispatch["sample"], "排队凭据  " + dispatch["key"],
                      "调度标识  " + dispatch["task"]]
            if update.get("error"):
                lines.append(update["error"])
            if update.get("job"):
                job = update["job"]
                lines.append(f"已接受 {duration(job.get('accepted_clock_s'))}    "
                             f"试算至 {duration(job.get('attempted_end_s'))}")
                if job.get("fluid"):
                    lines.append(f"流体  {job['fluid']}")
                if job.get("accepted_fluid") and job["accepted_fluid"] != job.get("fluid"):
                    lines.append(f"上次接受流体  {job['accepted_fluid']}")
            for action in (self.archive_button, self.delete_button, self.pause_button, self.resume_button,
                           self.execute_button):
                action.setEnabled(False)
            self.ticket_button.setText("重新提交" if update["state"] == "提交失败" else "已提交")
            self.ticket_button.setEnabled(update["state"] == "提交失败")
            self.ticket_button.setToolTip(update["state"])
            if dispatch.get("route") == "experiment":
                state = update["state"]
                self.ticket_button.setEnabled(False)
                self.ticket_button.setText("提交失败" if state == "提交失败" else "已提交")
                pausable = state in ("等待计算槽", "正式运行", "阶段冷读回", "A0 构建中", "A0 独立冷读回", "A0 已验")
                resumable = state in ("维护暂停", "服务中断", "故障暂停", "提交失败")
                self.pause_button.setVisible(pausable)
                self.pause_button.setEnabled(pausable)
                self.resume_button.setVisible(resumable)
                self.resume_button.setEnabled(resumable)
                self.delete_button.setEnabled((run["status"] in FINAL_STATES or run["status"]=="PAUSED") and
                                              state in ("全历史完成","故障暂停","提交失败","维护暂停","服务中断"))
            elif params.get("live"):
                self.cancel_button.hide()
                try:
                    state, actions = native_control.inspect(self.context.catalog,run["id"])
                except (OSError,KeyError,ValueError) as exc:
                    lines.append(str(exc))
                else:
                    if actions or state.startswith("已请求暂停"):
                        lines[1] = "状态：" + state
                        self.pause_button.setVisible("pause" in actions or not actions)
                        self.pause_button.setEnabled("pause" in actions)
                        self.pause_button.setText("暂停…" if actions else "等待接受点")
                        self.resume_button.setVisible("resume" in actions)
                        self.resume_button.setEnabled("resume" in actions)
                        self.delete_button.setText("撤销并移除…" if "cancel" in actions else "删除计算结果…")
                        self.delete_button.setEnabled("cancel" in actions)
                    elif state=="COMPLETED":
                        self.delete_button.setEnabled(run["status"]=="COMPLETED")
        elif native:
            lines[1] = "状态：待入队"
            self.ticket_button.setText("加入计算队列")
            self.ticket_button.setEnabled(decision.allowed or decision.waiting)
            self.ticket_button.setToolTip("核对实验输入" if self.ticket_button.isEnabled() else decision.reason)
            if decision.waiting:
                lines.append("资源占用中，可先排队")
            elif not decision.allowed:
                lines.append(decision.reason)
        else:
            if decision.waiting:
                lines.append(decision.reason)
            self.ticket_button.setEnabled(decision.allowed)
            self.ticket_button.setToolTip("生成人工调度工单" if decision.allowed else decision.reason)
        if decision.existing_identity_ticket:
            lines.append("已有同身份工单：" + decision.existing_identity_ticket)
        if dispatch and dispatch.get("kind") != experiment_queue.KIND:
            lines.append(f"已生成工单：{dispatch.get('ticket')}")
            lines.append(f"工单编号：{dispatch.get('ticket_id')}")
        if native:
            model = request["spec"]
            boundary = model.get("boundary") or {}
            lines += ["", "实验条件"]
            for step in model["stages"]:
                years = step.get("duration_s", 0) / 31557600
                lines.append(f"  {step['fluid']}    {years:g} 年    {step.get('temperature_C', '—')} °C")
            if model.get("pressure_Pa"):
                lines.append(f"  绝对压力  {model['pressure_Pa']/1e6:g} MPa")
            if boundary.get("inlet") and boundary.get("outlet"):
                lines.append(f"  流向  {boundary['inlet']} → {boundary['outlet']}")
            for name, field, unit in (("Darcy 通量","darcy_m_s","m/s"), ("流量","inlet_flow_m3_s","m³/s")):
                if boundary.get(field) is not None:
                    lines.append(f"  {name}  {boundary[field]:.8g} {unit}")
        elif request:
            lines += ["", "登记的科学条件："]
            lines.append(f"  阶段：{' → '.join(str(s.get('fluid')) for s in request.get('stages') or [])}")
            lines.append(f"  边界：{request.get('boundary')}")
            lines.append(f"  温度：{request.get('temperature_C')}")
        self.detail.setPlainText("\n".join(lines))

    # ---------------------------------------------------------------- actions
    def _new_run(self) -> None:
        dialog = NewRunDialog(self.context, self)
        if dialog.exec() == QDialog.Accepted:
            self.refresh()

    def _native_action(self, run, action):
        if not run:
            return False
        params=self.context.catalog.run_params(run["id"]) or {}
        if (params.get('dispatch') or {}).get('kind') in ('gem-ct','rm-ht'):
            if action == "cancel":
                return False
            from ..core import gem_queue, rm_ht_queue
            try:
                (rm_ht_queue if params['dispatch']['kind']=='rm-ht' else gem_queue).control(self.context.catalog,run['id'],action,source='desktop')
            except (ValueError,OSError) as exc:
                QMessageBox.warning(self,"计算管理器",str(exc))
            self.refresh()
            return True
        general = (params.get("dispatch") or {}).get("route") == "experiment"
        if (params.get("dispatch") or {}).get("kind")!=experiment_queue.KIND or not (general or params.get("live")):
            return False
        if action=="cancel" and (general or run["status"]=="COMPLETED"):
            return False
        title,description={
            "pause": ("暂停计算", "暂停本任务。进行中的计算将在安全保存后暂停。" if general else
                      "在下一接受点保存并暂停队列。当前试算将继续至接受点。"),
            "resume": ("恢复计算","从已接受状态继续本任务。"),
            "cancel": ("撤销并移除","终止后续调度并从列表移除该计算。保留模型、输入、已接受状态和原始收据。"),
        }[action]
        if QMessageBox.question(self,title,f"{run['title']}\n{description}",
                QMessageBox.Yes | QMessageBox.No,QMessageBox.No)==QMessageBox.Yes:
            try:
                if general:
                    ct_dispatch.control(params, action)
                else:
                    native_control.control(self.context.catalog,run["id"],action)
            except (OSError,ValueError,KeyError) as exc:
                QMessageBox.warning(self,title,str(exc))
            self.context.changed()
            self.refresh()
        return True

    def _pause(self) -> None:
        run = self.selected_run()
        if not run or self._native_action(run,"pause"):
            return
        flag = self._pause_flags.get(run["id"])
        if flag is not None:
            flag.set()
            self.context.notify("已请求暂停：将在当前子步结束后保存检查点")
        else:
            self.context.notify("该运行不是桌面沙盒任务；导入运行不可暂停")

    def _resume(self) -> None:
        run = self.selected_run()
        if not run or self._native_action(run,"resume"):
            return
        flag = self._pause_flags.get(run["id"])
        if flag is not None:
            flag.clear()
        params = self.context.catalog.run_params(run["id"])
        request = (params or {}).get("request")
        if not request:
            self.context.notify("缺少请求配置，无法恢复")
            return
        self._launch(run["id"], request, resume=True)

    def _create_ticket(self) -> None:
        run = self.selected_run()
        if not run:
            return
        params = self.context.catalog.run_params(run["id"]) or {}
        if experiment_queue.supported(run, params) or (params.get("dispatch") or {}).get("kind") == experiment_queue.KIND:
            from .queue_dialog import join
            join(self, run)
            return
        note = ""
        decision = self.context.production.create_ticket(run["id"], note=note)
        if not decision.allowed:
            text = decision.reason
            if decision.existing_identity_ticket:
                text += "\n\n已有工单：" + decision.existing_identity_ticket
            QMessageBox.warning(self, "无法生成调度工单", text)
            return
        QMessageBox.information(
            self, "调度工单已生成",
            f"工单：{decision.ticket_path}\n状态：待调度")
        self.context.changed()
        self._show_detail()

    def _archive(self) -> None:
        run = self.selected_run()
        if not run:
            return
        self.context.compute.transition(run["id"], RunStatus.ARCHIVED, "从计算管理器归档")
        self.context.changed()

    def _execute(self) -> None:
        run = self.selected_run()
        if not run:
            return
        project = self.context.catalog.get_project(run["project_id"])
        if not project or project["kind"] not in ("synthetic", "sandbox"):
            self.context.notify("仅合成/沙盒项目允许在桌面端执行演示求解器")
            return
        params = self.context.catalog.run_params(run["id"])
        request = (params or {}).get("request")
        if not request:
            return
        self._launch(run["id"], request)

    def _show_graph(self) -> None:
        run = self.selected_run()
        if not run:
            return
        lines: list[str] = []

        def label(run_id: str) -> str:
            row = self.context.catalog.get_run(run_id)
            if not row:
                return f"{run_id}（未登记）"
            return f"{row['title'] or row['name']} [{row['status']}]"

        def walk_up(run_id: str, depth: int, seen: set[str]) -> None:
            if run_id in seen or depth > 6:
                return
            seen.add(run_id)
            row = self.context.catalog.get_run(run_id)
            parent = ""
            if row:
                parent = row["parent_run_id"] or row["parent_checkpoint"] or ""
            lines.append("  " * depth + "← " + label(run_id))
            if parent:
                walk_up(str(parent), depth + 1, seen)

        def walk_down(run_id: str, depth: int, seen: set[str]) -> None:
            if run_id in seen or depth > 6:
                return
            seen.add(run_id)
            lines.append("  " * depth + "→ " + label(run_id))
            for child in self.context.compute.children(run_id):
                walk_down(child, depth + 1, seen)

        lines.append("选中运行：")
        walk_up(run["id"], 1, set())
        lines.append("")
        lines.append("下游运行（父/检查点指向本运行）：")
        walk_down(run["id"], 1, set())
        checkpoints = self.context.catalog.checkpoints(run["id"])
        lines.append("")
        lines.append(f"检查点（{len(checkpoints)}）：")
        for checkpoint in checkpoints:
            lines.append(f"  · {checkpoint['name']} · {checkpoint['kind']}"
                         f"{' · ' + checkpoint['path'] if checkpoint['path'] else ''}")
        dialog = QDialog(self)
        dialog.setWindowTitle("运行依赖关系")
        dialog.resize(760, 520)
        layout = QVBoxLayout(dialog)
        text = QPlainTextEdit()
        text.setReadOnly(True)
        text.setPlainText("\n".join(lines))
        layout.addWidget(text)
        close = QDialogButtonBox(QDialogButtonBox.Close)
        close.rejected.connect(dialog.reject)
        layout.addWidget(close)
        dialog.exec()

    def _launch(self, run_id: str, request: dict, resume: bool = False) -> None:
        project = self.context.catalog.get_project(str(request.get("project_id")
                                                       or self.context.current_project_id))
        if not project:
            return
        project_dir = project["store_path"]
        payload = {
            "project_id": request.get("project_id"), "title": request.get("title"),
            "grid": request.get("grid"), "stages": request.get("stages"),
            "scenario_id": request.get("scenario_id"),
        }
        flag = self._pause_flags.setdefault(run_id, threading.Event())
        flag.clear()

        def work(progress, cancelled):
            from ..core.sandbox import execute_synthetic_run

            status = self.context.catalog.get_run(run_id)["status"]
            if status in ("QUEUED", "PAUSED", "FAILED", "DRAFT", "PREFLIGHT"):
                self.context.compute.transition(run_id, "RUNNING")
            return execute_synthetic_run(
                self.context.catalog, run_id, payload, project_dir,
                progress=lambda message, fraction: progress(int(fraction * 100), message),
                pause_requested=flag.is_set, cancelled=cancelled)

        tasks = getattr(self.window(), "tasks", None)
        if tasks is not None:
            tasks.run(("恢复" if resume else "运行") + f" 沙盒计算 {run_id[-8:]}", work,
                      detail=f"运行 {run_id}")
