"""Non-mutating GEMS grid comparison in the current model editor."""
from copy import deepcopy

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Slot
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QDialogButtonBox,
                               QHBoxLayout, QHeaderView, QLabel, QMessageBox,
                               QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)


class _Result(QObject):
    done = Signal(object)


class _Compare(QRunnable):
    def __init__(self, spec, ratio):
        super().__init__()
        self.spec = spec
        self.ratio = ratio
        self.result = _Result()

    def run(self):
        try:
            from ..tools.model_decisions import validate_document
            checked = validate_document(self.spec, refine_by=self.ratio)
            result = checked.get("grid_review")
            if not result:
                result = "；".join(checked["panel_errors"]) or checked["queue_error"] or "请先检查 CT 模型。"
        except Exception as exc:
            result = str(exc)
        self.result.done.emit(result)


class GridReview(QDialog):
    def __init__(self, spec, parent=None):
        super().__init__(parent)
        self.setWindowTitle("网格加密预检")
        self.resize(760, 565)
        self.spec = deepcopy(spec)
        self.report = None
        self.worker = None
        layout = QVBoxLayout(self)
        grid = ((spec.get("gem_ct") or {}).get("physical") or {}).get("grid") or {}
        factor = grid.get("factor")
        bar = QHBoxLayout()
        bar.addWidget(QLabel("各方向加密倍率"))
        self.ratio = QComboBox()
        if type(factor) is int:
            for r in range(2, factor // 3 + 1):
                if not factor % r:
                    self.ratio.addItem(f"{r} 倍 · 每格每轴 {factor//r} 个体素", r)
        bar.addWidget(self.ratio)
        self.compare = QPushButton("核对投影")
        self.compare.clicked.connect(self.start)
        bar.addWidget(self.compare)
        bar.addStretch(1)
        layout.addLayout(bar)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["输入量", "当前网格", "加密网格", "相对变化", "变化原格数"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        layout.addWidget(self.table)
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        layout.addWidget(self.detail)
        layout.addWidget(QLabel("仅比较原始标签与初始分配。不会修改模型、提交工单或求解化学与压力。"))
        close = QDialogButtonBox(QDialogButtonBox.Close)
        close.button(QDialogButtonBox.Close).setText("关闭")
        close.rejected.connect(self.reject)
        layout.addWidget(close)
        self.ratio.currentIndexChanged.connect(self.reset)
        self.reset()

    def reset(self):
        self.report = None
        self.table.setRowCount(0)
        self.detail.clear()
        self.compare.setEnabled(self.ratio.count() > 0)
        self.status.setText("从原始 CT 标签独立重建两档网格，再逐格核对库存和孔容。"
                            if self.ratio.count() else "没有可整分的加密倍率。每格每轴至少需要 3 个原始体素。")

    def start(self):
        if self.worker is not None or self.ratio.currentData() is None:
            return
        self.reset()
        self.ratio.setEnabled(False)
        self.compare.setEnabled(False)
        self.status.setText("正在核对 CT 标签、矿物库存、孔容、膜水与孔喉位置…")
        self.worker = _Compare(self.spec, self.ratio.currentData())
        self.worker.result.done.connect(self.show_result)
        QThreadPool.globalInstance().start(self.worker)

    @Slot(object)
    def show_result(self, result):
        self.worker = None
        self.ratio.setEnabled(True)
        self.compare.setEnabled(True)
        if isinstance(result, str):
            self.status.setText("预检未通过。请检查模型与 CT 来源。")
            self.detail.setText(result)
            return
        self.report = result
        a, b = result["original"], result["refined"]
        shape = lambda x: " × ".join(map(str, x["shape_zyx"]))
        message = ("膜水或孔喉分配已变化，需单独对照。" if result["needs_review"]
                   else "未发现所核对的膜水或孔喉分配差异。")
        self.status.setText(f"{shape(a)} → {shape(b)}。逐格孔容与矿物总量一致。{message}")
        for key, title in (("mobile_cells","移动格数"),("film_cells","膜格数"),
                           ("projected_pore_m3","投影孔容 m³"),("wall_area_m2","格内壁面积 m²"),
                           ("wet_area_m2","有效湿面积 m²"),("film_m3","膜水 m³"),
                           ("exchange_m3_s","交换系数 m³/s"),("throat_m3","孔喉 m³"),
                           ("selected_body_m3","选中孔体 m³")):
            i = self.table.rowCount()
            self.table.insertRow(i)
            count = result["parent_differences"].get(key, {}).get("changed_parents", "—")
            change = f"{(b[key] / a[key] - 1):+.2%}" if a[key] else "—"
            if a[key] and abs(b[key] / a[key] - 1) <= 1.e-13:
                change = "0.00%"
            for j, value in enumerate((title, a[key], b[key], change, count)):
                text = f"{value:.8g}" if isinstance(value, float) else str(value)
                self.table.setItem(i, j, QTableWidgetItem(text))
        ports = result["native_half_faces"]
        pair = result["paired_support"]
        self.detail.setText(f"膜水标签 {result['film_label']} 对应槽位 {result['film_slot']}。"
                            f"原生孔喉半面共用 {ports['shared']}，移出 {ports['lost']}，新增 {ports['added']}。"
                            f"\n限于两档都可用且接触壁面的区域，{pair['children']} 个细格同时具备孔喉和孔体。"
                            f"等量分配上限合计 {pair['equal_placement_m3']:.5g} m³。"
                            "该上限仅用于配对检查。")


def open_review(page):
    try:
        dialog = GridReview(page._collect_spec(), page)
        dialog.exec()
        dialog.deleteLater()
    except (ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
        QMessageBox.warning(page, "无法核对网格", str(exc))
