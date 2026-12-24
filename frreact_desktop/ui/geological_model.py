"""Read-only tables for a registered sample and the particular A0 used in its plan."""
import json

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QHeaderView, QPlainTextEdit,
                               QTabWidget, QTableWidget, QTableWidgetItem)

from ..core.geological_model import registered_model,registration_view
from .registered_design import stages


def display(value):
    if value is None or value == "":
        return "—"
    if isinstance(value, float):
        return f"{value:.10g}"
    if isinstance(value, bool):
        return "是" if value else "否"
    return str(value)


class GeologicalModel(QTabWidget):
    def reset(self):
        while self.count():
            child = self.widget(0)
            self.removeTab(0)
            child.deleteLater()

    def add_table(self, title, headers, rows):
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.verticalHeader().hide()
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setAlternatingRowColors(True)
        for i, row in enumerate(rows):
            table.insertRow(i)
            for j, value in enumerate(row):
                item = QTableWidgetItem(display(value))
                item.setToolTip(str(value))
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                table.setItem(i, j, item)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        table.horizontalHeader().setStretchLastSection(True)
        self.addTab(table, title)
        return table

    def load(self, spec, run, database):
        if "a0" not in spec:
            try:
                spec = registration_view(spec, run)
            except (TypeError, ValueError, KeyError):
                # No joinable companion registration: let the registered-model
                # check report its canonical mismatch for the raw revision.
                params, a0, model = registered_model(spec, run)
                raise
        params, a0, model = registered_model(spec, run)
        plan, live = params["physical_plan"], params["live"]
        grid, config = model["grid"], model["config"]
        mapping = live["label_mapping"]
        classes = config["classes"]
        kinds = {"existing_pore":"孔隙", "complete_removal":"完全去充填",
                 "partial_removal":"部分去充填", "retained_rock":"保留"}
        materials, fractions = [], []
        for label, key in sorted(mapping["source_to_model"].items(), key=lambda pair:int(pair[0])):
            row = classes[key]
            mat = row["material"]
            phi = row["phi"] + (1-row["phi"]) * mat["removed_fraction"]
            materials.append((label, key, mat["name"], mapping["native_counts"][label],
                              kinds.get(mat["initial_state"],mat["initial_state"]), row["phi"],
                              mat["removed_fraction"], phi, row["K_m2"], mat["accessible"],
                              mat.get("permeability_exponent")))
            for phase, fraction in row["solid_volume_fractions"].items():
                fractions.append((label, mat["name"], phase, fraction))
        self.add_table("CT 与材料类别", ["CT 区", "材料号", "材料", "体素数", "处理", "原孔隙率",
                       "去充填比例", "赋值孔隙率", "K (m²)", "化学可达", "反馈指数"], materials)
        self.add_table("固体组成", ["CT 区","材料","矿物","固体体积分数"],fractions)
        stock = []
        laws = config["class_model"]
        for phase in spec["phases"]:
            m = a0["minerals"][phase]
            zones = laws["precipitation"].get(phase,{})
            stock.append((phase, model["aliases"].get(phase,phase), m["initial_mol"],m["final_mol"],
                          m["allowed_native_sites"], "、".join(zones), phase in laws["capacity_limited_precipitation"],
                          grid["phase_molar_volume_cm3_mol"][phase]))
        self.add_table("矿相与库存", ["矿相","数据库名称","赋值 (mol)","A0 (mol)","允许位点",
                       "沉淀材料号","限域","摩尔体积 (cm³/mol)"],stock)
        self.add_table("流体与温度历史", ["阶段","配方","历时","累计端点","本段已接受","温度 / 压力","进度"],
                       stages(plan,live,spec))
        fluids = spec["fluids"]
        cols = [fluids[k] for k in "GWN"]
        rows = [[key]+[v.get(key) for v in cols] for key in ("pH","pH_reference_C","solution_units","source_row")]
        for key in sorted(set().union(*(v["analytical_component_totals"] for v in cols))):
            rows.append([key]+[v["analytical_component_totals"].get(key) for v in cols])
        self.add_table("配方组成", ["参数 / 组分"]+[v["id"] for v in cols],rows)
        shape = lambda v: " × ".join(map(str, v[::-1]))
        data = [("样品",spec["sample"]),("孔段",spec["interval"]),("岩性",spec["lithology"]),
                ("观察节点",spec["observation_stage"]),("CT 网格 XYZ",shape(grid["native_coordinates"]["shape_zyx"])),
                ("计算网格 XYZ",shape(grid["shape_zyx"])),("流向","+"+live["axis"]),
                ("Darcy 通量 (m/s)",live["darcy_m_s"]),("流量 (m³/s)",live["flow_m3_s"]),
                ("入口面积 (m²)",live["area_m2"]),("初始移动水 (m³)",live["initial_mobile_m3"]),
                ("初始界面水 (m³)",live["initial_film_m3"]),("温度 (°C)",a0["temperature_C"]),
                ("绝对压力 (Pa)",a0["pressure_Pa"]),("数据库",database),("数据库 SHA-256",run["database_sha256"]),
                ("初态",live["a0"])]
        self.add_table("网格与边界",["参数","值"],data)
        solver = [("后端", live["backend"]+" + PhreeqcRM"),("输运",live["transport"]),
                  ("MPI 进程",live["mpi_ranks"]),("分组",live["component_groups"]),
                  ("界面水消元",live["condense_films"]),("耦合方式",plan.get("coupling_strategy"))]
        for key, values in [(k,plan.get(k,{})) for k in ("clock","transport_policy","step_control",
                            "step_change_limits","temporal_error_limits")] + [("反馈",config["feedback"]),
                            ("储水",config["feedback"]["water_storage"]),("水力",config["hydraulics"])]:
            for name, value in values.items():
                if not isinstance(value,(list,dict)):
                    solver.append((key+" · "+name,value))
        self.add_table("求解与反馈",["参数","值"],solver)
        raw = QPlainTextEdit()
        raw.setReadOnly(True)
        raw.setPlainText(json.dumps(dict(registration=spec,plan=plan,model=model,A0=a0),
                                    ensure_ascii=False,indent=2))
        self.addTab(raw,"原生参数")
