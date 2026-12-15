"""Operator checks on the teaching copy only. No scheduling or approval writes."""
import json
from pathlib import Path

from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QLabel, QPlainTextEdit, QVBoxLayout)


def prepare(home, request):
    # Work on a deep copy. The dialog never edits the source project.
    dialog = QDialog()
    dialog.setWindowTitle("FRReact · 教学输入副本")
    layout = QVBoxLayout(dialog)
    layout.addWidget(QLabel("修改合成 A 阶段温度（°C），检查下方输入，再保存草稿。"))
    temperature = QDoubleSpinBox()
    temperature.setRange(10, 90)
    temperature.setValue(request["stages"][0]["temperature_C"])
    layout.addWidget(temperature)
    text = QPlainTextEdit()
    text.setReadOnly(True)
    layout.addWidget(text)
    buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)

    def preview():
        draft = json.loads(json.dumps(request))
        draft["stages"][0]["temperature_C"] = temperature.value()
        text.setPlainText(json.dumps(draft, ensure_ascii=False, indent=2))
        buttons.button(QDialogButtonBox.Save).setEnabled(draft != request)

    temperature.valueChanged.connect(preview)
    preview()
    dialog.resize(530, 510)
    if dialog.exec() != QDialog.Accepted:
        return None
    path = home/"synthetic-input.json"
    path.write_text(text.toPlainText()+"\n", encoding="utf-8")
    return json.loads(path.read_bytes())


def results(catalog, home):
    """Integrate the actual VTI porosity over physical cell volumes."""
    import numpy as np
    import pyvista as pv

    run = catalog.get_run("qa-synthetic")
    if not run or run["kind"] != "synthetic" or run["status"] != "COMPLETED":
        raise ValueError("Complete QA Sandbox in the teaching catalog first")
    rows = []
    for field in sorted(catalog.field_sets(run["id"]), key=lambda r: r["time_s"]):
        path = Path(field["path"]).resolve()
        if path.suffix != ".vti":
            continue
        if not path.is_relative_to(home.resolve()):
            raise ValueError("Result outside the teaching copy")
        grid = pv.read(path)
        pressure, phi = (np.asarray(grid.cell_data[k]) for k in ("pressure_Pa", "porosity"))
        if (grid.n_cells != 512 or not np.isfinite(pressure).all() or
                not np.all((phi >= 0) & (phi <= 1)) or min(grid.spacing) <= 0):
            raise ValueError("Invalid synthetic fields")
        rows.append(dict(stage=field["stage"], pressure_min_Pa=float(pressure.min()),
                         pressure_max_Pa=float(pressure.max()),
                         pore_volume_m3=float(phi.sum(dtype=float)*np.prod(grid.spacing))))
    if [row["stage"] for row in rows] != ["A","B"]:
        raise ValueError("Missing A/B fields")
    return rows
