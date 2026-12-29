"""Isosurfaces of the displayed field, in its original physical units."""
from __future__ import annotations

from html import escape
import math
import re

import numpy as np
from PySide6.QtCore import Qt, QSignalBlocker, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QTextDocument
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLabel, QLineEdit, QSpinBox, QWidget


def _number(value):
    short = f"{value:.12g}"
    return short if float(short) == value else repr(float(value))


def _levels(text, bounds, count):
    """Return distinct interior levels. Never silently replace invalid user input."""
    lo, hi = bounds
    if count:
        values = np.linspace(lo, hi, count + 2)[1:-1]
    else:
        try:
            values = [float(v) for v in re.split(r"[,，;；\s]+", text.strip())]
        except ValueError:
            values = []
        if not 1 <= len(values) <= 8 or not all(map(math.isfinite, values)):
            raise ValueError("请输入一至八个有限原值，用逗号或空格分隔。")
    if not all(lo < v < hi for v in values):
        raise ValueError("等值须在原始范围内，且不能等于端点。")
    return sorted(set(map(float, values)))


def _requested_levels(page, selected, text, count):
    scale = page._scale
    bounds = scale.original
    if not bounds:
        raise ValueError("没有有限值，无法绘制等值面。")
    if min(page._array_data.shape) < 2:
        raise ValueError("三轴各需至少两个采样点，请改用剖切。")
    if scale.constant and bounds[0] != bounds[1]:
        raise ValueError("对数色标无法分辨该范围，请改用线性或减最小值。")
    if scale.constant:
        raise ValueError(f"显示网格为恒定值 {_number(bounds[0])}，没有内部界面。")
    return [selected] if selected is not None else _levels(text, bounds, count)


class IsosurfaceControls(QWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("原始等值"))
        self.edit = QLineEdit()
        self.edit.setMinimumWidth(124)
        self.edit.setMaxLength(300)
        self.edit.setToolTip("输入一至八个原值，逗号或空格分隔，回车应用。按原值线性插值，对数色标仅保留正值。")
        row.addWidget(self.edit, 1)
        self.mode = QComboBox()
        self.mode.addItem("自动等距", "auto")
        self.mode.addItem("自定原值", "custom")
        row.addWidget(self.mode)
        self.count = QSpinBox()
        self.count.setRange(1, 8)
        self.count.setToolTip("在显示网格的原始范围内等距取值，选择等值面数量。")
        row.addWidget(self.count)
        self.refine = QCheckBox("细化曲面")
        self.refine.setToolTip("沿三轴加密一倍，按三线性插值绘制曲面。仅用于显示，保留原始样点和无效区。")
        self.refine.setChecked(True)
        row.addWidget(self.refine)
        self.caption = QLabel()
        self.caption.setWordWrap(True)
        self.caption.setTextFormat(Qt.RichText)
        self.caption.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.caption.setStyleSheet("color:#25384e; background:#eef4fa; padding:4px;")
        self.caption.hide()
        self.actors = {}
        self._field = None
        self.mode.currentIndexChanged.connect(self.changed)
        self.count.valueChanged.connect(self.changed)
        self.refine.toggled.connect(self.changed)
        self.edit.textEdited.connect(self._manual)
        self.edit.editingFinished.connect(self.changed)

    def _manual(self):
        with QSignalBlocker(self.mode):
            self.mode.setCurrentIndex(1)
        self.count.hide()

    def clear_scene(self):
        self.actors.clear()
        self.caption.clear()
        self.caption.hide()
        self.setEnabled(False)

    @staticmethod
    def _identity(page):
        key = page.variable_combo.currentData()
        return key, page.component_combo.currentData(), getattr(page, "_units", {}).get(key, "")

    def settings(self, page):
        if self._field != self._identity(page):
            return {}
        return {"count": self.count.value(), "mode": self.mode.currentData(),
                "refine": self.refine.isChecked(),
                "values": self.edit.text() if self.mode.currentData() == "custom" else ""}

    def restore(self, page, settings):
        self._field = self._identity(page)
        with QSignalBlocker(self.mode), QSignalBlocker(self.count), QSignalBlocker(self.refine):
            self.refine.setChecked(settings.get("refine", True))
            self.mode.setCurrentIndex(int(settings.get("mode") == "custom"))
            self.count.setValue(int(settings.get("count", 1)))
            self.edit.setText(settings.get("values", ""))

    @staticmethod
    def boundary_class(page, selected):
        # A class ID has no meaningful numeric interpolation with other IDs.
        default = next((v for v in page._classes if v != 0), page._classes[0])
        with QSignalBlocker(page.class_combo):
            page.class_combo.setItemText(0, f"自动类别 · {_number(default)}")
        return default if selected is None else selected

    def render(self, page, transfer, selected):
        self.actors.clear()
        key, component, unit = self._identity(page)
        if self._field != (key, component, unit):
            self.restore(page, {})
        self.setVisible(selected is None)
        auto = self.mode.currentData() == "auto"
        self.count.setVisible(auto)
        self.setEnabled(True)
        if auto:
            self.edit.clear()
        page.probe.clear()
        scale = page._scale
        self.label = " · ".join(str(s) for s in (key, component) if s)
        self.unit = unit
        title = page.variable_combo.currentData(Qt.UserRole + 64) or ""
        title = title.removesuffix(" · 派生").removesuffix(f" [{unit}]")
        name = f"{title} · {self.label}" if title and title != key else self.label
        parts = [f"<b>{escape(name)}</b>" + (f" [{escape(unit)}]" if unit else "")]
        bounds = scale.original
        if bounds and selected is None:
            scope = "原始正值范围" if scale.log else "原始范围"
            parts.append(scope + " " + " … ".join(map(_number, bounds)))
        if page._display_stride > 1:
            parts.append(f"显示降采样 ×{page._display_stride}")
        try:
            levels = _requested_levels(page, selected, self.edit.text(), self.count.value() if auto else 0)
        except ValueError as error:
            parts.append(escape(str(error)))
        else:
            if selected is None and auto:
                self.edit.setText(", ".join(map(_number, levels)))
                self.edit.setCursorPosition(0)
            parts.append("类别边界" if selected is not None else "等值面")
            refine = selected is None and self.refine.isChecked()
            if refine:
                parts.append("三线性插值 ×2")
            contour = _contour(page, selected, refine)
            for value in levels:
                if value == 0. and page.opacity.zero_transparent.isChecked():
                    parts.append(_number(value) + "（零值区域透明）")
                    continue
                position = .5 if selected is not None else (value - bounds[0]) / (bounds[1] - bounds[0])
                color = value if selected is not None else position
                if scale.log:
                    low, high = scale.limits
                    color = (math.log10(value) - low) / (high - low)
                contour.SetValue(0, position)
                contour.Update()
                # Reusing the contour filter must not overwrite earlier levels.
                surface = page._vtk.vtkPolyData()
                surface.ShallowCopy(contour.GetOutput())
                page._surface_colors(surface, transfer, selected, color)
                label = _number(value)
                if not surface.GetNumberOfCells():
                    parts.append(label + "（有效网格内无交面）")
                elif not _visible_faces(surface):
                    parts.append(label + "（当前不透明度为零）")
                else:
                    self._add_actor(page, surface, value)
                    rgb = QColor.fromRgbF(*transfer.GetColor(color)).name()
                    parts.append(f'<span style="color:{rgb}">■</span>&nbsp;{label}')
        self.caption.setText(" &nbsp; · &nbsp; ".join(parts))
        self.caption.show()

    def _add_actor(self, page, surface, value):
        vtk = page._vtk
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(surface)
        mapper.SetScalarModeToUsePointData()
        mapper.SetColorModeToDirectScalars()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        material = actor.GetProperty()
        material.SetInterpolationToPhong()
        material.SetAmbient(.32)
        material.SetDiffuse(.68)
        material.SetSpecular(.12)
        material.SetSpecularPower(24)
        page.renderer.AddActor(actor)
        page._props.append(actor)
        self.actors[actor] = value

    def probe_at(self, page, x, y):
        # The framebuffer can be letterboxed after the controls change height.
        size = page.canvas.size()
        shown = page.canvas._image.size().scaled(size, Qt.KeepAspectRatio)
        width, height = page.render_window.GetSize()
        rx = (x - (size.width() - shown.width()) // 2) * width / max(1, shown.width())
        ry = (y - (size.height() - shown.height()) // 2) * height / max(1, shown.height())
        picker = page._vtk.vtkCellPicker()
        picker.PickFromListOn()
        for actor in self.actors:
            picker.AddPickList(actor)
        if not picker.Pick(rx, height - 1 - ry, 0, page.renderer):
            page.probe.setText("未点中可见等值面")
            return
        value = self.actors[picker.GetActor()]
        label = "类别边界" if page._classes else "等值面"
        position = ", ".join(f"{v:.6g}" for v in picker.GetPickPosition())
        level = f"{_number(value)} {self.unit}".rstrip()
        page.probe.setText(f"{self.label} · {label} {level} · ({position}) m")

    def annotate(self, frame: QImage) -> QImage:
        """Keep the exact same UTF-8 field and levels above the exported plot."""
        document = QTextDocument()
        document.setDefaultFont(self.caption.font())
        document.setHtml(self.caption.text())
        document.setTextWidth(frame.width() / 2)
        height = math.ceil(2 * document.size().height())
        image = QImage(frame.width(), frame.height() + height, QImage.Format_RGB32)
        image.fill(QColor("#eef4fa"))
        with QPainter(image) as painter:
            painter.drawImage(0, height, frame)
            painter.scale(2, 2)
            document.drawContents(painter)
        return image


def _contour(page, selected, refine):
    """Linear interpolation in field units. Log and delta are colour transforms."""
    from vtkmodules.util.numpy_support import numpy_to_vtk

    vtk = page._vtk
    raw = page._array_data
    lo, hi = page._scale.original
    values = (raw == selected).astype(float) if selected is not None else (raw - lo) / (hi - lo)
    image = vtk.vtkImageData()
    image.CopyStructure(page._image_data)
    missing = page._render_values < page._scalar_range[0] if page._scale.masked else None
    if refine:
        # Insert midpoints only. The first and last sample centres, directions,
        # and every original scalar stay fixed, including on anisotropic grids.
        from scipy.ndimage import zoom

        factor = tuple((2 * n - 1) / n for n in values.shape)
        values = zoom(values, factor, order=1, prefilter=False)
        image.SetDimensions(*values.shape)
        image.SetSpacing(*(d / 2 for d in image.GetSpacing()))
        if missing is not None:
            missing = zoom(missing.astype(np.float32), factor, order=1, prefilter=False) > 0.
    if missing is not None:
        # Reject every cell touching a missing or log-excluded point. An
        # artificial value at a missing point would create a false boundary.
        values[missing] = -1.
    image.GetPointData().SetScalars(numpy_to_vtk(values.ravel(order="F"), deep=True))
    if page._scale.masked:
        valid = vtk.vtkThreshold()
        valid.SetInputData(image)
        valid.SetUpperThreshold(0.)
        valid.SetThresholdFunction(vtk.vtkThreshold.THRESHOLD_UPPER)
        valid.AllScalarsOn()
        contour = vtk.vtkContourFilter()
        contour.SetInputConnection(valid.GetOutputPort())
    else:
        contour = vtk.vtkFlyingEdges3D()
        contour.SetInputData(image)
    contour.ComputeNormalsOn()
    return contour


def _visible_faces(surface):
    """Make a zero-opacity face unpickable, including in front of another level."""
    from vtkmodules.util.numpy_support import numpy_to_vtkIdTypeArray, vtk_to_numpy

    colors = vtk_to_numpy(surface.GetPointData().GetScalars())
    alpha = colors[:, 3]
    if alpha.all():
        return True
    triangles = surface.GetPolys()
    indices = vtk_to_numpy(triangles.GetConnectivityArray()).reshape(-1, 3)
    visible = alpha[indices].any(axis=1)
    if not visible.any():
        return False
    if not visible.all():
        faces = triangles.NewInstance()
        faces.SetData(3, numpy_to_vtkIdTypeArray(indices[visible].astype(np.int64).ravel(), deep=True))
        surface.SetPolys(faces)
    return True
