"""3D scientific workspace using VTK.

Rendering happens in an offscreen ``vtkRenderWindow`` and the framebuffer is
blitted into a Qt widget.  This avoids the ``QVTKRenderWindowInteractor`` crash
observed with VTK 9.7 + PySide6 6.10 in this WSL environment, while keeping the
whole 3D pipeline in VTK (volume rendering, isosurfaces, image slices,
orientation, physical coordinates).

Mouse interaction is implemented against the VTK camera; clicking a voxel casts
a ray in index space and reads the *stored* value of the first visible cell above
the display threshold.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QPointF, Signal
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import (
    QCheckBox, QColorDialog, QComboBox, QFileDialog, QHBoxLayout, QInputDialog, QLabel,
    QPushButton, QSlider, QVBoxLayout, QWidget,
)

from ..core.analysis import reader_for, variable_rows
from ..core.fields import FieldReader
from ..core.color_scale import display_scale, tick_format

COLORMAPS = {
    "gray": [(0.04, 0.04, 0.04), (0.53, 0.53, 0.53), (0.98, 0.98, 0.98)],
    "viridis": [(0.267, 0.005, 0.329), (0.128, 0.567, 0.551), (0.993, 0.906, 0.144)],
    "inferno": [(0.001, 0.000, 0.014), (0.735, 0.215, 0.330), (0.988, 0.998, 0.645)],
    "coolwarm": [(0.230, 0.299, 0.754), (0.865, 0.865, 0.865), (0.706, 0.016, 0.150)],
    "plasma": [(0.050, 0.030, 0.528), (0.798, 0.280, 0.470), (0.940, 0.975, 0.131)],
    "cividis": [(0.000, 0.135, 0.305), (0.502, 0.502, 0.502), (0.996, 0.878, 0.156)],
}
CT_LABEL_FIELDS = {
    "rock_phase_labels", "roi_mask", "envelope", "pore_candidate",
    "hydraulic_domain_labels", "hydraulic_domain_provenance",
}
CLASS_PALETTE = [(0.29, 0.69, 0.89), (0.91, 0.60, 0.24), (0.56, 0.75, 0.42),
                 (0.75, 0.45, 0.82), (0.94, 0.79, 0.34), (0.85, 0.40, 0.48)]
PORE_COLOR = (0.13, 0.79, 1.0)
STREAMLINE_SPEED = "darcy_speed_m_s"
BACKGROUNDS = {
    "深蓝灰": (0.10, 0.11, 0.15),
    "浅灰": (0.88, 0.89, 0.91),
    "白色": (1.0, 1.0, 1.0),
    "黑色": (0.0, 0.0, 0.0),
}


class Canvas(QWidget):
    """Displays the VTK framebuffer and forwards mouse gestures."""

    def __init__(self, page: "View3DPage"):
        super().__init__()
        self.page = page
        self._image = QImage()
        self._last = QPointF()
        self._pressed = False
        self._moved = 0.0
        self.setMinimumSize(220, 140)
        self.setMouseTracking(True)
        self.setStyleSheet("background:#111827;")

    def set_image(self, image: QImage) -> None:
        self._image = image
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor.fromRgbF(*self.page._background))
        if not self._image.isNull():
            scaled = self._image.scaled(self.size(), Qt.KeepAspectRatio,
                                        Qt.SmoothTransformation)
            x = (self.width() - scaled.width()) // 2
            y = (self.height() - scaled.height()) // 2
            painter.drawImage(x, y, scaled)
        else:
            painter.setPen(QColor.fromRgbF(*self.page._annotation_color()))
            from .language import tr
            painter.drawText(self.rect(), Qt.AlignCenter, tr("加载空间场后显示三维渲染"))

    # -- interactions
    def mousePressEvent(self, event) -> None:  # noqa: N802
        self._pressed = True
        self._moved = 0.0
        self._last = event.position()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if not self._pressed:
            return
        delta = event.position() - self._last
        self._last = event.position()
        self._moved += abs(delta.x()) + abs(delta.y())
        self.page.orbit(delta.x(), delta.y())

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._pressed and self._moved < 4:
            self.page.probe_at(event.position().x(), event.position().y())
        self._pressed = False

    def wheelEvent(self, event) -> None:  # noqa: N802
        self.page.zoom(1.0 + event.angleDelta().y() / 1200.0)


class View3DPage(QWidget):
    #: emitted when the user changes the camera (for optional multi-view sync)
    cameraMoved = Signal()

    def __init__(self, context, parent: QWidget | None = None, *, comparison=False):
        super().__init__(parent)
        self.context = context
        self.comparison = comparison
        self._reader: FieldReader | None = None
        self._array: np.ndarray | None = None
        self._image = None
        self._array_data = None
        self._scalar_range = (0.0, 1.0)
        self._pending_field_set = ""
        self._run_id = ""
        self._display_stride = 1
        self._displayed_field_id = ""
        self._streamlines_enabled = False
        self._streamlines_polydata = None
        self._streamlines_roi_local = False
        self._volume_mapper = None
        self._streamlines_mapper = None
        self._streamlines_scalar_bar = None
        self._pore_field = ""
        self._background = BACKGROUNDS["深蓝灰"]
        self._scalar_bar = None
        self._build()
        if not comparison:
            context.fieldActivated.connect(self._on_field_activated)

    # -------------------------------------------------------------------- UI
    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        controls = QHBoxLayout()
        self.field_combo = QComboBox()
        self.field_combo.setMinimumWidth(200)
        self.variable_combo = QComboBox()
        self.variable_combo.setMinimumWidth(190)
        self.component_combo = QComboBox()
        self.component_combo.setMinimumWidth(100)
        self.mode_combo = QComboBox()
        for label, value in (("体渲染", "volume"), ("等值面", "isosurface"),
                             ("正交剖切", "slices"), ("yz 单层", "yz")):
            self.mode_combo.addItem(label, value)
        self.colormap_combo = QComboBox()
        for name in COLORMAPS:
            self.colormap_combo.addItem(name, name)
        self.colormap_combo.setCurrentText("viridis")
        self.class_combo = QComboBox()
        self.class_combo.setMinimumWidth(90)
        self.class_combo.addItem("全部类别", None)
        self.class_label = QLabel("类别")
        self.field_label = QLabel("运行/场")
        self.variable_label = QLabel("变量")
        self.component_label = QLabel("分量")
        self.mode_label = QLabel("方式")
        self.colormap_label = QLabel("色标")
        if not self.comparison:
            controls.addWidget(self.field_label)
            controls.addWidget(self.field_combo, 1)
        controls.addWidget(self.variable_label)
        controls.addWidget(self.variable_combo, 1)
        controls.addWidget(self.component_label)
        controls.addWidget(self.component_combo)
        controls.addWidget(self.mode_label)
        controls.addWidget(self.mode_combo)
        controls.addWidget(self.colormap_label)
        controls.addWidget(self.colormap_combo)
        self.scale_combo = QComboBox()
        self.scale_combo.addItem("线性", "linear")
        self.scale_combo.addItem("log₁₀ 正值", "log")
        self.scale_combo.addItem("减最小值", "delta")
        self.scale_combo.setToolTip("窄范围可减去显示网格中的最小值。对数显示仅着色有限正值。探针和分析保留原值。类别场使用离散色标。")
        controls.addWidget(self.scale_combo)
        controls.addWidget(self.class_label)
        controls.addWidget(self.class_combo)

        sliders = QHBoxLayout()
        self.slice_controls = QWidget()
        slice_row = QHBoxLayout(self.slice_controls)
        slice_row.setContentsMargins(0, 0, 0, 0)
        self.x_slider, self.x_label = self._slice_control(slice_row, "X")
        self.y_slider, self.y_label = self._slice_control(slice_row, "Y")
        self.z_slider, self.z_label = self._slice_control(slice_row, "Z")
        sliders.addWidget(self.slice_controls)
        self.clip_controls = QWidget()
        clip_row = QHBoxLayout(self.clip_controls)
        clip_row.setContentsMargins(0, 0, 0, 0)
        self.clip_axes = tuple(self._slice_control(clip_row, f"切入 {axis}", initial=0) for axis in "XYZ")
        for slider, _ in self.clip_axes:
            slider.setToolTip("从此轴低端向内切入，单位为原生体元。0 保留整个方向。")
            slider.valueChanged.connect(self._clip_changed)
        sliders.addWidget(self.clip_controls)
        self.pore_button = QPushButton("孔隙着色")
        self.pore_button.setEnabled(False)
        self.pore_button.setToolTip("显示已登记的孔隙候选掩膜或孔隙率空间场")
        self.pore_button.clicked.connect(self._show_colored_pores)
        sliders.addWidget(self.pore_button)
        self.opacity_slider = QSlider(Qt.Horizontal)
        self.opacity_slider.setRange(5, 100)
        self.opacity_slider.setValue(60)
        self.opacity_slider.setMaximumWidth(120)
        sliders.addWidget(QLabel("不透明度"))
        sliders.addWidget(self.opacity_slider)
        sliders.addStretch(1)
        self.streamlines_check = QCheckBox("显示流线")
        self.streamlines_check.setEnabled(False)
        self.streamlines_check.setToolTip("叠加已登记的流线。有同一末态的 Darcy 速度时按速度着色。")
        sliders.addWidget(self.streamlines_check)
        self.reset_button = QPushButton("重置视角")
        self.view_combo = QComboBox()
        self.view_combo.addItem("自由视角", None)
        for axis, axis_name in enumerate("XYZ"):
            for sign, label in ((-1, "−"), (1, "+")):
                self.view_combo.addItem(f"从 {label}{axis_name} 看", (axis, sign))
        self.view_combo.setToolTip("沿样品 XYZ 方向看。可独立选择场、渲染方式和剖切。")
        self.projection_combo = QComboBox()
        self.projection_combo.addItem("透视投影", False)
        self.projection_combo.addItem("正交投影", True)
        self.background_combo = QComboBox()
        for name, color in BACKGROUNDS.items():
            self.background_combo.addItem(name, color)
        self.background_combo.addItem("自选颜色…", None)
        self.save_view_button = QPushButton("保存视图")
        self.load_view_button = QPushButton("载入视图")
        self.screenshot_button = QPushButton("保存截图")
        self.correspondence_button = QPushButton("空间对应…")
        camera_row = QHBoxLayout()
        for widget in (self.view_combo, self.projection_combo, self.background_combo,
                       self.reset_button):
            camera_row.addWidget(widget)
        camera_row.addStretch(1)
        for widget in (self.save_view_button, self.load_view_button,
                       self.screenshot_button, self.correspondence_button):
            camera_row.addWidget(widget)
        from .responsive import ControlStrip
        from .language import current
        self.control_strip=ControlStrip(self,(controls,sliders,camera_row))
        layout.addWidget(self.control_strip)
        if current():
            current().changed.connect(self.control_strip.arrange)

        self.canvas = Canvas(self)
        layout.addWidget(self.canvas, 1)

        status = QHBoxLayout()
        self.info = QLabel("未加载数据")
        self.info.setStyleSheet("color:#4a5568;")
        self.info.setWordWrap(True)
        self.probe = QLabel("")
        self.probe.setWordWrap(True)
        self.probe.setStyleSheet("color:#2b6cb0;")
        status.addWidget(self.info, 1)
        status.addWidget(self.probe)
        layout.addLayout(status)
        self.grid_note = QLabel("")
        self.grid_note.setStyleSheet("color:#2b6cb0; font-size:11px;")
        self.grid_note.setWordWrap(True)
        self.grid_note.setVisible(False)
        layout.addWidget(self.grid_note)

        self._init_scene()
        self._show_mode_controls()

        self.field_combo.currentIndexChanged.connect(self._field_changed)
        self.variable_combo.currentIndexChanged.connect(self._render_current)
        self.component_combo.currentIndexChanged.connect(self._render_current)
        self.mode_combo.currentIndexChanged.connect(self._render_current)
        self.colormap_combo.currentIndexChanged.connect(self._render_current)
        self.scale_combo.currentIndexChanged.connect(self._render_current)
        self.class_combo.currentIndexChanged.connect(self._render_current)
        self.opacity_slider.valueChanged.connect(self._render_current)
        for slider in (self.x_slider, self.y_slider, self.z_slider):
            slider.valueChanged.connect(self._slices_changed)
        self.reset_button.clicked.connect(self._reset_camera)
        self.view_combo.activated.connect(self._view_changed)
        self.projection_combo.currentIndexChanged.connect(self._projection_changed)
        self.background_combo.activated.connect(self._background_changed)
        self.screenshot_button.clicked.connect(self._save_screenshot)
        self.correspondence_button.clicked.connect(self._show_correspondence)
        self.streamlines_check.toggled.connect(self._toggle_streamlines)
        self.save_view_button.clicked.connect(self._save_view_template)
        self.load_view_button.clicked.connect(self._load_view_template)

    def set_compact(self, compact: bool = True) -> None:
        """Compact mode for side-by-side comparison panes."""
        for widget in (self.field_label, self.field_combo, self.screenshot_button,
                       self.save_view_button, self.load_view_button,
                       self.reset_button, self.class_label, self.class_combo,
                       self.grid_note, self.correspondence_button):
            widget.setVisible(not compact)
        for combo in (self.variable_combo, self.component_combo, self.mode_combo,
                      self.colormap_combo):
            combo.setMinimumWidth(90 if compact else 100)
            combo.setMaximumWidth(210 if compact else 16777215)
        if compact:
            self.variable_combo.setMinimumWidth(218)
            self.variable_combo.setMaximumWidth(16777215)
            self.mode_combo.setMinimumWidth(118)
            self.opacity_slider.setMinimumWidth(68)
            self.control_strip.timer.start(0)
        self.info.setVisible(not compact)
        self.streamlines_check.setVisible(not compact)

    def _slice_control(self, layout: QHBoxLayout, axis: str, initial: int = 12) -> tuple[QSlider, QLabel]:
        label = QLabel(f"{axis}:")
        slider = QSlider(Qt.Horizontal)
        slider.setRange(0, 24)
        slider.setValue(initial)
        slider.setMaximumWidth(110)
        value = QLabel(str(initial))
        value.setMinimumWidth(24)
        layout.addWidget(label)
        layout.addWidget(slider)
        layout.addWidget(value)
        return slider, value

    def _init_scene(self) -> None:
        import vtk

        self._vtk = vtk
        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(*self._background)
        self.streamlines_renderer = vtk.vtkRenderer()
        self.streamlines_renderer.SetLayer(1)
        self.streamlines_renderer.SetPreserveColorBuffer(True)
        self.streamlines_renderer.SetPreserveDepthBuffer(False)
        self.streamlines_renderer.SetActiveCamera(self.renderer.GetActiveCamera())
        self.streamlines_renderer.InteractiveOff()
        self.render_window = vtk.vtkRenderWindow()
        self.render_window.SetOffScreenRendering(1)
        self.render_window.SetMultiSamples(0)
        self.render_window.SetNumberOfLayers(2)
        self.render_window.AddRenderer(self.renderer)
        self.render_window.AddRenderer(self.streamlines_renderer)
        self.render_window.SetSize(960, 640)
        self._image_data = None
        self._props: list = []

    # ------------------------------------------------------------------ data
    def load_field_set(self, field_set_id: str, variable: str = "") -> None:
        row = self.context.catalog.get_field_set(field_set_id)
        if not row:
            return
        if self._pending_field_set != field_set_id:
            self._camera_initialised = False
        self._pending_field_set = field_set_id
        self._run_id = str(row["run_id"] or "")
        self._sample_geometry_note = ""
        try:
            run_row = self.context.catalog.get_run(self._run_id) if self._run_id else None
            sample_id = str(run_row["sample_id"] or "") if run_row else ""
            sample_rows = (self.context.catalog.query(
                "SELECT * FROM samples WHERE id=?", (sample_id,)) if sample_id else [])
            if sample_rows:
                sample = sample_rows[0]
                sample_shape = json.loads(sample["shape_json"] or "null") or []
                sample_spacing = json.loads(sample["spacing_json"] or "null") or []
                if sample_shape:
                    current = tuple(int(v) for v in (row["shape_json"] and
                                                     json.loads(row["shape_json"]) or []))
                    if tuple(sample_shape) != current:
                        self._sample_geometry_note = (
                            f"样品 CT 网格 {sample_shape[0]}×{sample_shape[1]}"
                            f"×{sample_shape[2]} 与本场 {current[0]}×{current[1]}"
                            f"×{current[2]}")
                    else:
                        spacing = "×".join(f"{float(v):.3g}" for v in sample_spacing)
                        self._sample_geometry_note = (
                            f"与样品 CT 网格一致（{sample_shape[0]}×{sample_shape[1]}"
                            f"×{sample_shape[2]}，体元 {spacing} m）")
        except (ValueError, KeyError, TypeError):
            self._sample_geometry_note = ""
        self._classes: list[float] = []
        self.class_combo.blockSignals(True)
        self.class_combo.clear()
        self.class_combo.addItem("全部类别", None)
        self.class_combo.blockSignals(False)
        self._streamlines_polydata = None
        self._streamlines_roi_local = False
        self.streamlines_check.blockSignals(True)
        self.streamlines_check.setChecked(False)
        self.streamlines_check.blockSignals(False)
        self._streamlines_enabled = False
        self.streamlines_check.setEnabled(bool(self._streamline_artifacts()))
        field_index = self.field_combo.findData(field_set_id)
        self.field_combo.blockSignals(True)
        if field_index < 0:
            label = row["title"] or row["stage"] or row["name"]
            self.field_combo.addItem(f"{label} · {str(row['format']).upper()}", field_set_id)
            field_index = self.field_combo.count() - 1
        self.field_combo.setCurrentIndex(field_index)
        self.field_combo.blockSignals(False)
        self._populate_variables(field_set_id)
        if variable:
            index = self.variable_combo.findData(variable)
            if index >= 0:
                self.variable_combo.blockSignals(True)
                self.variable_combo.setCurrentIndex(index)
                self.variable_combo.blockSignals(False)
        if variable == "roi_gray":
            self.colormap_combo.blockSignals(True)
            self.colormap_combo.setCurrentText("gray")
            self.colormap_combo.blockSignals(False)
        self._render_current()

    def _on_field_activated(self, field_set_id: str) -> None:
        self.load_field_set(field_set_id)

    def set_run(self, run_id: str, field_id: str = "", variable: str = "") -> None:
        from .language import variable_label
        self._requested_run = run_id
        self._requested_field = field_id
        fields = self.context.catalog.field_sets(run_id)
        self.field_combo.blockSignals(True)
        self.field_combo.clear()
        for row in fields:
            label = row["title"] or row["stage"] or row["name"]
            time = f"{row['time_s']/86400:.12g} d · " if row["time_s"] is not None else ""
            if label.startswith("Snapshot · "):
                label = "快照"
            variable_label(self.field_combo, f"{time}{label} · {str(row['format']).upper()}", row["id"])
        index = self.field_combo.findData(field_id) if field_id else 0
        # A removed comparison field must not silently change the time being compared.
        self.field_combo.setCurrentIndex(index if self.comparison else max(0, index))
        self.field_combo.blockSignals(False)
        if fields and self.field_combo.currentIndex() >= 0:
            selected = str(self.field_combo.currentData())
            if selected != self._pending_field_set or variable or self._array is None:
                self.load_field_set(selected, variable=variable)
        else:
            self._pending_field_set = self._run_id = ""
            self.variable_combo.clear()
            self._clear_scene()

    def _clear_scene(self):
        self.renderer.RemoveAllViewProps()
        self.streamlines_renderer.RemoveAllViewProps()
        self._props.clear()
        self._array = self._reader = self._image_data = self._image = None
        self._volume_mapper = self._streamlines_mapper = self._streamlines_polydata = None
        self._scalar_bar = self._streamlines_scalar_bar = None
        self._displayed_field_id = ""
        self._camera_initialised = False
        self.probe.clear()
        self.grid_note.clear()
        self.canvas.set_image(QImage())

    def _populate_variables(self, field_set_id: str) -> None:
        rows = variable_rows(self.context.catalog, field_set_id)
        self.variable_combo.blockSignals(True)
        self.variable_combo.clear()
        for row in rows:
            label = f"{row['title'] or row['key']}"
            if row["unit"]:
                label += f" [{row['unit']}]"
            if not row["native"]:
                label += " · 派生"
            from .language import variable_label
            variable_label(self.variable_combo,label,row["key"])
        keys = {row["key"] for row in rows}
        self._pore_field = next((key for key in ("pore_candidate", "end_porosity", "porosity", "start_porosity")
                                 if key in keys), "")
        self.pore_button.setEnabled(bool(self._pore_field))
        if rows:
            preferred = next((row["key"] for row in rows if row["key"] == "pH"),
                             rows[0]["key"])
            index = self.variable_combo.findData(preferred)
            if index >= 0:
                self.variable_combo.setCurrentIndex(index)
        self.variable_combo.blockSignals(False)

    def _field_changed(self) -> None:
        field_set_id = self.field_combo.currentData()
        if field_set_id:
            self.load_field_set(str(field_set_id), variable=str(self.variable_combo.currentData() or ""))

    def _load_array(self) -> bool:
        field_set_id = self.field_combo.currentData() or self._pending_field_set
        key = self.variable_combo.currentData()
        if not field_set_id or not key:
            return False
        try:
            reader = reader_for(self.context.catalog, str(field_set_id))
            array = np.asarray(reader.values(str(key)), dtype=float)
        except Exception as exc:  # noqa: BLE001
            self.info.setText(f"无法读取变量：{exc}")
            return False
        self._reader = reader
        if reader.info.format == "raw" and (reader.info.spacing is None or reader.info.origin is None):
            self.info.setText("缺少体素间距或原点，当前 CT 场仅能按数组索引查看")
            return False
        if array.ndim == 4:
            index = max(0, self.component_combo.currentIndex())
            array = array[..., min(index, array.shape[-1] - 1)]
        if array.ndim != 3:
            self.info.setText("该变量不是三维空间场")
            return False
        self._array = array
        self._build_image_data(reader, array, str(field_set_id))
        self._fill_components(str(key))
        return True

    def _build_image_data(self, reader: FieldReader, array: np.ndarray, field_id: str) -> None:
        import vtk
        from vtkmodules.util.numpy_support import numpy_to_vtk

        shape = array.shape
        native_spacing = tuple(float(v) for v in (reader.info.spacing or (1.0, 1.0, 1.0)))
        spacing = native_spacing
        origin = tuple(float(v) for v in (reader.info.origin or (0.0, 0.0, 0.0)))
        native_shape = shape
        mode = str(self.mode_combo.currentData() or "volume")
        sliders = (self.x_slider, self.y_slider, self.z_slider)
        native_indices = tuple(slider.value() * self._display_stride for slider in sliders)
        limit = 64 if mode in ("volume", "isosurface") else 128
        stride = max(1, int(np.ceil(max(shape) / limit)))
        display_note = ""
        self._display_stride = stride
        if stride > 1:
            array = array[::stride, ::stride, ::stride]
            spacing = tuple(v * stride for v in spacing)
            display_note = (f" · 显示降采样 ×{stride}（显示体元 "
                            f"{native_spacing[0] * stride:.3g} m；原生 "
                            f"{native_shape[0]}×{native_shape[1]}×{native_shape[2]}，"
                            "未插值伪造）")
        shape = array.shape  # dimensions must follow the (possibly downsampled) array
        image = vtk.vtkImageData()
        image.SetDimensions(shape[0], shape[1], shape[2])
        image.SetSpacing(float(spacing[0]), float(spacing[1]), float(spacing[2]))
        image.SetOrigin(float(origin[0]), float(origin[1]), float(origin[2]))
        if reader.info.direction is not None:
            image.SetDirectionMatrix(np.asarray(reader.info.direction).ravel())
        self._populate_classes(array)
        requested = self.scale_combo.currentData() == "log"
        self._delta_scale = self.scale_combo.currentData() == "delta" and not self._classes
        self._scale = display_scale(array, requested and not self._classes, delta=self._delta_scale)
        self.scale_combo.setEnabled(not self._classes)
        if (requested and not self._scale.log) or (self._classes and self.scale_combo.currentIndex()):
            self.scale_combo.blockSignals(True)
            self.scale_combo.setCurrentIndex(0)
            self.scale_combo.blockSignals(False)
        # Give the fixed-point volume mapper dimensionless coordinates. Casting
        # a large baseline with a tiny spread to float32 loses the entire signal.
        self._render_values = self._scale.values
        self._scalar_range = self._scale.limits
        if not self._classes:
            lo, hi = self._scale.limits
            self._render_values = (self._scale.values - lo) / (hi - lo)
            self._scalar_range = (0., 1.)
        flat = self._render_values.ravel(order="F")
        vtk_array = numpy_to_vtk(flat, deep=True)
        vtk_array.SetName("value")
        image.GetPointData().SetScalars(vtk_array)
        self._image_data = image
        self._array_data = np.asarray(array, dtype=float)
        self._native_array = self._array_data
        extent = "—"
        if self._scale.original:
            lo, hi = self._scale.original
            fmt = tick_format(lo, hi)
            extent = f"恒定 {lo:.12g}" if lo == hi else (fmt % lo) + " … " + (fmt % hi)
        scale_name = "log10 · 正值原始范围" if self._scale.log else "范围"
        same_field = field_id == self._displayed_field_id
        for axis, (slider, size) in enumerate(zip(sliders, shape, strict=True)):
            index = native_indices[axis] // stride if same_field else size // 2
            if not same_field and mode == "yz" and axis == 0:
                index = 0
            slider.blockSignals(True)
            slider.setRange(0, max(0, size - 1))
            slider.setValue(index)
            slider.blockSignals(False)
        for (slider, label), size in zip(self.clip_axes, native_shape, strict=True):
            slider.blockSignals(True)
            slider.setRange(0, max(0, size - 1))
            if not same_field:
                slider.setValue(0)
            slider.blockSignals(False)
            label.setText(str(slider.value()))
        self._displayed_field_id = field_id
        for slider, label in zip(sliders, (self.x_label, self.y_label, self.z_label), strict=True):
            label.setText(str(slider.value()))
        spacing_text = " × ".join(f"{v:.3g}" for v in native_spacing)
        grid_label = "原生 CT 网格" if reader.info.format == "raw" else "原生计算网格"
        if self._delta_scale and self._scale.original:
            scale_name = f"色标已减 {lo:.16g} · 原始范围"
        elif self._scale.original and hi > lo and hi - lo < 1e-7 * max(abs(lo), abs(hi)):
            extent += f" · 极差 {hi-lo:.4g}，可选“减最小值”"
        self.info.setText(
            f"{grid_label} {native_shape[0]}×{native_shape[1]}×{native_shape[2]} · "
            f"体元 {spacing_text} m · {scale_name} {extent} {self._scale.note}"
            f"{display_note}")
        if hasattr(self, "grid_note"):
            self.grid_note.setText(self._sample_geometry_note)
            self.grid_note.setVisible(bool(self._sample_geometry_note))

    def _populate_classes(self, array: np.ndarray) -> None:
        """Offer a category filter for small integer label arrays (CT phases…)."""
        sample = np.asarray(array, dtype=float)
        if sample.size > 200000:
            step = max(1, int(np.sqrt(sample.size / 100000)))
            sample = sample[::step, ::step, ::step]
        finite = sample[np.isfinite(sample)]
        values = np.unique(finite)
        is_ct_label = self.variable_combo.currentData() in CT_LABEL_FIELDS
        small_integer_range = (2 <= values.size <= 32 and np.all(values == np.round(values))
                               and float(values.max()) - float(values.min()) <= 64)
        categorical = (0 < values.size <= 32 and is_ct_label) or (small_integer_range and self._reader.info.format == "raw")
        self._classes = values.tolist() if categorical else []
        self.class_combo.blockSignals(True)
        current = self.class_combo.currentData()
        self.class_combo.clear()
        self.class_combo.addItem("全部类别", None)
        if categorical:
            for value in values:
                label = f"{int(value)}" if float(value).is_integer() else f"{value:g}"
                self.class_combo.addItem(label, float(value))
            self.class_combo.setEnabled(True)
            if current is not None:
                index = self.class_combo.findData(current)
                if index >= 0:
                    self.class_combo.setCurrentIndex(index)
        else:
            self.class_combo.setEnabled(False)
        self.class_combo.blockSignals(False)

    def _selected_class(self) -> float | None:
        value = self.class_combo.currentData()
        return float(value) if value is not None else None

    def _fill_components(self, key: str) -> None:
        components: list[str] = []
        if self._reader is not None:
            components = self._reader.info.components.get(key, [])
        self.component_combo.blockSignals(True)
        self.component_combo.clear()
        if components:
            for name in components:
                self.component_combo.addItem(name)
            self.component_combo.setEnabled(True)
        else:
            self.component_combo.addItem("标量")
            self.component_combo.setEnabled(False)
        self.component_combo.blockSignals(False)

    # ---------------------------------------------------------------- render
    def _render_current(self) -> None:
        self._show_mode_controls()
        if not self._load_array() or self._image_data is None:
            if self._pending_field_set or self._displayed_field_id:
                self._clear_scene()
                self.info.setVisible(True)
            return
        if self.comparison:
            self.info.hide()
        import vtk

        for prop in self._props:
            self.renderer.RemoveViewProp(prop)
        self._props = []
        self._scalar_bar = None
        self.streamlines_renderer.RemoveAllViewProps()
        self._volume_mapper = None
        self._streamlines_mapper = None
        self._streamlines_scalar_bar = None
        mode = self.mode_combo.currentData()
        selected_class = self._selected_class()
        if selected_class is not None and mode != "isosurface":
            index = self.mode_combo.findData("isosurface")
            if index >= 0:
                self.mode_combo.blockSignals(True)
                self.mode_combo.setCurrentIndex(index)
                self.mode_combo.blockSignals(False)
                mode = "isosurface"
                self._show_mode_controls()
                self.context.notify("类别过滤使用等值面显示；切换“全部类别”可恢复体渲染")
        low, high = self._scalar_range
        cmap = str(self.colormap_combo.currentData())
        lookup = self._scale_table(vtk, cmap)
        color_transfer = vtk.vtkColorTransferFunction()
        if self._classes:
            for index, value in enumerate(self._classes):
                color_transfer.AddRGBPoint(value, *lookup.GetTableValue(index)[:3])
        else:
            stops = COLORMAPS.get(cmap, COLORMAPS["viridis"])
            for index, rgb in enumerate(stops):
                color_transfer.AddRGBPoint(low + (high - low) * index / max(1, len(stops) - 1),
                                           *rgb)
        opacity = self.opacity_slider.value() / 100.0
        if mode == "volume":
            # CPU ray casting is used deliberately: it renders correctly in an
            # offscreen WSL/Xvfb context where GPU volume mappers produce an
            # empty frame.
            if self._reader is not None and self._reader.info.format == "raw":
                mapper = vtk.vtkSmartVolumeMapper()
                mapper.SetInputData(self._image_data)
                mapper.SetBlendModeToComposite()
                if hasattr(mapper, "SetRequestedRenderModeToRayCast"):
                    mapper.SetRequestedRenderModeToRayCast()
            else:
                mapper = vtk.vtkFixedPointVolumeRayCastMapper()
                mapper.SetInputData(self._image_data)
                mapper.SetBlendModeToComposite()
                mapper.SetSampleDistance(float(
                    min(self._image_data.GetSpacing()) * 0.5) or 1.0)
            prop = vtk.vtkVolumeProperty()
            prop.SetColor(color_transfer)
            piecewise = vtk.vtkPiecewiseFunction()
            if self.variable_combo.currentData() == "pore_candidate":
                piecewise.AddPoint(0., 0.)
                piecewise.AddPoint(1., opacity)
            else:
                piecewise.AddPoint(low, 0.01)
                piecewise.AddPoint(low + 0.2 * (high - low), 0.10 + 0.25 * opacity)
                piecewise.AddPoint(low + 0.6 * (high - low), 0.35 + 0.35 * opacity)
                piecewise.AddPoint(high, 0.65 + 0.34 * opacity)
            if self._scale.masked:
                piecewise.AddPoint(low - .05 * (high - low), 0.)
            prop.SetScalarOpacity(piecewise)
            spacing_ = self._image_data.GetSpacing()
            prop.SetScalarOpacityUnitDistance(
                max(1e-12, float(spacing_[0] + spacing_[1] + spacing_[2]) / 3.0))
            prop.ShadeOff()
            if self._classes or self._scale.masked:
                prop.SetInterpolationTypeToNearest()
            else:
                prop.SetInterpolationTypeToLinear()
            volume = vtk.vtkVolume()
            volume.SetMapper(mapper)
            volume.SetProperty(prop)
            self.renderer.AddVolume(volume)
            self._props.append(volume)
            self._volume_mapper = mapper
        elif mode == "isosurface":
            contour = vtk.vtkFlyingEdges3D()
            if selected_class is not None:
                from vtkmodules.util.numpy_support import numpy_to_vtk

                mask = vtk.vtkImageData()
                mask.CopyStructure(self._image_data)
                values = (self._array_data == selected_class).astype(np.uint8).ravel(order="F")
                mask.GetPointData().SetScalars(numpy_to_vtk(values, deep=True))
                contour.SetInputData(mask)
                contour.SetValue(0, 0.5)
            else:
                if self._scale.masked:
                    # Exclude cells touching invalid points so a masked zero
                    # cannot generate a spurious isosurface in log space.
                    valid = vtk.vtkThreshold()
                    valid.SetInputData(self._image_data)
                    valid.SetUpperThreshold(low)
                    valid.SetThresholdFunction(vtk.vtkThreshold.THRESHOLD_UPPER)
                    valid.AllScalarsOn()
                    contour = vtk.vtkContourFilter()
                    contour.SetInputConnection(valid.GetOutputPort())
                else:
                    contour.SetInputData(self._image_data)
                contour.SetValue(0, low + 0.55 * (high - low))
            contour.Update()
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputConnection(contour.GetOutputPort())
            mapper.SetScalarRange(low, high)
            mapper.SetLookupTable(lookup)
            actor = vtk.vtkActor()
            if selected_class is not None:
                mapper.ScalarVisibilityOff()
                actor.GetProperty().SetColor(*lookup.GetTableValue(self._classes.index(selected_class))[:3])
            actor.SetMapper(mapper)
            self.renderer.AddActor(actor)
            self._props.append(actor)
        else:
            self._add_slices(vtk, lookup, ("x",) if mode == "yz" else ("x", "y", "z"))
        if self._reader is not None and self._scale.original and not self._scale.constant:
            bar = vtk.vtkScalarBarActor()
            legend = lookup
            if not self._classes:
                legend = _lookup_table(vtk, cmap)
                legend.SetRange(*self._scale.limits)
            bar.SetLookupTable(legend)
            if self._reader.info.npz_views:
                field = self._reader.info.npz_views[str(self.variable_combo.currentData())]
                bar.SetTitle(field["unit"].replace("³", "^3").replace("²", "^2"))
            elif self._reader.info.format == "raw":
                bar.SetTitle("CT class" if self._classes else "CT intensity")
            else:
                bar.SetTitle(next((r["unit"] for r in variable_rows(
                    self.context.catalog, str(self.field_combo.currentData() or ""))
                    if r["key"] == self.variable_combo.currentData()), ""))
            if self._scale.log:
                bar.SetTitle(f"log10 ({bar.GetTitle()})" if bar.GetTitle() else "log10")
            elif self._delta_scale:
                bar.SetTitle("x - min  " + (bar.GetTitle() or ""))
            bar.SetTextPad(8)
            bar.SetPosition(0.83, 0.16)
            bar.SetWidth(0.15)
            bar.SetHeight(0.64)
            bar.SetLabelFormat(tick_format(*self._scale.limits))
            bar.SetNumberOfLabels(5)
            bar.SetUnconstrainedFontSize(True)
            for property_ in (bar.GetTitleTextProperty(), bar.GetLabelTextProperty(),
                              bar.GetAnnotationTextProperty()):
                property_.SetFontSize(15)
                property_.ItalicOff()
                property_.ShadowOff()
                property_.SetColor(*self._annotation_color())
            self.renderer.AddViewProp(bar)
            self._props.append(bar)
            self._scalar_bar = bar
        outline = vtk.vtkOutlineFilter()
        outline.SetInputData(self._image_data)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(outline.GetOutputPort())
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(0.65, 0.70, 0.80)
        self.renderer.AddActor(actor)
        self._props.append(actor)
        if not self._camera_initialised:
            self._set_default_camera()
            self._camera_initialised = True
        self.renderer.ResetCameraClippingRange()
        if self._streamlines_enabled:
            self._add_streamlines_actor()
        self._apply_volume_clips()
        self._render_scene()

    _camera_initialised = False

    def _scale_table(self, vtk, cmap):
        if not self._classes:
            lookup = _lookup_table(vtk, cmap)
            lookup.SetRange(*self._scalar_range)
            if self._scale.masked:
                lookup.SetBelowRangeColor(0., 0., 0., 0.)
                lookup.UseBelowRangeColorOn()
            return lookup
        lookup = vtk.vtkLookupTable()
        lookup.SetNumberOfTableValues(len(self._classes))
        lookup.IndexedLookupOn()
        for index, value in enumerate(self._classes):
            color = CLASS_PALETTE[index % len(CLASS_PALETTE)]
            if self.variable_combo.currentData() == "pore_candidate" and value == 1:
                color = PORE_COLOR
            lookup.SetTableValue(index, *color, 1.)
            lookup.SetAnnotation(vtk.vtkVariant(value), str(int(value)))
        lookup.Build()
        return lookup

    def _add_slices(self, vtk, lookup, axes) -> None:
        shape = self._image_data.GetDimensions()
        positions = {"x": int(self.x_slider.value()), "y": int(self.y_slider.value()),
                     "z": int(self.z_slider.value())}
        for axis in axes:
            index = positions[axis]
            if axis == "x":
                extent = [index, index, 0, shape[1] - 1, 0, shape[2] - 1]
            elif axis == "y":
                extent = [0, shape[0] - 1, index, index, 0, shape[2] - 1]
            else:
                extent = [0, shape[0] - 1, 0, shape[1] - 1, index, index]
            slice_ = vtk.vtkExtractVOI()
            slice_.SetInputData(self._image_data)
            slice_.SetVOI(*extent)
            colors = vtk.vtkImageMapToColors()
            colors.SetInputConnection(slice_.GetOutputPort())
            colors.SetLookupTable(lookup)
            colors.SetOutputFormatToRGBA()
            colors.Update()
            actor = vtk.vtkImageActor()
            actor.GetMapper().SetInputConnection(colors.GetOutputPort())
            actor.SetDisplayExtent(*colors.GetOutput().GetExtent())
            actor.InterpolateOff()
            self.renderer.AddActor(actor)
            self._props.append(actor)
        for slider, label in ((self.x_slider, self.x_label), (self.y_slider, self.y_label),
                              (self.z_slider, self.z_label)):
            label.setText(str(slider.value()))
        if axes == ("x",) and self._reader.info.spacing is not None:
            index = self.x_slider.value() * self._display_stride
            depth = (index + .5) * self._reader.info.spacing[0] * 1e6
            self.info.setText(f"{self.info.text()} · yz 原生 x 索引 {index} · 层中心距低 x 边界 {depth:.5g} μm")

    def _render_scene(self) -> None:
        if self._image_data is None:
            return
        size = self.canvas.size()
        width = max(320, size.width())
        height = max(240, size.height())
        self.render_window.SetSize(width, height)
        self.render_window.Render()
        self.canvas.set_image(self._grab_frame())

    def _grab_frame(self) -> QImage:
        from vtkmodules.util.numpy_support import vtk_to_numpy

        self._vtk.vtkWindowToImageFilter  # noqa: B018 - ensure module present
        frame = self._vtk.vtkWindowToImageFilter()
        frame.SetInput(self.render_window)
        frame.SetScale(1)
        frame.ReadFrontBufferOff()
        frame.Update()
        image = frame.GetOutput()
        dimensions = image.GetDimensions()
        scalars = image.GetPointData().GetScalars()
        if scalars is None:
            return QImage()
        array = vtk_to_numpy(scalars)
        array = np.ascontiguousarray(array.reshape(dimensions[1], dimensions[0], -1)[::-1], dtype=np.uint8)
        if array.shape[2] == 3:
            qimage = QImage(array.data, dimensions[0], dimensions[1],
                            array.strides[0], QImage.Format_RGB888)
        else:
            qimage = QImage(array[:, :, 0].data, dimensions[0], dimensions[1],
                            array.strides[0], QImage.Format_Grayscale8)
        return qimage.copy()

    # ----------------------------------------------------------- streamlines
    def _streamline_artifacts(self):
        if not self._run_id:
            return []
        return self.context.catalog.query(
            "SELECT name, path, role FROM artifacts WHERE run_id=?"
            " AND (path LIKE '%streamlines.vtp' OR name='streamlines.json')"
            " ORDER BY path LIKE '%streamlines.vtp' DESC, path", (self._run_id,))

    def _materialise_artifact(self, location: str) -> Path | None:
        import hashlib
        import zipfile

        from .. import paths

        archive, separator, member = location.partition("::")
        candidate = Path(archive)
        if not candidate.is_absolute():
            run = self.context.catalog.get_run(self._run_id)
            if run and run["output_dir"]:
                candidate = Path(str(run["output_dir"]).split("::", 1)[0]) / candidate
        if not candidate.is_file():
            return None
        if separator:
            digest = hashlib.sha256(location.encode("utf-8")).hexdigest()[:16]
            target = paths.CACHE_DIR / "artifacts" / digest / Path(member).name
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(candidate) as bundle:
                    payload = bundle.read(member)
                tmp = target.with_suffix(target.suffix + ".part")
                tmp.write_bytes(payload)
                tmp.replace(target)
            return target
        return candidate

    def _load_streamlines(self) -> bool:
        if self._streamlines_polydata is not None:
            return True
        from .. import paths
        from ..core.native_history import write_streamlines_vtp
        from zipfile import BadZipFile

        run = self.context.catalog.get_run(self._run_id)
        published = bool(run and json.loads(run["meta_json"] or "{}").get("publication"))
        failure = "该运行没有可读取的流线"
        for artifact in self._streamline_artifacts():
            try:
                path = self._materialise_artifact(str(artifact["path"]))
                if path is None:
                    continue
                roi_local = published and artifact["role"] == "derived"
                if path.suffix == ".json":
                    source = json.loads(path.read_bytes())
                    trace = source.get("end") or source.get("start") or {}
                    roi_local = trace.get("coordinate_frame") == "roi-local-xyz-m"
                    path = write_streamlines_vtp(path, paths.CACHE_DIR / "streamlines" / self._run_id)
                    if path is None:
                        raise ValueError("缺少流线路径或节点")
                reader = self._vtk.vtkXMLPolyDataReader()
                reader.SetFileName(str(path))
                reader.Update()
                polydata = reader.GetOutput()
                if polydata is None or polydata.GetNumberOfLines() == 0:
                    raise ValueError("流线文件没有线段")
                self._streamlines_polydata = polydata
                self._streamlines_roi_local = roi_local
                return True
            except (OSError, ValueError, KeyError, BadZipFile) as exc:
                failure = f"读取流线失败：{exc}"
        self.context.notify(failure)
        return False

    def _streamline_speed(self, polydata):
        from scipy.ndimage import map_coordinates
        from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy

        point_data = polydata.GetPointData()
        if point_data.HasArray(STREAMLINE_SPEED):
            values = vtk_to_numpy(point_data.GetArray(STREAMLINE_SPEED))
            if values.shape == (polydata.GetNumberOfPoints(),) and np.all(np.isfinite(values) & (values >= 0.)):
                return float(values.max())
        key = "end_darcy_speed_m_s"
        if self._reader is None or key not in getattr(self._reader.info, "keys", ()):
            return None
        info = self._reader.info
        if info.spacing is None or info.origin is None:
            return None
        try:
            speed = np.asarray(self._reader.values(key), dtype=float)
        except (OSError, ValueError, KeyError):
            return None
        if speed.ndim != 3 or not np.all(np.isfinite(speed) & (speed >= 0.)):
            return None
        points = vtk_to_numpy(polydata.GetPoints().GetData())
        spacing = np.asarray(info.spacing)
        if self._streamlines_roi_local:
            indices = points / spacing - 0.5
        else:
            direction = np.asarray(info.direction if info.direction is not None else np.eye(3))
            indices = np.linalg.solve(direction, (points - np.asarray(info.origin)).T).T / spacing
        if np.any(indices < -0.500001) or np.any(indices > np.asarray(speed.shape) - 0.499999):
            return None
        values = map_coordinates(speed, indices.T, order=1, mode="nearest", prefilter=False)
        array = numpy_to_vtk(values, deep=True)
        array.SetName(STREAMLINE_SPEED)
        point_data.AddArray(array)
        return float(values.max())

    def _add_streamlines_actor(self) -> None:
        if not self._load_streamlines() or self._streamlines_polydata is None:
            blocked = self.streamlines_check.blockSignals(True)
            self.streamlines_check.setChecked(False)
            self.streamlines_check.blockSignals(blocked)
            self._streamlines_enabled = False
            return
        import vtk

        bounds = self._streamlines_polydata.GetBounds()
        diagonal = max(1e-12, ((bounds[1] - bounds[0]) ** 2 +
                               (bounds[3] - bounds[2]) ** 2 +
                               (bounds[5] - bounds[4]) ** 2) ** 0.5)
        tube = vtk.vtkTubeFilter()
        tube.SetInputData(self._streamlines_polydata)
        tube.SetRadius(diagonal * 0.0025)
        tube.SetNumberOfSides(8)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(tube.GetOutputPort())
        speed_max = self._streamline_speed(self._streamlines_polydata)
        if speed_max:
            lookup = _lookup_table(vtk, "viridis")
            lookup.SetRange(0., speed_max)
            mapper.SetLookupTable(lookup)
            mapper.SetScalarRange(0., speed_max)
            mapper.SetScalarModeToUsePointFieldData()
            mapper.SelectColorArray(STREAMLINE_SPEED)
            mapper.ScalarVisibilityOn()
            bar = vtk.vtkScalarBarActor()
            bar.SetLookupTable(lookup)
            bar.SetTitle("Darcy speed (m/s)")
            bar.SetOrientationToHorizontal()
            bar.SetPosition(0.07, 0.04)
            bar.SetWidth(0.46)
            bar.SetHeight(0.10)
            bar.SetLabelFormat("%.2g")
            self.streamlines_renderer.AddViewProp(bar)
            self._streamlines_scalar_bar = bar
            self._set_annotation_colors()
        else:
            mapper.ScalarVisibilityOff()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        if self._streamlines_roi_local and self._reader is not None:
            info = self._reader.info
            direction = np.asarray(info.direction if info.direction is not None else np.eye(3))
            center = np.asarray(info.origin)
            low = center - direction @ (0.5 * np.asarray(info.spacing))
            transform = vtk.vtkMatrix4x4()
            for i in range(3):
                for j in range(3):
                    transform.SetElement(i, j, direction[i, j])
                transform.SetElement(i, 3, low[i])
            actor.SetUserMatrix(transform)
        actor.GetProperty().SetColor(1.0, 0.62, 0.2)
        actor.GetProperty().LightingOff()
        self.streamlines_renderer.AddActor(actor)
        self._streamlines_mapper = mapper

    def _toggle_streamlines(self, checked: bool) -> None:
        self._streamlines_enabled = bool(checked)
        self.streamlines_renderer.RemoveAllViewProps()
        self._streamlines_mapper = None
        self._streamlines_scalar_bar = None
        if checked and self._image_data is not None:
            self._add_streamlines_actor()
            self._apply_volume_clips()
        self._render_scene()

    # -------------------------------------------------------------- templates
    def _camera_payload(self) -> dict:
        camera = self.renderer.GetActiveCamera()
        return {
            "position": list(camera.GetPosition()),
            "focal_point": list(camera.GetFocalPoint()),
            "view_up": list(camera.GetViewUp()),
            "parallel_scale": float(camera.GetParallelScale()),
            "view_angle": float(camera.GetViewAngle()),
            "parallel_projection": bool(camera.GetParallelProjection()),
            "direction": self.view_combo.currentData(),
        }

    def _save_view_template(self) -> None:
        if self._image_data is None:
            return
        name, ok = QInputDialog.getText(self, "保存三维视图模板", "模板名称：")
        if not ok or not name.strip():
            return
        payload = {
            "field_set_id": str(self.field_combo.currentData() or ""),
            "run_id": self._run_id,
            "variable": str(self.variable_combo.currentData() or ""),
            "component": self.component_combo.currentIndex(),
            "mode": self.mode_combo.currentData(),
            "colormap": self.colormap_combo.currentData(),
            "scale": self.scale_combo.currentData(),
            "background": self._background,
            "opacity": self.opacity_slider.value(),
            "slices": [self.x_slider.value(), self.y_slider.value(),
                       self.z_slider.value()],
            "volume_clips": [slider.value() for slider, _ in self.clip_axes],
            "streamlines": self.streamlines_check.isChecked(),
            "camera": self._camera_payload(),
        }
        self.context.catalog.save_template("view3d", name.strip(), payload,
                                           title=name.strip())
        self.context.notify(f"已保存三维视图模板：{name}")

    def _load_view_template(self) -> None:
        rows = self.context.catalog.list_templates("view3d")
        if not rows:
            self.context.notify("尚无三维视图模板")
            return
        names = [row["title"] or row["name"] for row in rows]
        choice, ok = QInputDialog.getItem(self, "载入三维视图模板", "模板：", names, 0, False)
        if not ok or not choice:
            return
        row = rows[names.index(choice)]
        payload = json.loads(row["payload_json"] or "{}")
        field_id = str(payload.get("field_set_id") or "")
        if field_id:
            index = self.field_combo.findData(field_id)
            if index >= 0:
                self.field_combo.setCurrentIndex(index)
            else:
                self.load_field_set(field_id)
        for combo, key in ((self.variable_combo, "variable"),
                           (self.mode_combo, "mode"),
                           (self.colormap_combo, "colormap")):
            value = payload.get(key)
            if value is None:
                continue
            index = combo.findData(value)
            if index >= 0:
                combo.setCurrentIndex(index)
        self.scale_combo.setCurrentIndex(max(0, self.scale_combo.findData(payload.get("scale", "linear"))))
        component = int(payload.get("component") or 0)
        if 0 <= component < self.component_combo.count():
            self.component_combo.setCurrentIndex(component)
        self.opacity_slider.setValue(int(payload.get("opacity") or 60))
        slices = payload.get("slices") or []
        for slider, value in zip((self.x_slider, self.y_slider, self.z_slider), slices):
            slider.setValue(int(value))
        for (slider, _), value in zip(self.clip_axes, payload.get("volume_clips", [0, 0, 0])):
            blocked = slider.blockSignals(True)
            slider.setValue(int(value))
            slider.blockSignals(blocked)
        if background := payload.get("background"):
            self._set_background(tuple(background))
        if camera := payload.get("camera"):
            self.apply_camera_state(camera)
        self.streamlines_check.setChecked(bool(payload.get("streamlines")) and self.streamlines_check.isEnabled())
        self._camera_initialised = True
        self._render_current()
        self.context.notify(f"已载入三维视图模板：{choice}")

    # --------------------------------------------------------------- camera
    def orbit(self, dx: float, dy: float) -> None:
        camera = self.renderer.GetActiveCamera()
        camera.Azimuth(-dx * 0.4)
        # Qt mouse Y increases downwards, so positive elevation follows a downward drag.
        camera.Elevation(dy * 0.4)
        camera.OrthogonalizeViewUp()
        self.view_combo.setCurrentIndex(0)
        self.renderer.ResetCameraClippingRange()
        self._render_scene()
        self.cameraMoved.emit()

    def zoom(self, factor: float) -> None:
        camera = self.renderer.GetActiveCamera()
        camera.Dolly(1.0 / max(0.2, factor))
        camera.OrthogonalizeViewUp()
        self.renderer.ResetCameraClippingRange()
        self._render_scene()
        self.cameraMoved.emit()

    def _set_default_camera(self) -> None:
        self._orient_camera(self.view_combo.currentData() or (0, -1), fit=True)

    def _view_changed(self) -> None:
        direction = self.view_combo.currentData()
        if direction is not None and self._image_data is not None:
            self._orient_camera(direction)
            self._render_scene()
            self.cameraMoved.emit()

    def _orient_camera(self, view, *, fit=False) -> None:
        if self._image_data is None:
            return
        axis, sign = view
        matrix = self._image_data.GetDirectionMatrix()
        unit = np.array([matrix.GetElement(i, axis) for i in range(3)])
        up = [matrix.GetElement(i, 1 if axis == 2 else 2) for i in range(3)]
        camera = self.renderer.GetActiveCamera()
        if fit:
            bounds = np.array(self._image_data.GetBounds()).reshape(3, 2)
            center = bounds.mean(axis=1)
            distance = max(float(np.linalg.norm(bounds[:, 1] - bounds[:, 0])), 1e-12)
            camera.SetFocalPoint(*center)
        else:
            center = np.asarray(camera.GetFocalPoint())
            distance = camera.GetDistance()
        camera.SetPosition(*(center + sign * distance * unit))
        camera.SetViewUp(*up)
        if fit:
            self.renderer.ResetCamera()
        else:
            self.renderer.ResetCameraClippingRange()

    def _projection_changed(self) -> None:
        self.renderer.GetActiveCamera().SetParallelProjection(bool(self.projection_combo.currentData()))
        self.renderer.ResetCameraClippingRange()
        self._render_scene()
        self.cameraMoved.emit()

    def _annotation_color(self):
        light = sum(value * weight for value, weight in zip(self._background, (0.2126, 0.7152, 0.0722)))
        return (0.09, 0.09, 0.12) if light > 0.55 else (0.94, 0.94, 0.98)

    def _background_changed(self) -> None:
        color = self.background_combo.currentData()
        if color is None:
            selected = QColorDialog.getColor(QColor.fromRgbF(*self._background), self, "三维背景色")
            color = selected.getRgbF()[:3] if selected.isValid() else self._background
        self._set_background(color)
        self._render_scene()
        self.canvas.update()

    def _set_background(self, color) -> None:
        self._background = tuple(color)
        self.renderer.SetBackground(*self._background)
        index = self.background_combo.findData(self._background)
        self.background_combo.setCurrentIndex(index if index >= 0 else self.background_combo.count() - 1)
        self._set_annotation_colors()

    def _set_annotation_colors(self) -> None:
        for bar in (self._scalar_bar, self._streamlines_scalar_bar):
            if bar is None:
                continue
            for property_ in (bar.GetTitleTextProperty(), bar.GetLabelTextProperty(),
                              bar.GetAnnotationTextProperty()):
                property_.SetColor(*self._annotation_color())

    def _reset_camera(self) -> None:
        self._set_default_camera()
        self._camera_initialised = True
        self._render_scene()
        self.cameraMoved.emit()

    def camera_state(self) -> dict:
        return self._camera_payload()

    def apply_camera_state(self, payload: dict) -> None:
        camera = self.renderer.GetActiveCamera()
        camera.SetPosition(*payload.get("position", camera.GetPosition()))
        camera.SetFocalPoint(*payload.get("focal_point", camera.GetFocalPoint()))
        camera.SetViewUp(*payload.get("view_up", camera.GetViewUp()))
        if payload.get("parallel_scale"):
            camera.SetParallelScale(float(payload["parallel_scale"]))
        if payload.get("view_angle"):
            camera.SetViewAngle(float(payload["view_angle"]))
        if "parallel_projection" in payload:
            control = self.projection_combo
            blocked = control.blockSignals(True)
            control.setCurrentIndex(int(bool(payload["parallel_projection"])))
            control.blockSignals(blocked)
            camera.SetParallelProjection(bool(payload["parallel_projection"]))
        direction = payload.get("direction")
        index = self.view_combo.findData(tuple(direction)) if direction is not None else 0
        self.view_combo.setCurrentIndex(max(0, index))
        self.renderer.ResetCameraClippingRange()
        self._render_scene()

    def _slices_changed(self) -> None:
        for slider, label in ((self.x_slider, self.x_label), (self.y_slider, self.y_label),
                              (self.z_slider, self.z_label)):
            label.setText(str(slider.value()))
        if self.mode_combo.currentData() in ("slices", "yz"):
            self._render_current()

    def _show_mode_controls(self) -> None:
        mode = self.mode_combo.currentData()
        self.slice_controls.setVisible(mode in ("slices", "yz"))
        self.clip_controls.setVisible(mode == "volume")

    def _show_colored_pores(self) -> None:
        index = self.variable_combo.findData(self._pore_field)
        if index < 0:
            return
        for combo, selection in ((self.mode_combo, self.mode_combo.findData("volume")),
                                 (self.class_combo, 0), (self.variable_combo, index)):
            blocked = combo.blockSignals(True)
            combo.setCurrentIndex(selection)
            combo.blockSignals(blocked)
        self._render_current()

    def _apply_volume_clips(self) -> None:
        mappers = tuple(mapper for mapper in (self._volume_mapper, self._streamlines_mapper)
                        if mapper is not None)
        for mapper in mappers:
            mapper.RemoveAllClippingPlanes()
        if not mappers or self.mode_combo.currentData() != "volume" or self._image_data is None:
            return
        direction = self._image_data.GetDirectionMatrix()
        for axis, (slider, _) in enumerate(self.clip_axes):
            cut = slider.value()
            if not cut:
                continue
            position = [0., 0., 0.]
            position[axis] = (cut - 0.5) / self._display_stride
            point = [0., 0., 0.]
            self._image_data.TransformContinuousIndexToPhysicalPoint(position, point)
            plane = self._vtk.vtkPlane()
            plane.SetOrigin(*point)
            plane.SetNormal(*(direction.GetElement(i, axis) for i in range(3)))
            for mapper in mappers:
                mapper.AddClippingPlane(plane)

    def _clip_changed(self) -> None:
        for slider, label in self.clip_axes:
            label.setText(str(slider.value()))
        self._apply_volume_clips()
        self._render_scene()

    # ---------------------------------------------------------------- picking
    def probe_at(self, x: float, y: float) -> None:
        if self._image_data is None or self._array_data is None:
            return
        widget_size = self.canvas.size()
        image = self.canvas._image
        if image.isNull():
            return
        scale_w = image.width() / max(1, widget_size.width())
        scale_h = image.height() / max(1, widget_size.height())
        offset_x = (widget_size.width() - image.width() / scale_w) / 2
        offset_y = (widget_size.height() - image.height() / scale_h) / 2
        rx = (x - offset_x) * scale_w
        ry = (y - offset_y) * scale_h
        width, height = self.render_window.GetSize()
        rx = min(max(rx, 0), width - 1)
        ry = min(max(height - 1 - ry, 0), height - 1)

        renderer = self.renderer
        renderer.SetDisplayPoint(rx, ry, 0.0)
        renderer.DisplayToWorld()
        near = np.array(renderer.GetWorldPoint())
        renderer.SetDisplayPoint(rx, ry, 1.0)
        renderer.DisplayToWorld()
        far = np.array(renderer.GetWorldPoint())
        if near[3] == 0 or far[3] == 0:
            return
        near, far = near[:3] / near[3], far[:3] / far[3]
        direction = far - near
        length = np.linalg.norm(direction)
        if length < 1e-30:
            return
        direction = direction / length
        spacing = np.array(self._image_data.GetSpacing())
        low, high = self._scalar_range
        threshold = low + 0.45 * (high - low)
        step = float(min(spacing)) * 0.5
        steps = int(min(3000, length / max(step, 1e-12)))
        shape = self._array_data.shape
        last = None
        for index in range(steps):
            point = near + direction * (index * step)
            continuous = [0., 0., 0.]
            self._image_data.TransformPhysicalPointToContinuousIndex(point, continuous)
            if self.mode_combo.currentData() == "volume" and any(
                slider.value() and coordinate * self._display_stride < slider.value() - 0.5
                for coordinate, (slider, _) in zip(continuous, self.clip_axes, strict=True)
            ):
                continue
            ijk = np.rint(continuous).astype(int)
            if np.any(ijk < 0) or np.any(ijk >= np.array(shape)):
                continue
            if self._render_values[tuple(ijk)] < low:
                continue
            value = float(self._array_data[tuple(ijk)])
            last = (tuple(int(v) for v in ijk), value, tuple(float(v) for v in point))
            if np.isfinite(value) and self._render_values[tuple(ijk)] >= threshold:
                break
        if last is None:
            self.probe.setText("射线未与数据体相交")
            return
        (i, j, k), value, world = last
        key = str(self.variable_combo.currentData() or "")
        unit = ""
        for row in variable_rows(self.context.catalog, str(self.field_combo.currentData() or "")):
            if row["key"] == key:
                unit = row["unit"]
                break
        grid_note = (f"显示网格（降采样 ×{self._display_stride}）"
                     if self._display_stride > 1 else "原生网格")
        self.probe.setText(
            f"{grid_note} i,j,k = ({i}, {j}, {k}) · 值 = {value:.16g} {unit} · "
            f"坐标 = ({world[0]:.4g}, {world[1]:.4g}, {world[2]:.4g}) m")
        self.context.notify(f"探针 i={i} j={j} k={k} · {key} = {value:.6g} {unit}")

    def _show_correspondence(self) -> None:
        from PySide6.QtWidgets import QMessageBox

        from ..core.spatial import GridGeometry, correspondence, report_text

        field_id = self.field_combo.currentData() or self._pending_field_set
        row = self.context.catalog.get_field_set(str(field_id or ""))
        if not row or not self._run_id:
            QMessageBox.information(self, "无场数据", "请先加载一个场数据集。")
            return
        run = self.context.catalog.get_run(self._run_id)
        sample_rows = (self.context.catalog.query(
            "SELECT * FROM samples WHERE id=?", (run["sample_id"],))
            if run and run["sample_id"] else [])
        if not sample_rows:
            QMessageBox.information(self, "无样品几何", "该运行未关联样品，无法比较 CT 网格。")
            return
        try:
            sample = sample_rows[0]
            source = GridGeometry(
                tuple(json.loads(sample["shape_json"])),
                tuple(json.loads(sample["spacing_json"])),
                tuple(json.loads(sample["origin_json"] or "null") or (0.0, 0.0, 0.0)))
            target = GridGeometry(
                tuple(json.loads(row["shape_json"])),
                tuple(json.loads(row["spacing_json"] or "null") or (1.0, 1.0, 1.0)),
                tuple(json.loads(row["origin_json"] or "null") or (0.0, 0.0, 0.0)))
        except (TypeError, ValueError):
            QMessageBox.warning(self, "几何信息不完整", "样品或场数据缺少形状/体元/原点元数据。")
            return
        result = correspondence(source, target)
        dialog = QMessageBox(self)
        dialog.setWindowTitle("多尺度空间对应检查")
        dialog.setText(report_text(result))
        dialog.exec()

    def _save_screenshot(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "保存三维截图", str(Path.home() / "frreact_view3d.png"), "PNG (*.png)")
        if not path:
            return
        self.render_window.Render()
        frame = self._vtk.vtkWindowToImageFilter()
        frame.SetInput(self.render_window)
        frame.SetScale(2)
        frame.Update()
        writer = self._vtk.vtkPNGWriter()
        writer.SetFileName(path)
        writer.SetInputConnection(frame.GetOutputPort())
        writer.Write()
        self.context.notify(f"已保存截图：{path}")


def _lookup_table(vtk, name: str):
    table = vtk.vtkLookupTable()
    table.SetNumberOfTableValues(256)
    stops = COLORMAPS.get(name, COLORMAPS["viridis"])
    for index in range(256):
        t = index / 255
        if t < 0.5:
            a, b = stops[0], stops[1]
            local = t / 0.5
        else:
            a, b = stops[1], stops[2]
            local = (t - 0.5) / 0.5
        rgb = [a[i] + (b[i] - a[i]) * local for i in range(3)]
        table.SetTableValue(index, rgb[0], rgb[1], rgb[2], 1.0)
    table.Build()
    return table
