"""Per-view color bars and streamline appearance for the 3D workspace."""
from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QColorDialog, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton,
    QSpinBox, QVBoxLayout,
)


def _percent(low, high, decimals=0):
    spin = QDoubleSpinBox()
    spin.setDecimals(decimals)
    spin.setRange(low, high)
    spin.setSuffix(" %")
    spin.setKeyboardTracking(False)
    return spin


def _restore_number(spin, data, key, default):
    value = data.get(key)
    if type(value) not in (float, int) or not spin.minimum() <= value <= spin.maximum():
        value = default
    spin.setValue(int(value) if isinstance(spin, QSpinBox) else value)


class ColorBarEditor(QGroupBox):
    """Percentages refer to the rendered viewport, including in saved images."""

    def __init__(self, title, orientation, x, y, width, height, labels, font_size):
        super().__init__(title)
        self.setCheckable(True)
        self.orientation = QComboBox()
        self.orientation.addItem("纵向", "vertical")
        self.orientation.addItem("横向", "horizontal")
        self.left_pct, self.bottom_pct = _percent(0, 100, 1), _percent(0, 100, 1)
        self.width_pct, self.height_pct = _percent(5, 100, 1), _percent(5, 100, 1)
        self.labels = QSpinBox()
        self.labels.setRange(2, 12)
        self.font_size = QSpinBox()
        self.font_size.setRange(6, 36)
        self.defaults = orientation, x, y, width, height, labels, font_size
        form = QFormLayout(self)
        form.addRow("排列", self.orientation)
        form.addRow("距左边", self.left_pct)
        form.addRow("距底边", self.bottom_pct)
        form.addRow("宽度", self.width_pct)
        form.addRow("高度", self.height_pct)
        form.addRow("刻度数", self.labels)
        form.addRow("字号", self.font_size)
        self.width_pct.valueChanged.connect(lambda w: self.left_pct.setMaximum(100 - w))
        self.height_pct.valueChanged.connect(lambda h: self.bottom_pct.setMaximum(100 - h))
        self.orientation.currentIndexChanged.connect(self._rotate)

    def _rotate(self):
        width, height = self.width_pct.value(), self.height_pct.value()
        self.width_pct.setValue(height)
        self.height_pct.setValue(width)

    def payload(self):
        return dict(visible=self.isChecked(), orientation=self.orientation.currentData(),
                    x_pct=self.left_pct.value(), y_pct=self.bottom_pct.value(),
                    width_pct=self.width_pct.value(), height_pct=self.height_pct.value(),
                    labels=self.labels.value(), font_size=self.font_size.value())

    def restore(self, data):
        data = data if isinstance(data, dict) else {}
        orientation, x, y, width, height, labels, font_size = self.defaults
        self.setChecked(data.get("visible") is not False)
        with QSignalBlocker(self.orientation):
            selected = data.get("orientation")
            if selected not in ("vertical", "horizontal"):
                selected = orientation
            self.orientation.setCurrentIndex(self.orientation.findData(selected))
        # Set sizes before offsets so each valid position can be restored.
        _restore_number(self.width_pct, data, "width_pct", width)
        _restore_number(self.height_pct, data, "height_pct", height)
        _restore_number(self.left_pct, data, "x_pct", x)
        _restore_number(self.bottom_pct, data, "y_pct", y)
        _restore_number(self.labels, data, "labels", labels)
        _restore_number(self.font_size, data, "font_size", font_size)

    def configure(self, bar):
        bar.SetVisibility(self.isChecked())
        if self.orientation.currentData() == "horizontal":
            bar.SetOrientationToHorizontal()
            # With a fixed font VTK's vertical padding crowds the two
            # text rows on a horizontal bar.
            bar.SetTextPad(0)
        else:
            bar.SetOrientationToVertical()
            bar.SetTextPad(8)
        bar.SetPosition(self.left_pct.value() / 100, self.bottom_pct.value() / 100)
        bar.SetWidth(self.width_pct.value() / 100)
        bar.SetHeight(self.height_pct.value() / 100)
        bar.SetNumberOfLabels(self.labels.value())
        bar.SetUnconstrainedFontSize(True)
        for text in (bar.GetTitleTextProperty(), bar.GetLabelTextProperty(),
                     bar.GetAnnotationTextProperty()):
            text.SetFontSize(self.font_size.value())
            text.ItalicOff()
            text.ShadowOff()


class PlotStyleDialog(QDialog):
    applied = Signal()

    def __init__(self, parent, colormaps, *, comparison=False):
        super().__init__(parent)
        self.setWindowTitle("色标与流线")
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("按画面百分比设置色标左下角的位置和尺寸。取消勾选可隐藏色标。"))
        bars = QHBoxLayout()
        self.main_bar = ColorBarEditor("主图色标", "vertical", 79 if comparison else 82,
                                       16, 18 if comparison else 15, 64, 5,
                                       12 if comparison else 15)
        self.flow_bar = ColorBarEditor("流线速度色标", "horizontal", 4, 1.2, 52, 8, 4, 12)
        bars.addWidget(self.main_bar)
        bars.addWidget(self.flow_bar)
        layout.addLayout(bars)

        group = QGroupBox("流线样式")
        layout.addWidget(group)
        grid = QGridLayout(group)
        self.palette_combo = QComboBox()
        self.palette_combo.addItem("速度渐变（默认）", "darcy")
        for name in colormaps:
            self.palette_combo.addItem(name, name)
        self.palette_combo.addItem("单色", "solid")
        self.palette_combo.currentIndexChanged.connect(
            lambda: self.flow_bar.setEnabled(self.palette_combo.currentData() != "solid"))
        self.color_button = QPushButton()
        self.color_button.setToolTip("选色后切换为单色流线。")
        self.color_button.clicked.connect(self._choose_color)
        self.thickness = _percent(10, 500)
        self.opacity = _percent(0, 100)
        self.arrows = QCheckBox("显示流向箭头")
        self.arrows.setToolTip("箭头仅用于从当前场追踪的流线。")
        self.arrow_size = _percent(10, 500)
        self.arrows.toggled.connect(self.arrow_size.setEnabled)
        for index, (title, control) in enumerate((
                ("着色方式", self.palette_combo), ("单色 / 缺省色", self.color_button),
                ("线宽倍率", self.thickness), ("不透明度", self.opacity),
                (None, self.arrows), ("箭头大小", self.arrow_size))):
            row, col = index // 2, 2 * (index % 2)
            if title:
                grid.addWidget(QLabel(title), row, col)
                grid.addWidget(control, row, col + 1)
            else:
                grid.addWidget(control, row, col, 1, 2)
        grid.addWidget(QLabel("无可用速度时使用单色。单色流线不显示速度色标。"), 3, 0, 1, 4)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel |
                                   QDialogButtonBox.Apply | QDialogButtonBox.RestoreDefaults)
        layout.addWidget(buttons)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.Apply).clicked.connect(self._apply)
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(lambda: self.restore({}))
        self.accepted.connect(self._apply)
        self.rejected.connect(lambda: self.restore(self._previous))
        self.restore({})
        self._previous = self.payload()

    def edit(self):
        self._previous = self.payload()
        self.open()

    def _apply(self):
        if self.payload() != self._previous:
            self._previous = self.payload()
            self.applied.emit()

    def _choose_color(self):
        color = QColorDialog.getColor(self.color, self, "流线颜色")
        if color.isValid():
            self._set_color(color)
            self.palette_combo.setCurrentIndex(self.palette_combo.findData("solid"))

    def _set_color(self, color):
        self.color = color
        swatch = QPixmap(24, 16)
        swatch.fill(color)
        self.color_button.setIcon(QIcon(swatch))
        self.color_button.setText(color.name())

    def payload(self):
        return dict(main_bar=self.main_bar.payload(), flow_bar=self.flow_bar.payload(),
                    palette=self.palette_combo.currentData(), color=self.color.name(),
                    thickness_pct=self.thickness.value(), opacity_pct=self.opacity.value(),
                    arrows=self.arrows.isChecked(), arrow_size_pct=self.arrow_size.value())

    def restore(self, data):
        data = data if isinstance(data, dict) else {}
        self.main_bar.restore(data.get("main_bar"))
        self.flow_bar.restore(data.get("flow_bar"))
        self.palette_combo.setCurrentIndex(max(0, self.palette_combo.findData(str(data.get("palette")))))
        color = QColor(str(data.get("color")))
        self._set_color(color if color.isValid() else QColor("#ff9e33"))
        _restore_number(self.thickness, data, "thickness_pct", 100)
        _restore_number(self.opacity, data, "opacity_pct", 100)
        self.arrows.setChecked(data.get("arrows") is not False)
        _restore_number(self.arrow_size, data, "arrow_size_pct", 100)
