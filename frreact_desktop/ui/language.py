"""Live desktop translations. Scientific inputs and model roles keep their source values."""
from functools import lru_cache
import json
from pathlib import Path
import re

from PySide6.QtCore import (QEvent, QLibraryInfo, QObject, QSettings, QSignalBlocker,
                            Qt, QTranslator, Signal)
from PySide6.QtGui import QAction, QActionGroup
from PySide6.QtWidgets import (
    QAbstractButton, QAbstractItemView, QApplication, QComboBox, QGroupBox,
    QLabel, QLineEdit, QListWidget, QMenu, QMessageBox, QPlainTextEdit,
    QStyledItemDelegate, QTabBar, QTabWidget, QTableWidget, QTextEdit, QTreeWidget, QWidget,
)

SETTING = "ui/language"
HAN = re.compile(r"[一-龥]")
# These strings contain variable values. Match the whole sentence to keep names,
# paths, numbers and units out of the translation catalog.
MESSAGES = (
    (r"CT (\d+)  石英—伊利石观测区 · 等效原岩 (.+)", "CT {}  Observed quartz–illite zone · Equivalent protolith {}"),
    (r"阶段 (\d+)", "Stage {}"),
    (r"保留 (\d+) / 可用 (\d+)", "Selected {} of {}"),
    (r"原生包有效状态：可派发 (\d+) / 可读取 (\d+) / 共 (\d+)；当前数据源 (.+)",
     "Native packages  {} ready / {} readable / {} total  ·  Source {}"),
    (r"化学更新累计 (\d+) 次，本阶段 (\d+) 次  ·  第 (\S+) 至 (\S+) 天（(\S+) 天），输运 (\d+) 子步  ·  进水量为步初孔容的 (\S+) 倍",
     "Chemical updates {} total, {} this stage  ·  Days {} to {} ({} d)  ·  {} transport steps  ·  Inflow {} initial pore volumes"),
    (r"永久删除 1 条计算的全部结果？", "Permanently delete all results for this run?"),
    (r"负载估计 (\d+)/(\d+) 核可用 · 可用内存 (\S+) GB",
     "Available resources  {} of {} cores · {} GB memory"),
    (r"研究队列 · (.+?)    运行 (\d+) 项    使用 (\d+) 个 MPI 进程    下一项 暂无就绪任务",
     "Research queue · {}    Running {}    MPI ranks {}    No tasks ready"),
    (r"研究队列 · (.+?)    运行 (\d+) 项    使用 (\d+) 个 MPI 进程    下一项 (.+)",
     "Research queue · {}    Running {}    MPI ranks {}    Next {}"),
    (r"永久删除 (\d+) 条计算的全部结果？", "Permanently delete all results for {} runs?"),
    (r"共 (\d+) 个文件，约 (.+)。删除后无法恢复或续算。",
     "{} files, about {}. Deletion is permanent. These runs cannot be resumed."),
    (r"已永久删除 (\d+) 条计算的全部结果，共 (\d+) 个文件",
     "Permanently deleted all results for {} run(s), including {} files."),
    (r"已取消 (\d+) 条任务，计算结果保留", "Cancelled {} task(s). Existing results were kept."),
    (r"计算 (.+) 处于 (\w+)，仍有执行或恢复任务。",
     "Run {} is {}. Execution or recovery is still pending."),
    (r"计算 (.+) 正在由服务使用，无法删除。", "Run {} is in use by a service. Deletion blocked."),
    (r"计算 (.+) 仍是其他计算的父态，请先处理依赖。", "Other runs depend on the state of run {}."),
    (r"分析方案或视图模板仍引用计算 (.+)。", "An analysis or view template still references run {}."),
    (r"模型修订或实验仍使用计算 (.+)，请先处理依赖。", "A model revision or experiment still uses run {}."),
    (r"其他计算仍引用工单或检查点 (.+)。", "Another run still references job or checkpoint {}."),
    (r"结果目录仍被 (.+) 使用。", "The results directory is still used by {}."),
    (r"目录内的文件仍被 (.+) 引用。", "Files in the directory are still referenced by {}."),
    (r"撤销并删除「(.+)」\[(.+)\]？", "Withdraw and delete “{}” [{}]?"),
    (r"已选 (\d+) 条计算", "Selected runs {}"),
    (r"运行：(.+ · PhreeqcRM HT · .+ yr · )持续供水情景( · Ti\(IV\))", "Run  {}Continuous supply{}"),
    (r"运行：(.+ · PhreeqcRM HT · .+ yr · )限定剂量 (.+ · Ti\(IV\))", "Run  {}Prescribed doses {}"),
    (r"(.+ · PhreeqcRM HT · .+ yr · )限定剂量 (.+ · Ti\(IV\))", "{}Prescribed doses {}"),
    (r"运行：(.*)", "Run  {}"),
    (r"(.+  ·  )([\d.eE+-]+) 天(  ·  K = \S+ m²  ·  )空间场已登记 (\d+) 项", "{}{} d{}{} spatial fields registered"),
    (r"(.+  ·  )空间场已登记 (\d+) 项", "{}{} spatial fields registered"),
    (r"(.+  ·  )归档冷读已验 (\d+) 个水域", "{}Cold restart verified for {} water domains"),
    (r"状态：(.*)", "Status  {}"),
    (r"类别：(.*)  来源：(.*)", "Category  {}  Source  {}"),
    (r"GEMS3K  ·  无在算  ·  排队 (\d+)", "GEMS3K  ·  Idle  ·  Queued {}"),
    (r"GEMS3K  ·  (.+)  ·  排队 (\d+)", "GEMS3K  ·  {}  ·  Queued {}"),
    (r"包含 (\d+) 条计算。将永久删除目录记录和以下本地文件，无法撤销。",
     "This permanently deletes catalog entries and local files for {} run(s). This cannot be undone."),
    (r"输入“delete”确认。", "Type delete to confirm."),
    (r"FRReact Desktop (.+) · 科研工作台", "FRReact Desktop {} · Research Workbench"),
    (r"当前项目 (\d+) · 总运行 (\d+) · 已完成 (\d+) · 变量 (\d+)",
     "Projects {} · Runs {} · Completed {} · Variables {}"),
    (r"归档项目\s+(\d+)", "Archived projects  {}"),
    (r"科研项目 \((\d+)\)", "Research projects ({})"),
    (r"归档项目 \((\d+)\)", "Archived projects ({})"),
    (r"(.+) · 新计算", "{} · New run"),
    (r"(.+) · 待登记", "{} · Pending"),
)
PATTERNS = [(re.compile(k), v) for k, v in MESSAGES]


@lru_cache(maxsize=1)
def catalog():
    return json.loads(Path(__file__).with_name("en.json").read_text(encoding="utf-8"))


def english(text):
    if not text or not HAN.search(text):
        return text
    return "\n".join(_line(line) for line in text.split("\n"))


@lru_cache(maxsize=4096)
def _line(line):
    value = line.strip()
    if not value or not HAN.search(value) or value.startswith(("/", "• ", "file:", "{")):
        return line
    words = catalog()
    step = re.fullmatch(r"(.+?)  ·  (\S+)  ·  第 (\d+) 步  ·  (\S+) (天|年)    (.+)", value)
    if step:
        unit='yr' if step[5]=='年' else 'd'
        return (f"{step[1]}  ·  {step[2]}  ·  Step {step[3]}  ·  {step[4]} {unit}    "
                + _line(step[6]))
    result = words.get(value)
    if result is None and "。/" in value:
        notice, path = value.split("。/", 1)
        if notice + "。" in words:
            result = words[notice + "。"] + " /" + path
    if result is None:
        for pattern, template in PATTERNS:
            match = pattern.fullmatch(value)
            if match:
                result = template.format(*match.groups())
                break
    if result is None:
        # Dynamic labels are assembled from literal fragments around data.
        # Translate only complete known phrases, never substrings of Chinese names.
        result = re.sub(r"[一-龥]+", lambda m: words.get(m[0], m[0]), value)
        if result == value:
            return line
        result = result.translate(str.maketrans({"：": ": ", "，": ", ", "。": ".",
                                                "（": " (", "）": ")", "、": ", "}))
    return line.replace(value, result, 1)


def current():
    return getattr(QApplication.instance(), "desktop_language", None)


def tr(text):
    lang = current()
    return english(text) if lang and lang.code == "en" else text


def variable_label(combo, label, key):
    """Set translated popup text while preserving the variable key and units."""
    role=Qt.UserRole+64
    combo.addItem(tr(label),key)
    index=combo.count()-1
    combo.setItemData(index,label,role)
    combo.setItemData(index,tr(label),Qt.ToolTipRole)
    combo.setProperty("variableLabels",True)


def _refresh_variables(code):
    for widget in QApplication.allWidgets():
        if isinstance(widget,QComboBox) and widget.property("variableLabels"):
            with QSignalBlocker(widget):
                for i in range(widget.count()):
                    original=widget.itemData(i,Qt.UserRole+64)
                    if original:
                        widget.setItemText(i,tr(original))
                        widget.setItemData(i,tr(original),Qt.ToolTipRole)


class DisplayDelegate(QStyledItemDelegate):
    """Translate view labels at paint time. Sorting, editing and exports keep their data."""
    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        if not option.text or not HAN.search(option.text):
            return
        view = self.parent()
        if isinstance(view, QTreeWidget):
            ref = index.data(Qt.UserRole)
            if isinstance(ref, (tuple, list)) and ref and ref[0] not in ("group", "category"):
                return
        if isinstance(view, QTableWidget):
            if (view.editTriggers() != QAbstractItemView.NoEditTriggers
                    and index.flags() & Qt.ItemIsEditable):
                return
            if index.column() in (view.property("dataColumns") or []):
                # Only translate the generated suffix. Keep specimen names intact.
                ending=" · 持续供水情景 · Ti(IV)"
                if " · PhreeqcRM HT · " in option.text and option.text.endswith(ending):
                    option.text=option.text[:-len(ending)]+tr(ending)
                elif " · PhreeqcRM HT · " in option.text and " · 限定剂量 " in option.text:
                    option.text=tr(option.text)
                return
        option.text = tr(option.text)


def _render(obj, prop, value, setter, en):
    # Qt stores the rendered text on these controls. Retain its precise source
    # (including accelerators) and discard it as soon as the application updates it.
    previous = obj.property(prop)
    original = previous[0] if previous and previous[1] == value else value
    rendered = english(original) if en else original
    if value != rendered:
        obj.setProperty(prop, [original, rendered] if en else None)
        setter(rendered)
    elif previous and previous[1] != value:
        obj.setProperty(prop, None)


class DesktopLanguage(QObject):
    changed = Signal(str)

    def __init__(self, app, settings):
        super().__init__(app)
        self.settings = settings
        self.code = "zh_CN" if settings.value(SETTING) == "zh_CN" else "en"
        self.busy = False
        self.qt_zh = QTranslator(self)
        self.qt_zh.load("qtbase_zh_CN", QLibraryInfo.path(QLibraryInfo.TranslationsPath))
        if self.code == "zh_CN":
            app.installTranslator(self.qt_zh)
        app.installEventFilter(self)

    def add_menu(self, menu):
        sub = menu.addMenu("界面语言 / Language")
        group = QActionGroup(sub)
        for code, title in (("zh_CN", "简体中文"), ("en", "English")):
            action = sub.addAction(title)
            action.setObjectName("language_" + code)
            action.setCheckable(True)
            action.setData(code)
            action.setChecked(self.code == code)
            group.addAction(action)
        group.triggered.connect(lambda action: self.select(action.data()))
        return sub

    def select(self, code):
        if code not in ("en", "zh_CN") or self.code == code:
            return
        self.code = code
        self.settings.setValue(SETTING, code)
        self.settings.sync()
        app = QApplication.instance()
        if code == "en":
            app.removeTranslator(self.qt_zh)
        else:
            app.installTranslator(self.qt_zh)
        for window in app.topLevelWidgets():
            self.refresh(window)
        _refresh_variables(code)
        self.changed.emit(code)

    def refresh(self, window):
        if self.busy:
            return
        self.busy = True
        try:
            for action in window.findChildren(QAction):
                self._apply(action)
            self._apply(window)
            for widget in window.findChildren(QWidget):
                self._apply(widget)
        finally:
            self.busy = False

    def _apply(self, obj):
        en = self.code == "en"
        if isinstance(obj, QAction) and obj.objectName().startswith("language_"):
            obj.setChecked(obj.data() == self.code)
            return
        if obj.property("keepOriginalText"):
            return
        if isinstance(obj, (QAction, QAbstractButton, QLabel)):
            _render(obj, "_langText", obj.text(), obj.setText, en)
        if isinstance(obj, (QMenu, QGroupBox)):
            _render(obj, "_langTitle", obj.title(), obj.setTitle, en)
        if isinstance(obj, QWidget) and obj.windowTitle():
            _render(obj, "_langWindow", obj.windowTitle(), obj.setWindowTitle, en)
        if isinstance(obj, (QAction, QWidget)) and obj.toolTip():
            _render(obj, "_langTip", obj.toolTip(), obj.setToolTip, en)
        if isinstance(obj, (QLineEdit, QPlainTextEdit, QTextEdit, QComboBox)):
            _render(obj, "_langHint", obj.placeholderText(), obj.setPlaceholderText, en)
        if isinstance(obj, QMessageBox):
            _render(obj, "_langMessage", obj.text(), obj.setText, en)
            _render(obj, "_langInfo", obj.informativeText(), obj.setInformativeText, en)
        if isinstance(obj, QTabBar):
            parent = obj.parentWidget()
            for i in range(obj.count()):
                # The page identity survives reordering and closing adjacent tabs.
                page = parent.widget(i) if isinstance(parent, QTabWidget) else None
                _render(page or obj, "_langTab" if page else "_langTab%d" % i, obj.tabText(i),
                        lambda text: obj.setTabText(i, text), en)
        if isinstance(obj, (QTableWidget, QTreeWidget)):
            with QSignalBlocker(obj):
                for i in range(obj.columnCount()):
                    if isinstance(obj, QTreeWidget):
                        item = obj.headerItem()
                        if item:
                            _render(obj, "_langHead%d" % i, item.text(i),
                                    lambda text: item.setText(i, text), en)
                    else:
                        item = obj.horizontalHeaderItem(i)
                        if item:
                            _render(obj, "_langHead%d" % i, item.text(), item.setText, en)
        if isinstance(obj, (QComboBox, QTableWidget, QTreeWidget, QListWidget)):
            delegate = obj.itemDelegate()
            if en and delegate and (type(delegate) is QStyledItemDelegate
                                    or delegate.metaObject().className() == "QComboMenuDelegate"):
                obj.setItemDelegate(DisplayDelegate(obj))
            if isinstance(obj, QComboBox):
                if hasattr(obj, "setLabelDrawingMode") and isinstance(obj.itemDelegate(), DisplayDelegate):
                    obj.setLabelDrawingMode(obj.LabelDrawingMode.UseDelegate if en
                                            else obj.LabelDrawingMode.UseStyle)
            else:
                obj.viewport().update()
        if isinstance(obj, QPlainTextEdit) and obj.isReadOnly() and obj.property("translateReport"):
            if not obj.property("_langConnected"):
                obj.textChanged.connect(self._report)
                obj.setProperty("_langConnected", True)
            with QSignalBlocker(obj):
                _render(obj, "_langReport", obj.toPlainText(), obj.setPlainText, en)

    def _report(self):
        if not self.busy:
            self._apply(self.sender())

    def eventFilter(self, obj, event):
        if self.busy or self.code != "en":
            return False
        kind = event.type()
        if kind not in (QEvent.Show, QEvent.LayoutRequest, QEvent.WindowTitleChange,
                        QEvent.ActionAdded, QEvent.ToolTip):
            return False
        if not isinstance(obj, QWidget):
            return False
        self.busy = True
        try:
            if kind == QEvent.ActionAdded:
                self._apply(event.action())
            elif kind == QEvent.LayoutRequest:
                for child in obj.children():
                    if isinstance(child, (QLabel, QAbstractButton, QGroupBox, QTabBar)):
                        self._apply(child)
            else:
                self._apply(obj)
                if isinstance(obj, QMenu):
                    for action in obj.actions():
                        self._apply(action)
        finally:
            self.busy = False
        return False


def install(app, settings=None):
    if current() is None:
        app.desktop_language = DesktopLanguage(app, settings or QSettings("FRReact", "Desktop"))
    return app.desktop_language
