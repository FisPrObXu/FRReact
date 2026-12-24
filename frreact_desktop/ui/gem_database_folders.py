"""Local GEM-Selektor directory bookmarks. Listing names never opens records."""
from pathlib import Path

from PySide6.QtCore import Qt, QSettings
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFileDialog,
    QHBoxLayout, QLabel, QPushButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout)


def families(directory):
    """Group matching stems for display only. Verification is source-specific."""
    result = {}
    for path in Path(directory).iterdir():
        fields = path.name.split(".")
        if len(fields) < 3 or fields[-1].lower() not in ("ndx", "pdb"):
            continue
        key = ".".join(fields[1:3]) if fields[1] == "3rdparty" else fields[1]
        result.setdefault(key, {}).setdefault(path.stem, set()).add(fields[-1])
    return result


def gembase_profiles(directory):
    """Return registered GEMBASE profile ids whose exact files are present."""
    from ..core import gem_gembase as gembase
    try:
        groups = families(directory)
    except OSError:
        return []
    present = set()
    for files in groups.values():
        present.update(files)
        present.update(name + "." + ext for name, exts in files.items() for ext in exts)
    found = []
    for profile_id, profile in gembase.PROFILES.items():
        if all(stem in present and (stem + ".ndx") in present and (stem + ".pdb") in present
               for stem in profile["files"]):
            found.append(profile_id)
    return found


class GemDatabaseFolders(QDialog):
    KEY = "chemistry/gem_database_folders"

    def __init__(self, parent=None, *, settings=None):
        super().__init__(parent)
        from ..core.gem_source_registry import discover_mines_directory
        self.settings = settings if settings is not None else QSettings("FRReact", "Desktop")
        self.setWindowTitle("GEM-Selektor · 本地数据库目录")
        self.resize(810, 520)
        box = QVBoxLayout(self)
        self.bound = getattr(parent, "plan", None) is not None
        row = QHBoxLayout()
        box.addLayout(row)
        self.paths = QComboBox()
        self.paths.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        row.addWidget(self.paths, 1)
        for text, action in (("登记目录…", self.browse), ("移除登记", self.forget),
                             ("重新扫描", self.refresh)):
            button = QPushButton(text)
            row.addWidget(button)
            button.clicked.connect(action)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["库名 / 文件组", "文件对", "建模能力"])
        self.tree.setColumnWidth(0, 350)
        self.tree.setStyleSheet("QTreeWidget::item { padding: 4px 0; }")
        self.tree.setColumnWidth(1, 90)
        box.addWidget(self.tree, 1)
        self.note = QLabel()
        self.note.setWordWrap(True)
        box.addWidget(self.note)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.choose = buttons.button(QDialogButtonBox.Ok)
        self.choose.setText("选择数据库")
        self.tree.itemSelectionChanged.connect(self._selection_changed)
        buttons.button(QDialogButtonBox.Cancel).setText("返回")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        box.addWidget(buttons)
        saved = self.settings.value(self.KEY, None)
        if saved is None:
            defaults = (discover_mines_directory(),
                        Path(__file__).resolve().parents[2]/"reference/GEMSGUI/Resources/DB.default")
            saved = list(dict.fromkeys(str(p) for p in defaults if p and p.is_dir()))
        if isinstance(saved, list):
            self.paths.addItems([s for s in saved if isinstance(s, str)])
        self.paths.currentIndexChanged.connect(self.refresh)
        self.refresh()

    def persist(self):
        self.settings.setValue(self.KEY, [self.paths.itemText(i) for i in range(self.paths.count())])
        self.settings.sync()
        if self.settings.status() != QSettings.NoError:
            self.note.setText("目录路径未能保存到桌面设置。本次选择仍可使用。")

    def browse(self):
        path = QFileDialog.getExistingDirectory(self, "选择含 .ndx 和 .pdb 的数据库目录")
        if path:
            if self.paths.findText(path) < 0:
                self.paths.addItem(path)
            self.paths.setCurrentText(path)
            self.persist()

    def forget(self):
        self.paths.removeItem(self.paths.currentIndex())
        self.persist()

    def selected_source(self):
        rows = self.tree.selectedItems()
        if not rows:
            return None
        row = rows[0].parent() or rows[0]
        return row.data(0, Qt.UserRole)

    def _selection_changed(self):
        self.choose.setEnabled(bool(self.selected_source()))
        rows = self.tree.selectedItems()
        if rows:
            row = rows[0].parent() or rows[0]
            self.note.setText(row.toolTip(2) if not self.selected_source() else "")

    def refresh(self):
        self.tree.clear()
        self.choose.setEnabled(False)
        self.note.setText("请选择目录。")
        path = self.paths.currentText()
        if not path:
            return
        try:
            groups = families(path)
        except OSError as exc:
            self.note.setText(f"目录不可读，{exc}")
            return
        from ..core import gem_gembase as gembase
        available_profiles = gembase_profiles(path)
        profile_stems = {}
        for profile_id in available_profiles:
            for stem in gembase.PROFILES[profile_id]["files"]:
                profile_stems[stem] = profile_id
        first = None
        for name, files in sorted(groups.items()):
            mines = name == "3rdparty.mines"
            profile_hits = sorted({profile_stems[stem] for stem in files if stem in profile_stems})
            paired = sum(ext == {"ndx", "pdb"} for ext in files.values())
            source = None
            reason = ""
            if mines:
                source = "gems:mines"
                capability = "按分支核验"
            elif profile_hits and not self.bound:
                source = profile_hits[0]
                capability = "GEMBASE · 闭合单格"
            elif profile_hits:
                capability = "未绑定"
                reason = "当前模型未绑定此来源。"
            elif name == "THEREDA":
                capability = "仅索引核对"
                reason = "可离线核对文件和记录索引，尚未接入建模编译器。"
            elif name == "support":
                capability = "辅助文件"
                reason = "模板与脚本引用，不能单独建模。"
            elif name in ("supcrt", "psinagra2020"):
                capability = "缺少必需文件"
                reason = "请核对该发行版所需的索引和数据文件。"
            else:
                capability = "未接入"
                reason = {"psi-nagra": "此版本尚未适配。已接入的版本为 psinagra2020。"}.get(
                    name, "尚未接入该库的记录读取和体系编译。")
            row = QTreeWidgetItem(self.tree, [name, f"{paired}/{len(files)}", capability])
            for stem, ext in sorted(files.items()):
                missing = {"ndx", "pdb"} - ext
                child = QTreeWidgetItem(row, [stem, "成对" if not missing else "缺 " + ", ".join(sorted(missing))])
                child.setToolTip(0, stem)
            row.setData(0, Qt.UserRole, source)
            if source:
                if first is None or mines:
                    first = row
            else:
                for column in range(3):
                    row.setForeground(column, self.palette().placeholderText())
                    row.setToolTip(column, reason)
        if first:
            self.tree.setCurrentItem(first)
        else:
            self.note.setText("此目录没有可用的建模来源。")
