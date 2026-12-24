"""Explicitly distinguish file deletion from removing a read-only entry."""
import sqlite3
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMessageBox,
    QPlainTextEdit, QPushButton, QVBoxLayout,
)
from ..core.removal import apply, plan, restore


DELETE_TOKEN = "delete"


def _volume(items):
    size = sum(i.size for i in items)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{size} B"
        size /= 1024


class ResultDeletionDialog(QDialog):
    """Keep every selected directory visible for inspection, including long request hashes."""
    def __init__(self, parent, items):
        super().__init__(parent)
        self.setWindowTitle("永久删除计算结果")
        self.setMinimumWidth(460)
        self.resize(560, 370)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22,20,22,18)
        layout.setSpacing(12)
        head = QLabel(f"永久删除 {len(items)} 条计算的全部结果？")
        font = head.font()
        font.setPointSizeF(max(13, font.pointSizeF()+2))
        font.setBold(True)
        head.setFont(font)
        layout.addWidget(head)
        layout.addWidget(QLabel(f"共 {sum(i.files for i in items)} 个文件，约 {_volume(items)}。删除后无法恢复或续算。"))
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setAccessibleName("将永久删除的计算及文件位置")
        self.details.setPlainText("\n\n".join(
            "\n".join([f"{i.title}  [{i.key}]", *(str(p) for p in i.targets)])
            for i in items))
        layout.addWidget(self.details,1)
        scope = QLabel("删除结果场、端点、检查点、日志、失败记录、工单目录及专属缓存。\n"
                       "保留原始样品、模型、实验设计和其他计算。")
        scope.setWordWrap(True)
        layout.addWidget(scope)
        if any(i.paused for i in items):
            layout.addWidget(QLabel("所选暂停任务将一并取消，无法再从检查点恢复。"))
        prompt = QLabel("输入 delete 确认此操作")
        self.confirmation = QLineEdit()
        self.confirmation.setProperty("latinOnly", True)
        prompt.setBuddy(self.confirmation)
        layout.addWidget(prompt)
        layout.addWidget(self.confirmation)
        actions = QHBoxLayout()
        actions.addStretch()
        cancel = QPushButton("取消")
        cancel.setAutoDefault(False)
        cancel.clicked.connect(self.reject)
        actions.addWidget(cancel)
        self.remove = QPushButton("永久删除")
        self.remove.setAutoDefault(False)
        self.remove.setEnabled(False)
        self.remove.setStyleSheet("QPushButton:enabled {color:white; background:#b42318; "
                                  "border:1px solid #912018; border-radius:4px; padding:6px 16px;}"
                                  "QPushButton:hover:enabled {background:#912018;}")
        self.remove.clicked.connect(self.accept)
        self.confirmation.textChanged.connect(lambda text: self.remove.setEnabled(text == DELETE_TOKEN))
        actions.addWidget(self.remove)
        layout.addLayout(actions)
        self.confirmation.setFocus()


def confirm_delete(parent, context, kind, keys):
    if not keys:
        context.notify("请先选择要删除的计算。")
        return
    service = context.project_service
    try:
        items = [plan(service,kind,key,allow_paused=(kind=="run")) for key in keys]
        if kind == "run" and not all(i.owned for i in items):
            blocked = "、".join(i.title for i in items if not i.owned)
            raise ValueError(f"无法永久删除以下计算的全部结果。\n{blocked}\n"
                             "包含外部、受保护或无法确认归属的文件。本次未删除或隐藏任何记录。")
        if len({i.owned for i in items})>1:
            raise ValueError("所选项目含两种删除范围。请将本地数据与导入记录分开选择。")
        names = "\n".join(f"• {i.title}  [{i.key}]" for i in items)
        number = sum(len(i.runs) for i in items)
        noun = "项目" if kind=="project" else "计算"
        if kind == "run" and (any(i.route or i.paused or i.extras for i in items) or len(items)>3):
            dialog = ResultDeletionDialog(parent, items)
            if dialog.exec() != QDialog.Accepted or dialog.confirmation.text() != DELETE_TOKEN:
                return
        elif items[0].owned:
            paths = "\n".join(str(i.path) for i in items if i.path)
            token = DELETE_TOKEN
            text,ok = QInputDialog.getText(parent, "永久删除本地"+noun,
                f"{names}\n包含 {number} 条计算。将永久删除目录记录和以下本地文件，无法撤销。\n"
                f"{paths or '没有独立输出目录'}\n输入“{token}”确认。")
            if not ok or text != token:
                return
        elif QMessageBox.question(parent, "从工作台移除"+noun,
                f"{names}\n涉及 {number} 条计算。导入、外部或受保护的数据仅从本工作台移除。"
                "保留原文件、计算证据和恢复点。重新扫描后仍不显示。"
                "可在“项目 → 恢复已移除的项目、实验或计算”找回。\n确认移除？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        apply(service,items)
    except (ValueError,OSError,RuntimeError,sqlite3.Error) as exc:
        QMessageBox.warning(parent,"删除未完成",str(exc))
        return
    if kind=="project" and context.current_project_id in keys:
        context.set_project("")
    if any(context.current_run_id in i.runs for i in items):
        context.current_run_id = context.current_field_set_id = ""
    context.changed()
    if kind == "run":
        context.notify(f"已永久删除 {number} 条计算的全部结果，共 {sum(i.files for i in items)} 个文件")
    else:
        context.notify(f"{'已永久删除' if items[0].owned else '已从工作台移除'} {len(items)} 项")


def restore_entry(parent,context):
    cat = context.catalog
    records = cat.query("SELECT * FROM desktop_removed ORDER BY removed_at DESC")
    if not records:
        QMessageBox.information(parent, "恢复移除记录", "当前没有已移除的导入记录。")
        return
    kinds = {"project": "项目", "run": "计算", "experiment": "实验矩阵", "scenario": "方案",
             "prepared_design": "待登记计划"}
    labels = [f"{kinds.get(r['kind'], r['kind'])} · {r['title']} [{r['object_id']}]" for r in records]
    name, ok = QInputDialog.getItem(parent, "恢复移除记录", "选择要重新显示的记录", labels, 0, False)
    if ok and name:
        r = records[labels.index(name)]
        restore(cat,r["kind"],r["object_id"])
        context.changed()
        context.notify("已恢复记录。如所属项目也被移除，请一并恢复项目。")


def confirm_design_delete(parent, context, selected):
    from ..core.design_removal import inspect_design, apply_designs

    if not selected:
        return
    try:
        items = [inspect_design(context.catalog, kind, key) for kind, key in selected]
        permanent = [i for i in items if i.permanent]
        saved = [i for i in items if not i.permanent]
        lines = []
        if any(i.last_branch for i in items):
            lines.append("这是最后一个方案，将同时删除所属实验矩阵。")
        if permanent:
            lines.append("永久删除以下本地实验设计及其分支")
            lines.extend("• " + i.title for i in permanent)
        if saved:
            lines.append("以下计划有来源记录或引用，仅从工作台移除，可恢复")
            lines.extend("• " + i.title for i in saved)
        lines.append("保留模型、输入、计算任务、结果和检查点。确认继续？")
        if QMessageBox.question(parent, "删除实验设计", "\n".join(lines),
                                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        apply_designs(context.catalog, items)
    except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
        QMessageBox.warning(parent, "删除未完成", str(exc))
        return
    context.changed()
    context.notify(f"已删除 {len(permanent)} 项设计，移除 {len(saved)} 项工作台记录")
