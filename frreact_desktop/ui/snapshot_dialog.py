"""Manage committed CT field exports from the same project as the selected run."""
from pathlib import Path
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (QDialog,QDialogButtonBox,QFormLayout,QLabel,QLineEdit,
                               QMessageBox,QPushButton,QVBoxLayout)
from .language import current
from ..core import ct_snapshots as api


def tr(en,zh):
    return zh if getattr(current(),'code','en')=='zh_CN' else en


def snapshots(parent,task,*,now=False):
    cat=parent.context.catalog
    try:
        if now:
            ident=api.current(cat,task)
            row=cat.get_field_set(ident)
            parent.context.changed()
            parent.context.open_tab('run',{'run_id':task})
            parent.context.notify(tr('Field available','已保存场数据')+f" · {row['stage']} · {row['time_s']/api.DAY:.9g} d")
            return
        row=cat.get_run(task)
        dialog=QDialog(parent)
        dialog.setWindowTitle(tr('Field snapshots','场快照'))
        layout=QVBoxLayout(dialog)
        info=QLabel(tr('Enter cumulative times from the start. Separate values with commas. Use d for days or yr for years (365.25 days). A0 and stage ends are saved automatically. Exact times can shorten a step.',
                       '请输入从起算点累计的时刻，逗号分隔。d 表示天，yr 表示年（365.25 天）。A0 和阶段终点自动保存。精确到达指定时刻可能缩短计算步长。'))
        info.setWordWrap(True)
        layout.addWidget(info)
        layout.addWidget(QLabel(task+'   ·   '+row['status']))
        last=row['accepted_s'] or 0.
        layout.addWidget(QLabel(tr('Last accepted time','已接受时刻')+f"   {last/api.DAY:.10g} d"))
        edit=QLineEdit(dialog)
        edit.setObjectName('snapshot_times')
        edit.setClearButtonEnabled(True)
        edit.setPlaceholderText('10d, 90d, 0.5yr, 1yr')
        root=Path(row['output_dir'])
        original=api.read_times(root)
        edit.setText(', '.join(api.format_time(t) for t in original if t>last))
        layout.addWidget(edit)
        allowed=row['status'] in ('PAUSED','QUEUED','DRAFT','RUNNING')
        edit.setReadOnly(not allowed)
        if row['status']=='RUNNING':
            note=QLabel()
            add=QPushButton(tr('Add current trial end','加入当前试步终点'))
            add.setObjectName('snapshot_add_trial')
            add.setAutoDefault(False)
            def append_limit():
                # Insert only the displayed time. A timer tick must never
                # replace a user's pending edits or move a scheduled point.
                token=add.property('trial_time')
                text=edit.text().strip()
                if token and token not in (s.strip() for s in text.split(',')):
                    edit.setText(text+(', ' if text else '')+token)
                edit.setFocus()
            add.clicked.connect(append_limit)
            def update_limit():
                try:
                    run=cat.get_run(task)
                    accepted=run['accepted_s'] or 0.
                    limit=api.trial_end(root,task,accepted)
                    token=api.format_time(limit)
                    add.setProperty('trial_time',token)
                    add.setEnabled(limit>accepted)
                    note.setText(tr('Choose times at or after the current trial end',
                                    '可选当前试步终点及以后的时刻')+' · '+token)
                except (KeyError, ValueError, OSError, TypeError) as exc:
                    add.setEnabled(False)
                    add.setProperty('trial_time',None)
                    note.setText(str(exc) if getattr(current(),'code','en')=='en' else
                                 ('当前进程需从检查点重新加载才能接收新计划。' if 'restart' in str(exc)
                                  else '正在提交。请在下个试步开始后保存。'))
            update_limit()
            timer=QTimer(dialog)
            timer.timeout.connect(update_limit)
            timer.start(2000)
            note.setWordWrap(True)
            layout.addWidget(note)
            layout.addWidget(add)
        elif not allowed:
            layout.addWidget(QLabel(tr('This job cannot schedule future fields.',
                                       '此任务当前无法设置未来快照。')))
        if row['accepted_s'] is not None:
            save=QPushButton(tr('Save current field','保存当前场'))
            save.setAutoDefault(False)
            save.clicked.connect(lambda:dialog.done(2))
            layout.addWidget(save)
        buttons=QDialogButtonBox(QDialogButtonBox.Save|QDialogButtonBox.Cancel if allowed else QDialogButtonBox.Close)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        if allowed:
            buttons.button(QDialogButtonBox.Save).setDefault(True)
            edit.setFocus()
        layout.addWidget(buttons)
        dialog.resize(min(520,parent.screen().availableGeometry().width()-40),230)
        while True:
            choice=dialog.exec()
            if choice==2:
                snapshots(parent,task,now=True)
                return
            if choice!=QDialog.Accepted or not allowed:
                return
            try:
                api.save_schedule(cat,task,edit.text(),original=original)
                parent.context.notify(tr('Snapshot schedule saved','快照计划已保存'))
                return
            except ValueError as exc:
                QMessageBox.warning(dialog,dialog.windowTitle(),str(exc))
    except (KeyError,ValueError,RuntimeError,OSError,TypeError) as exc:
        QMessageBox.warning(parent,tr('Field snapshots','场快照'),str(exc))
    finally:
        if not now and 'dialog' in locals():
            dialog.deleteLater()


def delete_field(parent):
    fid=parent._selected_field_set()
    if not fid:
        return
    cat=parent.context.catalog
    row=cat.get_field_set(fid)
    if not row or row['run_id']!=parent.run_id:
        return
    title=tr('Delete field','删除场数据')
    question=tr('Permanently delete this field and its variables? The run and its restart checkpoints will remain. A past intermediate field may be impossible to regenerate.',
                '永久删除此场及其变量？计算和恢复点将保留。过往中间场可能无法重新生成。')
    if QMessageBox.question(parent,title,f"{row['name']}\n{row['time_s']:.12g} s\n\n"+question,
                            QMessageBox.Yes|QMessageBox.No,QMessageBox.No)!=QMessageBox.Yes:
        return
    try:
        api.remove(cat,parent.run_id,fid)
        parent.context.changed()
        parent.refresh()
    except (KeyError,ValueError,RuntimeError,OSError,TypeError) as exc:
        QMessageBox.warning(parent,title,str(exc))
