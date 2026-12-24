"""Opt-in local Pinyin for WSL desktops without a system IME.

pinyin.tsv uses ICU Han-Latin readings, common characters first, and a small
FRReact phrase list. This filter never handles physical IME composition events.
"""
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QObject, QEvent, Qt, Signal, QPoint
from PySide6.QtGui import QInputMethodEvent, QGuiApplication
from PySide6.QtWidgets import (QApplication, QLabel, QLineEdit, QPlainTextEdit,
                               QTextEdit, QAbstractSpinBox, QInputDialog)


@lru_cache(maxsize=1)
def dictionary():
    result = {}
    for line in Path(__file__).with_name("pinyin.tsv").read_text(encoding="utf-8").splitlines():
        key, words = line.split("\t")
        result[key] = words.split()
    return result


def accepts(widget):
    if isinstance(widget,QLineEdit):
        return (not widget.isReadOnly() and widget.echoMode()==QLineEdit.Normal
                and widget.validator() is None and not widget.inputMask()
                and not isinstance(widget.parent(),QAbstractSpinBox)
                and not (isinstance(widget.parent(), QInputDialog)
                         and "delete" in widget.parent().labelText())
                and not widget.property("latinOnly"))
    return isinstance(widget,(QTextEdit,QPlainTextEdit)) and not widget.isReadOnly()


class Pinyin(QObject):
    toggled = Signal(bool)

    def __init__(self, app):
        super().__init__(app)
        self.enabled = False
        self.popup = QLabel(None, Qt.ToolTip | Qt.FramelessWindowHint | Qt.WindowDoesNotAcceptFocus)
        self.popup.setAttribute(Qt.WA_ShowWithoutActivating)
        self.popup.setProperty("keepOriginalText", True)
        self.popup.setTextFormat(Qt.PlainText)
        self.popup.setStyleSheet("background:#f8fafc;color:#133456;padding:7px;border:1px solid #5282a8")
        self.clear()
        app.installEventFilter(self)

    def clear(self):
        self.buffer = ""
        self.page = 0
        self.popup.hide()

    def enable(self, enabled):
        self.clear()
        self.enabled = enabled
        self.toggled.emit(enabled)

    def _choices(self):
        for length in range(len(self.buffer),0,-1):
            values = dictionary().get(self.buffer[:length])
            if values:
                return length,values
        return 0,[]

    def show(self, widget):
        if not self.buffer:
            self.clear()
            return
        _,values = self._choices()
        self.page = max(0,min(self.page,(len(values)-1)//7))
        start = self.page*7
        choices = "   ".join(f"{n} {s}" for n,s in enumerate(values[start:start+7],1))
        self.popup.setText(f"{self.buffer}     {choices}"+("    [  ]" if len(values)>7 else ""))
        self.popup.adjustSize()
        rect = widget.inputMethodQuery(Qt.ImCursorRectangle)
        pos = widget.mapToGlobal(QPoint(int(rect.left()),int(rect.bottom())+5))
        screen = QGuiApplication.screenAt(pos) or widget.screen()
        area = screen.availableGeometry()
        self.popup.move(max(area.left(),min(pos.x(),area.right()-self.popup.width())),
                        max(area.top(),min(pos.y(),area.bottom()-self.popup.height())))
        self.popup.show()

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind == QEvent.FocusOut and self.buffer:
            self.clear()
        if kind != QEvent.KeyPress or not accepts(obj):
            return False
        mods = event.modifiers()
        if event.key()==Qt.Key_P and mods==(Qt.ControlModifier|Qt.ShiftModifier):
            self.enable(not self.enabled)
            return True
        if not self.enabled or mods & (Qt.ControlModifier|Qt.AltModifier|Qt.MetaModifier):
            return False
        text = event.text()
        if len(text)==1 and 'a'<=text<='z':
            self.buffer = (self.buffer+text)[:32]
            self.page = 0
        elif not self.buffer:
            return False
        elif event.key()==Qt.Key_Escape:
            self.clear()
            return True
        elif event.key()==Qt.Key_Backspace:
            self.buffer = self.buffer[:-1]
            self.page = 0
        elif text in ("[","]","-","="):
            self.page += 1 if text in ("]","=") else -1
        elif event.key() in (Qt.Key_Enter,Qt.Key_Return,Qt.Key_Space) or text in tuple("1234567"):
            length,words = self._choices()
            if event.key() in (Qt.Key_Enter,Qt.Key_Return):
                value,length = self.buffer,len(self.buffer)
            else:
                n = self.page*7+(int(text)-1 if text.isdigit() else 0)
                if n>=len(words):
                    return True
                value = words[n]
            self.buffer = self.buffer[length:]
            self.page = 0
            commit = QInputMethodEvent()
            commit.setCommitString(value)
            QApplication.sendEvent(obj,commit)
        else:
            self.clear()
            return False
        self.show(obj)
        return True


def install(app):
    if not hasattr(app,"local_pinyin"):
        app.local_pinyin = Pinyin(app)
    return app.local_pinyin
