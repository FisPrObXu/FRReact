"""Width-aware controls for scientific views and scrollable page fallback."""
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtWidgets import (QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QScrollArea, QSizePolicy, QVBoxLayout, QWidget)


class ControlStrip(QScrollArea):
    """Pack complete label/control pairs into rows using Qt logical pixels."""
    def __init__(self, parent, rows):
        super().__init__(parent)
        self.setFrameShape(QFrame.NoFrame)
        self.setWidgetResizable(True)
        self.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Fixed)
        self.panel=QWidget()
        self.grid=QGridLayout(self.panel)
        self.grid.setContentsMargins(0,0,0,0)
        self.grid.setSpacing(5)
        self.groups=[]
        self.timer=QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.arrange)
        self.setWidget(self.panel)
        for row in rows:
            parts=[]
            while row.count():
                item=row.takeAt(0)
                if item.widget():
                    parts.append(item.widget())
            groups=[]
            while parts:
                widgets=[parts.pop(0)]
                if isinstance(widgets[0],QLabel) and parts:
                    widgets.append(parts.pop(0))
                group=QWidget(self.panel)
                pair=QHBoxLayout(group)
                pair.setContentsMargins(0,0,0,0)
                pair.setSpacing(4)
                for widget in widgets:
                    if isinstance(widget,QComboBox):
                        widget.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
                        widget.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Fixed)
                        widget.setMinimumContentsLength(7)
                    pair.addWidget(widget)
                    widget.installEventFilter(self)
                groups.append((group,widgets))
            self.groups.append(groups)
        self.arrange()

    def eventFilter(self, obj, event):
        if hasattr(self,'timer') and event.type() in (QEvent.ShowToParent,QEvent.HideToParent,QEvent.FontChange,
                            QEvent.LanguageChange,QEvent.StyleChange):
            self.timer.start(0)
        return super().eventFilter(obj,event)

    def resizeEvent(self,event):
        super().resizeEvent(event)
        self.timer.start(0)

    def arrange(self,*args):
        width=max(1,self.width()-self.verticalScrollBar().sizeHint().width()-4)
        lines=[]
        for groups in self.groups:
            line=[]
            occupied=0
            for group,widgets in groups:
                visible=any(not w.isHidden() or not w.testAttribute(Qt.WA_WState_ExplicitShowHide)
                            for w in widgets)
                group.setVisible(visible)
                if not visible:
                    continue
                # A selector may have been hidden while its whole group was
                # absent from the layout. Qt can cache a zero-height size hint
                # until a later window resize or language change.
                group.layout().invalidate()
                group.setMinimumHeight(max((w.minimumSizeHint().height() for w in widgets
                                            if not w.isHidden()), default=0))
                need=group.minimumSizeHint().width()
                if line and occupied+need>width:
                    lines.append(line)
                    line=[]
                    occupied=0
                line.append(group)
                occupied+=need+5
            if line:
                lines.append(line)
        signature=tuple(tuple(line) for line in lines)
        if getattr(self,'signature',None)!=signature:
            self.signature=signature
            while self.grid.count():
                self.grid.takeAt(0)
            for i,line in enumerate(lines):
                row=QHBoxLayout()
                for group in line:
                    row.addWidget(group)
                self.grid.addLayout(row,i,0)
        self.grid.invalidate()
        height=self.grid.minimumSize().height()
        if self.grid.minimumSize().width()>width:
            height+=self.horizontalScrollBar().sizeHint().height()
        self.setFixedHeight(min(height+2,max(86,int(self.parentWidget().height()*.43))))


def scroll_content(page):
    """Keep the page identity, actions and signals across window sizes."""
    body=QWidget()
    body.setLayout(page.layout())
    scroll=QScrollArea()
    scroll.setFrameShape(QFrame.NoFrame)
    scroll.setWidgetResizable(True)
    scroll.setWidget(body)
    layout=QVBoxLayout(page)
    layout.setContentsMargins(0,0,0,0)
    layout.addWidget(scroll)
    return scroll
