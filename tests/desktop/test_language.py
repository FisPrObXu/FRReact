"""Language switching must preserve solver identities and unfinished user input."""
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from PySide6.QtCore import QEvent, QSettings, Qt
from PySide6.QtWidgets import (QApplication, QComboBox, QLabel, QLineEdit, QPlainTextEdit,
                               QStyleOptionViewItem, QTableWidget, QTableWidgetItem, QWidget)
from frreact_desktop.core.catalog import Catalog
from frreact_desktop.core.removal import Deletion
from frreact_desktop.ui.context import AppContext
from frreact_desktop.ui import language
from frreact_desktop.ui.mainwindow import MainWindow
from frreact_desktop.ui.manual import ManualDialog
from frreact_desktop.ui.remove_dialog import ResultDeletionDialog


class LanguageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.settings = QSettings(str(self.root/'test.ini'), QSettings.IniFormat)
        self.cat = Catalog(self.root/'local.sqlite')
        self.addCleanup(self.cat.close)
        with patch("frreact_desktop.paths.PROJECTS_DIR", self.root/"projects"):
            self.context = AppContext(self.cat)
        self.addCleanup(self.dispose)

    def dispose(self):
        lang = language.current()
        if lang:
            self.app.removeEventFilter(lang)
            self.app.removeTranslator(lang.qt_zh)
            del self.app.desktop_language
            lang.deleteLater()
        self.app.sendPostedEvents(None,QEvent.DeferredDelete)

    def window(self):
        with patch("frreact_desktop.ui.mainwindow.QSettings",return_value=self.settings):
            window = MainWindow(self.context)
        self.addCleanup(window.deleteLater)
        self.addCleanup(window.close)
        window.show()
        self.app.processEvents()
        return window

    def test_single_close_after_reordering_manager_tabs(self):
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QTabBar
        w = self.window()
        first, second = QWidget(), QWidget()
        w._add_tab('compute', first, '计算管理器')
        w._add_tab('results', second, '结果管理器')
        bar = w.tabs.tabBar()
        bar.moveTab(w.tabs.indexOf(second), 0)
        self.app.processEvents()
        survivors = [w.tabs.widget(i) for i in range(1, w.tabs.count())]
        button = (bar.tabButton(0, QTabBar.RightSide) or bar.tabButton(0, QTabBar.LeftSide))
        QTest.mouseClick(button, Qt.LeftButton)
        self.app.processEvents()
        self.assertEqual([w.tabs.widget(i) for i in range(w.tabs.count())], survivors)
        self.assertTrue(w.isVisible())
        w._add_tab('results', second, '结果管理器')
        w.tabs.tabCloseRequested.emit(w.tabs.indexOf(first))
        self.assertEqual(w.tabs.currentWidget(), second)
        self.assertEqual(w.tabs.count(), len(survivors))

    def test_factor_table_english_and_manual_sizing(self):
        from PySide6.QtCore import QPoint
        from PySide6.QtTest import QTest
        from frreact_desktop.core.experiments import factor_catalog
        from frreact_desktop.ui.experiment_designer import ExperimentDesignerPage
        from frreact_desktop.ui.authoring import cell
        w = self.window()
        page = ExperimentDesignerPage(self.context)
        self.addCleanup(page.deleteLater)
        page.resize(1200, 780)
        page.show()
        table = page.factor_table
        factors = list(factor_catalog().values())
        table.setRowCount(len(factors))
        for row, factor in enumerate(factors):
            table.setItem(row, 1, cell(factor.label, False))
        self.app.processEvents()
        for row, factor in enumerate(factors):
            opt = QStyleOptionViewItem()
            table.itemDelegate().initStyleOption(opt, table.model().index(row, 1))
            self.assertNotRegex(opt.text, language.HAN)
            self.assertEqual(table.item(row, 1).text(), factor.label)
        self.assertGreaterEqual(table.columnWidth(0), table.fontMetrics().horizontalAdvance("Compare"))
        def drag(widget, point, shift):
            QTest.mousePress(widget, Qt.LeftButton, pos=point)
            QTest.mouseMove(widget, point + QPoint(shift, 0))
            QTest.mouseRelease(widget, Qt.LeftButton, pos=point + QPoint(shift, 0))
            self.app.processEvents()

        header = table.horizontalHeader()
        for col, shift in ((1, 21), (2, -42)):
            start = table.columnWidth(col)
            edge = header.sectionViewportPosition(col) + start - 1
            drag(header.viewport(), QPoint(edge, header.height() // 2), shift)
            self.assertEqual(table.columnWidth(col), start + shift)
        manual = [table.columnWidth(i) for i in (1, 2)]
        handle = page.matrix_splitter.handle(1)
        initial = page.matrix_splitter.sizes()[0]
        drag(handle, handle.rect().center(), -66)
        self.assertLess(page.matrix_splitter.sizes()[0], initial)
        page.matrix_splitter.setSizes([370, 790])
        self.app.processEvents()
        self.assertLess(page.matrix_splitter.sizes()[0], 500)
        self.assertGreater(table.horizontalScrollBar().maximum(), 0)
        for code in ("zh_CN", "en"):
            w.language.select(code)
            page.resize(880, 700)
            self.app.processEvents()
            self.assertEqual([table.columnWidth(i) for i in (1, 2)], manual)

    def test_repeated_manager_close_reopen(self):
        w = self.window()
        for key in ("results", "compute", "databases", "experiments"):
            w.open_tab(key)
        self.app.processEvents()
        designer = w._pages["experiments"]
        table = designer.factor_table
        editors = [table.cellWidget(i, 3) for i in range(table.rowCount())]
        self.assertTrue(editors)
        first = table.item(0, 0)
        for _ in range(3):
            designer._reload_factors()
            self.app.processEvents()
        self.assertIs(first, table.item(0, 0))
        for key in ("compute", "databases", "results", "experiments") * 3:
            manager = w._pages[key]
            w.tabs.setCurrentWidget(manager)
            others = [w.tabs.widget(i) for i in range(w.tabs.count()) if w.tabs.widget(i) is not manager]
            w.tabs.tabCloseRequested.emit(w.tabs.indexOf(manager))
            self.app.processEvents()
            self.assertEqual([w.tabs.widget(i) for i in range(w.tabs.count())], others)
            self.assertTrue(w.isVisible())
            w.open_tab(key)
            self.assertIs(w.tabs.currentWidget(), manager)
        self.assertEqual(editors, [table.cellWidget(i, 3) for i in range(table.rowCount())])
        with patch.object(designer, "_edit_values") as edit:
            editors[-1].click()
            edit.assert_called_once_with(len(editors) - 1)

    def test_help_menu_round_trip_and_restart(self):
        self.settings.setValue(language.SETTING,"zh_CN")
        w = self.window()
        self.assertEqual(w.language.code,"zh_CN")
        self.assertIn("帮助", w.menuBar().actions()[-1].text())
        self.assertEqual(w.tabs.tabText(0),"欢迎")
        w.explorer.filter.setText("未保存的中文")
        w.language_menu.actions()[1].trigger()
        self.app.processEvents()
        self.assertEqual(w.menuBar().actions()[-1].text(),"&Help")
        self.assertEqual(w.tabs.tabText(0),"Welcome")
        self.assertEqual(w.explorer.filter.text(),"未保存的中文")
        page = QWidget()
        w.tabs.addTab(page, "计算管理器")
        w.tabs.setCurrentWidget(page)
        self.app.processEvents()
        self.assertEqual(w.tabs.tabText(1),"Compute Manager")
        w.tabs.tabBar().moveTab(1,0)
        self.assertEqual(self.settings.value(language.SETTING),"en")
        guide = ManualDialog(w,"compute")
        self.assertIn("Cancel task",guide.browser.toPlainText())
        w.language_menu.actions()[0].trigger()
        self.app.processEvents()
        self.assertEqual(w.tabs.tabText(1),"欢迎")
        self.assertEqual(w.tabs.tabText(0),"计算管理器")
        self.assertEqual(w.language_menu.title(),"界面语言 / Language")
        self.assertEqual(w.explorer.filter.text(),"未保存的中文")
        self.assertEqual(self.settings.value(language.SETTING),"zh_CN")

    def test_english_by_default_and_dialog_created_later(self):
        self.assertFalse(self.settings.contains(language.SETTING))
        w = self.window()
        self.assertEqual(w.tabs.tabText(0),"Welcome")
        self.assertTrue(w.language_menu.actions()[1].isChecked())
        item = Deletion("run","test","计算",("test",),self.root,True,paused=True)
        dialog = ResultDeletionDialog(w,[item])
        dialog.show()
        self.app.processEvents()
        self.assertEqual(dialog.remove.text(),"Delete permanently")
        self.assertIn("计算",dialog.details.toPlainText())
        self.assertIn("Type delete to confirm",[x.text() for x in dialog.findChildren(QLabel)])
        dialog.confirmation.setText("delete")
        self.assertTrue(dialog.remove.isEnabled())
        dialog.reject()
        w.language_menu.actions()[0].trigger()
        self.assertEqual(w.tabs.tabText(0),"欢迎")
        self.assertIn("帮助", w.menuBar().actions()[-1].text())

    def test_only_display_is_translated(self):
        self.settings.setValue(language.SETTING,"zh_CN")
        lang = language.install(self.app,self.settings)
        wrapper = QWidget()
        combo = QComboBox(wrapper)
        combo.addItem("已暂停","PAUSED")
        line = QLineEdit("已完成",wrapper)
        note = QPlainTextEdit(wrapper)
        note.setPlainText("任务名称")
        table = QTableWidget(1,1,wrapper)
        table.setHorizontalHeaderLabels(["运行"])
        table.setItem(0,0,QTableWidgetItem("样品"))
        table.selectRow(0)
        lang.select("en")
        self.assertEqual(table.horizontalHeaderItem(0).text(),"Run")
        self.assertEqual(table.selectedItems()[0].text(),"样品")
        self.assertEqual(combo.currentText(),"已暂停")
        self.assertEqual(combo.currentData(),"PAUSED")
        option = QStyleOptionViewItem()
        combo.itemDelegate().initStyleOption(option,combo.model().index(0,0))
        self.assertEqual(option.text,"Paused")
        self.assertEqual(line.text(),"已完成")
        self.assertEqual(note.toPlainText(),"任务名称")
        lang.select("zh_CN")
        self.assertEqual(table.horizontalHeaderItem(0).text(),"运行")
        wrapper.deleteLater()

    def test_created_header_and_value_survive_refresh_and_language_switch(self):
        from frreact_desktop.core.object_model import Run
        from frreact_desktop.core.rm_ht_queue import SOLVER
        from frreact_desktop.ui.compute_manager import ComputeManagerPage
        from frreact_desktop.ui.results_explorer import ResultsExplorer
        project,_ = self.context.project_service.create_synthetic_project("dates")
        self.cat.upsert_run(Run(id="one", name="sample", project_id=project.id,
                                kind="synthetic", status="COMPLETED", solver=SOLVER,
                                output_dir=str(self.root/"out"), created="2026-12-24T08:15:09"))
        lang = language.install(self.app, self.settings)
        with patch("frreact_desktop.ui.compute_manager.frreact_source_root", return_value=self.root):
            compute = ComputeManagerPage(self.context)
            results = ResultsExplorer(self.context)
            results.scope.setCurrentIndex(results.scope.findData("all"))
            for page in (compute, results):
                self.addCleanup(page.deleteLater)
                self.addCleanup(page.close)
                page.resize(1250, 750)
                page.show()
            for code, title in (("en","Created"), ("zh_CN","创建时间"), ("en","Created")):
                lang.select(code)
                compute.refresh()
                results.refresh()
                self.app.processEvents()
                for table, pos in ((results.table,2), (compute.table,2), (compute.schedule,3)):
                    col = table.horizontalHeader().logicalIndex(pos)
                    self.assertEqual(table.horizontalHeaderItem(col).text(), title)
                    self.assertEqual(table.item(0,col).text(), "2026-12-24 08:15:09")
                    self.assertGreaterEqual(table.columnWidth(col), table.fontMetrics().horizontalAdvance(table.item(0,col).text()))

    def test_results_button_refresh_reuses_cells_and_tracks_selected_ids(self):
        import time
        from types import SimpleNamespace
        from frreact_desktop.core.object_model import Run

        project, _ = self.context.project_service.create_synthetic_project("refresh")
        for i in range(12):
            self.cat.upsert_run(Run(id=f"job{i}", name=f"job{i}", project_id=project.id,
                                    kind="synthetic", status="COMPLETED", accepted_s=86400 * (i + 1),
                                    created="2026-12-24T08:15:09"))
        window = self.window()
        window.open_tab("results")
        page = window._pages["results"]
        page.scope.setCurrentIndex(page.scope.findData("all"))
        table = page.table
        table.sortItems(6, Qt.DescendingOrder)
        table.selectRow(0)
        self.assertEqual(page.selected_run_ids(), ["job11"])
        cells = [table.item(i, 0) for i in range(table.rowCount())]
        updates = []
        page.results_changed.connect(lambda rows, _: updates.append(len(rows)))

        def read_catalog(project_id):
            self.cat.execute("UPDATE runs SET accepted_s=1, created=NULL WHERE id='job11'")
            return SimpleNamespace(errors=[])

        with patch("frreact_desktop.core.discovery.DiscoveryService.refresh_registered_projects",
                   side_effect=read_catalog) as read:
            page.refresh_button.click()
            page.refresh_button.click()
            deadline = time.monotonic() + 5
            while window._refreshing_results and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(.005)
            read.assert_called_once()
        self.assertEqual(updates, [12])
        self.assertEqual({id(x) for x in cells}, {id(table.item(i, 0)) for i in range(12)})
        self.assertEqual(page.selected_run_ids(), ["job11"])
        self.assertEqual(table.item(11, 6).data(Qt.UserRole), 1.)
        self.assertEqual(table.item(11, page.created_column).text(), "—")
        self.assertIsNone(table.item(11, page.created_column).data(Qt.UserRole))
        for search, expected in (("job1", 3), ("missing", 0), ("", 12)) * 3:
            page.search.setText(search)
            self.app.processEvents()
            self.assertEqual(table.rowCount(), expected)
        self.assertEqual(page.selected_run_ids(), [])

    def test_hydrothermal_run_detail(self):
        report=("运行：Example-CT · PhreeqcRM HT · 300 yr · 持续供水情景 · Ti(IV)\n"
                "A0  ·  0 天  ·  K = 2.21006e-15 m²  ·  空间场已登记 71 项\n"
                "    abc  ·  归档冷读已验 20768 个水域\nG  ·  100 yr  ·  尚未接受")
        translated=language.english(report)
        self.assertFalse(language.HAN.search(translated))
        for term in ("Ti(IV)","0 d","2.21006e-15 m²","71 spatial fields","20768 water domains","Not yet accepted"):
            self.assertIn(term,translated)

    def test_catalog_keeps_numbers_and_units(self):
        symbols = r"GEMS3K|PhreeqcRM|PETSc|SciPy|m³|m²|MPa|DCH|DBR|IPM|CSV|JSON|MPI|CT\b|A0\b|pH|Darcy|°C|µmol|µm|kg\b|Pa\b|mol\b|bar\b"
        for source, target in language.catalog().items():
            self.assertTrue(target.strip(),source)
            self.assertEqual(re.findall("[0-9]+",source),
                             re.findall("[0-9]+",target.replace("3D","") if "三维" in source else target),source)
            for unit in re.findall(symbols,source):
                self.assertIn(unit,target,source)
