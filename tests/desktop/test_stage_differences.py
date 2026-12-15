"""Solver comparisons must only be exposed for matching benchmark endpoints."""
import os
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from PySide6.QtWidgets import QApplication
from frreact_desktop.ui import stage_responses as ui


class FieldViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])

    def setUp(self):
        self.widget=ui.StageResponsePage()
        self.addCleanup(self.widget.close)
        self.item=dict(marker=dict(checkpoint='now',elapsed_s=172800,fluid='A',stage=1),previous='A0',
                       comparison_note='配对差异待核 · 指纹不符',**{name:[] for name in ui.VIEWS})
        mock=patch.object(ui,'stage_responses',return_value=[self.item])
        mock.start()
        self.addCleanup(mock.stop)
        self.widget.load(dict(kind='benchmark'))

    def test_no_comparison_for_geology(self):
        w=self.widget
        w.view.setCurrentIndex(w.view.findData('charge'))
        w.load(dict(kind='geohistory'))
        self.assertTrue(all(w.view.findData(key)<0 for key in ui.PAIRED_VIEWS))
        self.assertGreaterEqual(w.view.findData('observations'),0)
        self.assertEqual(w.view.currentData(),'minerals')

    def test_missing_comparison_has_reason(self):
        w=self.widget
        for view in ui.PAIRED_VIEWS:
            w.view.setCurrentIndex(w.view.findData(view))
            self.assertEqual(w.note.text(),self.item['comparison_note'])
            self.assertFalse(w.copy.isEnabled())

    def test_zero_norm_and_distinct_peak_coordinates(self):
        w=self.widget
        row={k:'0' for k,_ in ui.VIEWS['aqueous'][2]}
        row.update(domain='interface',component='F',unit='mol/L',relative_L2='',squared_share='',
                   x='3',scaled_x='19')
        self.item['aqueous']=[row]
        w.view.setCurrentIndex(w.view.findData('aqueous'))
        w.search.setText('界面水')
        self.assertEqual(w.table.rowCount(),1)
        col=dict((k,i) for i,(k,_) in enumerate(ui.VIEWS['aqueous'][2]))
        self.assertEqual([w.table.item(0,col[k]).text() for k in ('max_abs','relative_L2','x','scaled_x')],
                         ['0','—','3','19'])
        w.search.setText('移动水')
        self.assertFalse(w.copy.isEnabled())
