"""Exercise the Qt drag path against the VTK camera."""
import unittest
from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import QObject, QPoint, Qt, Signal
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from frreact_desktop.ui.view3d import View3DPage


class ViewContext(QObject):
    fieldActivated = Signal(str)


class OrbitTests(unittest.TestCase):
    def test_front_point_follows_mouse_from_low_x(self):
        app = QApplication.instance() or QApplication([])
        page = View3DPage(ViewContext())
        self.addCleanup(page.close)
        page.resize(1100, 640)
        page.show()
        app.processEvents()
        pose = dict(position=(-8., 0., 0.), focal_point=(0., 0., 0.), view_up=(0., 0., 1.))

        def projected_point():
            page.renderer.SetWorldPoint(-1., 0., 0., 1.)
            page.renderer.WorldToDisplay()
            x, y, _ = page.renderer.GetDisplayPoint()
            return x, -y  # The Qt canvas displays the VTK framebuffer with Y flipped.

        for dx, dy in ((48, 0), (-48, 0), (0, 48), (0, -48)):
            with self.subTest(dx=dx, dy=dy):
                page.apply_camera_state(pose)
                before = projected_point()
                start = page.canvas.rect().center()
                end = start + QPoint(dx, dy)
                QTest.mousePress(page.canvas, Qt.LeftButton, pos=start)
                QTest.mouseMove(page.canvas, end)
                QTest.mouseRelease(page.canvas, Qt.LeftButton, pos=end)
                after = projected_point()
                for axis, delta in enumerate((dx, dy)):
                    if delta:
                        self.assertGreater((after[axis] - before[axis]) * delta, 0.)
                    else:
                        self.assertAlmostEqual(before[axis], after[axis])

    def test_roi_streamlines_follow_world_origin_and_volume_clips(self):
        app = QApplication.instance() or QApplication([])
        page = View3DPage(ViewContext())
        self.addCleanup(page.close)
        app.processEvents()
        vtk = page._vtk
        image = vtk.vtkImageData()
        image.SetDimensions(7, 7, 7)
        image.SetSpacing(0.25, 0.25, 0.5)
        image.SetOrigin(2.125, 4.125, 8.25)
        page._image_data = image
        page._reader = SimpleNamespace(info=SimpleNamespace(
            origin=image.GetOrigin(), spacing=image.GetSpacing(), direction=None))

        points = vtk.vtkPoints()
        points.InsertNextPoint(0.2, 0.5, 0.5)
        points.InsertNextPoint(1.25, 0.5, 0.5)
        lines = vtk.vtkCellArray()
        lines.InsertNextCell(2)
        lines.InsertCellPoint(0)
        lines.InsertCellPoint(1)
        page._streamlines_polydata = vtk.vtkPolyData()
        page._streamlines_polydata.SetPoints(points)
        page._streamlines_polydata.SetLines(lines)
        page._streamlines_roi_local = True
        page._add_streamlines_actor()
        actor = page.streamlines_renderer.GetActors().GetLastActor()
        self.assertEqual(tuple(actor.GetMatrix().GetElement(i, 3) for i in range(3)), (2., 4., 8.))
        self.assertEqual(page.renderer.GetActors().GetNumberOfItems(), 0)
        self.assertIs(page.renderer.GetActiveCamera(), page.streamlines_renderer.GetActiveCamera())
        self.assertTrue(all(slider.value() == 0 for slider, _ in page.clip_axes))

        page._volume_mapper = vtk.vtkFixedPointVolumeRayCastMapper()
        x_slider, _ = page.clip_axes[0]
        x_slider.blockSignals(True)
        x_slider.setValue(2)
        page._apply_volume_clips()
        self.assertEqual(page._streamlines_mapper.GetNumberOfClippingPlanes(), 1)
        planes = page._volume_mapper.GetClippingPlanes()
        self.assertEqual(planes.GetItemAsObject(0).GetOrigin(), (2.5, 4.125, 8.25))
        x_slider.setValue(0)
        page._apply_volume_clips()
        self.assertEqual(page._volume_mapper.GetNumberOfClippingPlanes(), 0)

    def test_six_views_preserve_variable_mode_clip_and_projection(self):
        app = QApplication.instance() or QApplication([])
        page = View3DPage(ViewContext())
        self.addCleanup(page.close)
        app.processEvents()
        page._image_data = page._vtk.vtkImageData()
        page._image_data.SetDimensions(7, 8, 9)
        page.variable_combo.addItem("矿相", "mineral")
        page.projection_combo.setCurrentIndex(1)
        page.clip_axes[0][0].setValue(2)
        page._set_default_camera()
        camera = page.renderer.GetActiveCamera()
        for item in range(1, 7):
            page.view_combo.setCurrentIndex(item)
            axis, sign = page.view_combo.currentData()
            page._view_changed()
            expected = np.zeros(3)
            expected[axis] = -sign
            np.testing.assert_allclose(camera.GetDirectionOfProjection(), expected, atol=1e-15)
            self.assertEqual(page.mode_combo.currentData(), "volume")
            self.assertEqual(page.variable_combo.currentData(), "mineral")
            self.assertEqual(page.clip_axes[0][0].value(), 2)
            self.assertTrue(camera.GetParallelProjection())
        camera_state = page.camera_state()
        page.projection_combo.setCurrentIndex(0)
        self.assertFalse(camera.GetParallelProjection())
        page.apply_camera_state(camera_state)
        self.assertTrue(camera.GetParallelProjection())
        self.assertEqual(page.projection_combo.currentIndex(), 1)
        page._set_background((1., 1., 1.))
        self.assertEqual(page.renderer.GetBackground(), (1., 1., 1.))
