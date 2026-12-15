"""Exercise Qt navigation from certified mineral balances on a disposable catalogue."""
import json
from math import isclose

import numpy as np


def verify_mineral_views(context, state):
    from frreact_desktop.ui.analysis_studio import AnalysisStudio
    from frreact_desktop.ui.mainwindow import MainWindow
    from frreact_desktop.ui.results_explorer import RunDetailPage
    from frreact_desktop.ui.view3d import View3DPage
    from frreact_desktop.core.analysis import reader_for

    catalog = context.catalog
    studio, view = AnalysisStudio(context), View3DPage(context)
    requests = []
    def record(tab, payload):
        requests.append((tab,payload))
    context.openWorkspace.connect(record)
    verified = []
    try:
        for run, asset in state['result_catalog']['records'].items():
            if asset['role'] not in ('software_benchmark','geohistory'):
                continue
            task = catalog.run_params(run)['live']
            page = RunDetailPage(context, run)
            page.tabs.setCurrentIndex(page.response_index)
            panel = page.responses
            assert len(panel.data)==sum(m['cold_verified'] for m in task['endpoints'])
            if not panel.data:
                assert not page.view_button.isEnabled() and not page.analyze_button.isEnabled()
            for index, stage in enumerate(panel.data):
                marker = stage['marker']
                panel.stage.setCurrentIndex(index)
                panel.search.setText('Quartz')
                assert panel.phase=='Quartz' and panel.stage.currentData()==marker['checkpoint']
                panel.search.setText('unknown mineral')
                assert not page.analyze_button.isEnabled()
                panel.search.setText('Quartz')
                sources = {}
                minerals = stage['minerals']
                assert len(minerals)==(22 if task['kind']=='geohistory' else 20)
                for reference, column in [('change','stage_mol'),('end','end_mol'),
                                          ('start','start_mol'),('A0','A0_mol')]:
                    panel.basis.setCurrentIndex(panel.basis.findData(reference))
                    requests.clear()
                    page.view_button.click()
                    page.analyze_button.click()
                    assert len(requests)==2 and [v[0] for v in requests]==['view3d','analysis']
                    target = requests[0][1]
                    assert target==requests[1][1] and target['run_id']==run
                    fid, variable = target['field_set_id'], target['variable']
                    reader = reader_for(catalog, fid)
                    field = catalog.get_field_set(fid)
                    meta = json.loads(field['meta_json'])
                    assert meta['database_sha256']==task['database_sha256']
                    if reference=='change':
                        assert meta['stage_start']==stage['previous'] and meta['stage_end']==marker['checkpoint']
                    else:
                        expected = dict(end=marker['checkpoint'],start=stage['previous'],A0=task['a0'])
                        assert meta['accepted_checkpoint']==expected[reference]
                    # Check all phases in the actual XYZ reader, including 0 and trace entries.
                    for r in minerals:
                        p = r['mineral']
                        key = f'stage_{p}_mol' if reference=='change' else f'mineral_{p}_stock_mol'
                        grid = reader.raw(key)
                        assert np.isfinite(grid).all()
                        scale = max(abs(float(r[k])) for k in ('A0_mol','start_mol','end_mol'))
                        assert isclose(float(grid.sum()),float(r[column]),rel_tol=2.e-10,
                                       abs_tol=2.e-10*scale+1.e-22), (task['id'],column,p)
                    value = reader.raw(variable)
                    sources[reference] = dict(field=fid, variable=variable, time_s=field['time_s'],
                                              sum_mol=float(value.sum()), sha256=meta['sha256'])
                    # Force a different project before opening the selected mineral.
                    if task['kind']=='geohistory' or task['id']=='Low-PETSc':
                        other = next(i for i in range(studio.project_combo.count())
                                     if studio.project_combo.itemData(i)!=catalog.get_run(run)['project_id'])
                        studio.project_combo.setCurrentIndex(other)
                        MainWindow._apply_payload(None,'analysis',studio,target)
                        studio._refresh_sources()
                        assert studio.project_combo.currentData()==catalog.get_run(run)['project_id']
                        assert studio.run_combo.currentData()==run and studio.field_combo.currentData()==fid
                        assert studio.variable_combo.currentData()==variable and studio._result.unit=='mol'
                        np.testing.assert_allclose(studio._result.summary['sum'], value.sum(),rtol=2.e-10,atol=1.e-22)
                        MainWindow._apply_payload(None,'view3d',view,target)
                        assert view._run_id==run and view.field_combo.currentData()==fid
                        assert view.variable_combo.currentData()==variable and view._props
                        np.testing.assert_array_equal(view._array,value)
                assert sources['change']['field']!=sources['end']['field']
                assert (sources['start']['field']==sources['A0']['field'])==(index==0)
                verified.append(dict(task=task['id'],stage=marker['stage'],end=marker['checkpoint'],
                                     phases=len(minerals),sources=sources))
            page.close()
            page.deleteLater()
    finally:
        context.openWorkspace.disconnect(record)
        studio.close()
        view.close()
    return verified
