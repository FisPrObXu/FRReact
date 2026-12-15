"""Check the published full-phase stage assets in a disposable Qt catalog."""

from argparse import ArgumentParser
from frreact_core.locations import asset_path

from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo


YEAR_S = 31_557_600


def read(path):
    return json.loads(path.read_bytes())


def clock(workspace, case):
    path = workspace/case/'progress.json'
    return read(path)['accepted_clock_s'] if path.is_file() else 0.


def ready_stages(workspace, cases):
    stages = {}
    for case in cases:
        branch = workspace/case['id']
        for i, stage in enumerate(case['stages'], 1):
            year = int(stage['end_s']/YEAR_S)
            marker = branch/'milestones'/f'stage-{i}.json'
            cold = branch/'milestones'/f'stage-{i}-reopened-native.json'
            note = branch/'spatial'/f'year-{year}'/'verification.json'
            if all(p.is_file() for p in (marker, cold, note)):
                checkpoint = read(marker)['checkpoint']
                assert checkpoint == read(cold)['checkpoint'] == read(note)['checkpoints'][-1]
                stages[(case['id'], year)] = (checkpoint, str(note))
    return stages


def view_publication(context, row, workspace, case, year, phases, page_type, pairs=None):
    checkpoint = json.loads(row['meta_json'])['endpoint_checkpoint']
    page = page_type(context, row['id'])
    try:
        meta = page.meta.text()
        assert '原生端点' in meta and checkpoint in meta and f'{len(phases)} 相' in meta
        if backend := json.loads(row["meta_json"]).get("stage_backend"):
            assert backend["backend"] in row["title"] and backend["checkpoint_sha256"][:12] in meta
            assert backend.get("version",backend["backend"]) in meta
        table = page.variables_table
        mineral_fields = sorted(table.item(i, 0).text() for i in range(table.rowCount())
                                if table.item(i, 1).text() == 'mineral')
        assert mineral_fields == sorted(f'{phase} · {field}' for phase in phases
                                        for field in ('阶段变化', '末态库存'))
        table = page.artifacts_table
        assets = sorted(table.item(i, 1).text() for i in range(table.rowCount()))
        assert '全矿相饱和、空间权限与容量约束' in assets and '固定流量孔体与孔喉压差归因' in assets
        sample, branch = case.split('/')
        group = branch.split('-')[0]
        comparisons = workspace/'comparisons'
        for paired, label in ((comparisons/branch/f'year-{year}'/'paired-samples.json', '双样品同顺序对照'),
                              (comparisons/sample/group/f'year-{year}'/'paired-orders.json', '同样品两种流体顺序对照')):
            if pairs is not None:
                assert (label + '数据' in assets) == (str(paired) in pairs)
            if paired.is_file() and (pairs is None or str(paired) in pairs):
                assert label + '数据' in assets
                if read(paired).get('inventory_figure'):
                    assert label + '矿相库存图' in assets
        return dict(checkpoint=checkpoint, accepted_s=row['accepted_s'], displayed=meta,
                    receipt=row['manifest_path'], mineral_fields=mineral_fields, assets=assets)
    finally:
        page.close()


def check_result_fields(context, inventory):
    import numpy as np
    from frreact_desktop.core.object_model import COMPARISON_PROJECT
    from frreact_desktop.core.analysis import reader_for, whole_rock, slice_map
    from frreact_desktop.ui.results_explorer import ResultsExplorer, RunDetailPage
    from frreact_desktop.ui.view3d import View3DPage

    catalog = context.catalog
    browser = ResultsExplorer(context)
    browser.project_combo.setCurrentIndex(browser.project_combo.findData(COMPARISON_PROJECT))
    browser.has_fields.setChecked(True)
    comparisons = [r for r in catalog.list_runs(project_id=COMPARISON_PROJECT,has_fields=True)]
    assert browser.table.rowCount() == len(comparisons)
    sample_counts = {}
    for sample_id in sorted({r["sample_id"] for r in comparisons}):
        browser.sample_combo.setCurrentIndex(browser.sample_combo.findData(sample_id))
        count = sum(r["sample_id"] == sample_id for r in comparisons)
        assert browser.table.rowCount() == count
        sample_counts[sample_id] = count
    browser.sample_combo.setCurrentIndex(0)
    for db_id in sorted({r["database_id"] for r in comparisons if r["database_id"]}):
        browser.database_filter.setCurrentIndex(browser.database_filter.findData(db_id))
        assert browser.table.rowCount() == sum(r["database_id"] == db_id for r in comparisons)
        for i in range(browser.table.rowCount()):
            assert browser.table.item(i,2).text() == "求解器对比项目"
            assert browser.table.item(i,5).toolTip() and int(browser.table.item(i,7).text()) > 0
    browser.close()
    opened, rendered, a0 = 0, {}, 0
    matched_stages = {}
    view = View3DPage(context)
    try:
        for identity, record in inventory["records"].items():
            active = record["current"]
            if not active:
                assert record["issue"]
                continue
            row = catalog.get_field_set(active["id"])
            assert row["run_id"] == identity and row["time_s"] == record["accepted_s"]
            meta = json.loads(row["meta_json"])
            assert meta["sha256"] == active["sha256"]
            reader = reader_for(catalog, row["id"])
            assert len(reader.keys()) == active["variables"]
            key = "mineral_Quartz_stock_mol"
            array = reader.raw(key)
            assert array.shape == tuple(active["shape_xyz"])
            stats = whole_rock(catalog, row["id"], key)
            assert stats.unit == "mol" and stats.summary["count"] == array.size
            np.testing.assert_allclose(stats.summary["sum"], array.sum(),rtol=1e-14)
            section = slice_map(catalog, row["id"], key, "x", 0)
            np.testing.assert_array_equal(section.arrays["map"], array[0])
            if record["role"] == "scipy_reference":
                for stage in catalog.field_sets(identity):
                    if json.loads(stage["meta_json"]).get("endpoint_checkpoint") != active["checkpoint"]:
                        continue
                    other = reader_for(catalog,stage["id"])
                    assert reader.info.origin == other.info.origin and reader.info.spacing == other.info.spacing
                    common = sorted(set(reader.keys()) & set(other.keys()))
                    assert "end_water_pressure_Pa" in common and key in common
                    for variable in common:
                        np.testing.assert_array_equal(reader.raw(variable), other.raw(variable))
                    matched_stages[identity] = dict(checkpoint=active["checkpoint"],
                        stage_field=stage["id"], identical_arrays=len(common))
            if active["a0_initial"]:
                assert "A0 初态" in row["title"] and row["time_s"] == 0.
                a0 += 1
            if record["role"] not in rendered:
                page = RunDetailPage(context, identity)
                try:
                    assert record["database"] in page.meta.text() and record["database_sha256"] in page.meta.text()
                    assert page.fields_table.rowCount() == record["field_sets"]
                finally:
                    page.close()
                view.load_field_set(row["id"],key)
                np.testing.assert_array_equal(view._array,array)
                assert view._image_data.GetNumberOfPoints() == array.size and view._props
                rendered[record["role"]] = dict(run=identity,field_set=row["id"],cells=int(array.size),
                    variable=key,unit=stats.unit,total_mol=stats.summary["sum"],slice_shape=list(section.arrays["map"].shape))
            opened += 1
    finally:
        view.close()
    return dict(opened_fields=opened, comparison_filter_rows=len(comparisons), a0_initial=a0, vtk_views=rendered,
                sample_filter_counts=sample_counts, matched_stage_arrays=matched_stages)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('study', type=Path)
    cli.add_argument('workspace', type=Path, help='New directory for the catalog and Qt cache')
    cli.add_argument('output', type=Path, help='Qt verification receipt to create or refresh')
    live_catalog = Path(__file__).resolve().parents[2]/'var/catalog/frreact_catalog.sqlite'
    cli.add_argument('--catalog', type=Path, default=live_catalog, help='Desktop catalog to copy read-only')
    cli.add_argument('--snapshot', type=Path, help='Check the copied catalog at this published cutoff without refreshing it')
    args = cli.parse_args()
    scratch = args.workspace.resolve()
    scratch.mkdir()
    catalog_path = scratch/'catalog.sqlite'
    src = sqlite3.connect(f'{args.catalog.resolve(strict=True).as_uri()}?mode=ro', uri=True)
    copy = sqlite3.connect(catalog_path)
    try:
        src.backup(copy)
    finally:
        copy.close()
        src.close()
    os.environ.update(FRREACT_DESKTOP_VAR=str(scratch), FRREACT_DESKTOP_CATALOG=str(catalog_path),
                      QT_QPA_PLATFORM='offscreen', XDG_CONFIG_HOME=str(scratch/'config'),
                      XDG_CACHE_HOME=str(scratch/'cache'))

    from PySide6.QtWidgets import QApplication
    from frreact_desktop import paths
    from frreact_desktop.core.catalog import Catalog
    from frreact_desktop.ui.context import AppContext
    from frreact_desktop.ui.results_explorer import RunDetailPage
    from project_results.store import _write_json

    workspace = args.study.resolve()
    study = read(workspace/'study.json')
    phases = study['phases']
    cases = {case['id']:case for case in study['cases']}
    project_ids = {}
    for sample in study['samples']:
        project = read(paths.RESEARCH_ROOT/sample/'project.json')
        assert asset_path(project['storage']['all_phase_study']).resolve() == workspace
        project_ids[sample] = project['id']
    frozen = read(args.snapshot) if args.snapshot else None
    pairs = {p for group in frozen['paired_publications'].values() for p in group} if frozen else None
    if not frozen:
        expected_before = ready_stages(workspace, cases.values())
        clock_before = {case:clock(workspace, case) for case in cases}

    app = QApplication([])
    catalog = Catalog(catalog_path)
    live, displayed, petsc, petsc_pages = {}, {}, {}, {}
    try:
        context = AppContext(catalog)
        for sample, project_id in project_ids.items():
            if not frozen:
                report = context.discovery.refresh_registered_projects(project_id)
                assert not report.errors, report.errors
            for row in catalog.list_runs(project_id=project_id):
                meta = json.loads(row['meta_json'])
                if meta.get('all_phase_study'):
                    parameters = catalog.run_params(row['id'])
                    case = parameters['physical_plan']['id']
                    assert case in cases and cases[case]['sample'] == sample and case not in live
                    assert parameters['physical_plan'] == cases[case]
                    assert parameters['phases'] == phases and set(parameters['native_phases']) == set(phases)
                    page = RunDetailPage(context, row['id'])
                    try:
                        detail = page.meta.text()
                        assert f'{len(phases)} 个全矿相候选' in detail
                        assert f'{len(phases)} 相具原生双向反应位置' in detail
                        clock_s = row['accepted_s']
                        assert f'最新接受 {clock_s/YEAR_S:.8f} 年' in detail or (
                            not clock_s and parameters['live'].get('accepted_clock_s') is None)
                        progress = parameters['live']
                        assert f"恢复 HEAD {progress['recovery_head']['id']}" in detail
                        trial = progress.get('attempted_end_s')
                        if trial is None:
                            assert '正在尝试至' not in detail
                        else:
                            assert row['status']=='RUNNING' and f'正在尝试至 {trial/YEAR_S:.8f} 年' in detail
                        upcoming = [stage for stage in cases[case]['stages'] if stage['end_s']>clock_s]
                        if row['status']=='QUEUED' and upcoming:
                            expected_stage = len(cases[case]['stages'])-len(upcoming)+1
                            assert f"等待第 {expected_stage} 段 {upcoming[0]['fluid']}" in detail
                        if parameters['queue_state']=='FROZEN':
                            assert row['status']=='PAUSED' and 'SciPy 参考' in detail and trial is None
                        live[case] = dict(state=parameters['queue_state'], desktop_status=row['status'], accepted_s=clock_s, displayed=detail,
                                          attempted_end_s=trial, recovery_head=progress['recovery_head'])
                    finally:
                        page.close()
                elif meta.get('campaign_role')=='petsc_production' and not meta.get('publication'):
                    item=catalog.run_params(row['id'])['live']
                    page=RunDetailPage(context,row['id'])
                    try:
                        detail=page.meta.text()
                        assert item['a0'] in detail and '30 ranks' in detail
                        assert item['accepted_clock_s']==row['accepted_s'] and f"已接受 {row['accepted_s']:g} s" in detail
                        assert ('正在尝试至' in detail)==(item['attempted_end_s'] is not None)
                        if item['recovery_head']:
                            assert item['recovery_head']['id'] in detail and '实际后端 PETSc' in detail
                        if solver:=item.get('accepted_transport'):
                            assert f"{solver['ksp']} · {solver['pc']}" in detail
                            if solver.get('film_condensation'):
                                assert f"界面水消元 {solver['eliminated_film_rows']} 行" in detail
                                assert f"逐子步检验 {solver['verified_original_rows']} 行原方程" in detail
                            if solver.get('centered_transport'):
                                assert f"实际求解 {solver['executed_substep_rhs']} 个组分右端项" in detail
                                assert f"逐位相同后复用 {solver['reused_substep_rhs']} 个" in detail
                        if cfg:=item.get('deployed_transport'):
                            assert f"已部署 {cfg['method']} · {cfg['groups']} 组" in detail
                            if cfg.get('centered'):
                                assert f"达到 {cfg['minimum_centered_substeps']:,} 子步可用稳态增量" in detail
                        if loaded:=item.get('loaded_config_sha256'):
                            assert f"当前作业已加载 {loaded[:12]}" in detail
                        if window:=(item.get('last_compute_window') or {}).get('calendar_window'):
                            assert window['start'] in detail and window['end'] in detail
                        petsc[item['id']]=item
                    finally:
                        page.close()
                elif meta.get('publication') and frozen and frozen.get('petsc_formal') and Path(row['manifest_path']).is_relative_to(workspace.with_name('frreact-petsc-all-phase-150y')):
                    root=workspace.with_name('frreact-petsc-all-phase-150y')
                    case=str(Path(row['manifest_path']).parents[2].relative_to(root))
                    year=int(row['accepted_s']/YEAR_S)
                    pairs_for_petsc={p for group in frozen['petsc_pairs'].values() for p in group}
                    petsc_pages[f'{case}/year-{year}']=view_publication(context,row,root,case,year,phases,RunDetailPage,pairs_for_petsc)
                elif meta.get('publication') and Path(row['manifest_path']).is_relative_to(workspace):
                    note = Path(row['manifest_path'])
                    case_id = str(note.parents[2].relative_to(workspace))
                    year = int(row['accepted_s']/YEAR_S)
                    assert (case_id, year) not in displayed
                    displayed[case_id, year] = view_publication(
                        context, row, workspace, case_id, year, phases, RunDetailPage, pairs)
        assert set(live) == set(cases)
        if frozen:
            if 'petsc_formal' in frozen:
                assert petsc==frozen['petsc_formal']
                assert {page['receipt']:page['checkpoint'] for page in petsc_pages.values()}==frozen['petsc_publications']
            actual = {case:dict(accepted_s=v['accepted_s'], queue_state=v['state'],
                                attempted_end_s=v['attempted_end_s'], head=v['recovery_head']) for case,v in live.items()}
            assert actual == frozen['recovery_and_trials'], 'Displayed case differs from cutoff'
            assert {v['receipt']:v['checkpoint'] for v in displayed.values()} == frozen['published'], 'Displayed stages differ from cutoff'
        else:
            assert all(clock_before[case] <= result['accepted_s'] <= clock(workspace, case)
                       for case, result in live.items())
            expected_after = ready_stages(workspace, cases.values())
            assert expected_before.keys() <= displayed.keys() <= expected_after.keys()
            for key, view in displayed.items():
                assert (view['checkpoint'], view['receipt']) == expected_after[key]
        fields_check = check_result_fields(context, frozen["result_catalog"]) if frozen and frozen.get("result_catalog") else None
        app.processEvents()
    finally:
        catalog.close()

    receipt = read(args.output) if args.output.is_file() else dict(schema='frreact.qt-stage-publication-verification/1')
    receipt['latest_stage_snapshot'] = dict(at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        qt_offscreen=True, isolated_catalog=True, formal_cases=live,
        displayed_stages={f'{case}/year-{year}':value for (case, year), value in displayed.items()})
    if fields_check:
        receipt['latest_stage_snapshot']['result_fields'] = fields_check
    if frozen:
        receipt['latest_stage_snapshot'].update(source_cutoff=frozen['cutoff'],
                                               paired_publications=frozen['paired_publications'])
        if 'petsc_formal' in frozen:
            receipt['latest_stage_snapshot'].update(petsc_endpoints=frozen['petsc_endpoints'],
                petsc_formal_pages=len(petsc),petsc_displayed_stages=petsc_pages,
                petsc_publications=frozen['petsc_publications'],petsc_pairs=frozen['petsc_pairs'])
    _write_json(args.output, receipt)
    print(f'{len(live)} formal cases and {len(displayed)} complete stage asset pages verified')


if __name__ == '__main__':
    main()
