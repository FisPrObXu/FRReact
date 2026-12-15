"""Exercise real Qt widgets against two synthetic projects in an ephemeral catalog."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from tempfile import TemporaryDirectory

root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'tools'),str(root),str(root/'.pydeps'),str(root/'frreact_core')]
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication


def exercise(home, interactive=False, prepare=False, inspect=False):
    os.environ.update(FRREACT_RUNTIME_ROOT=str(home),FRREACT_DESKTOP_HOME=str(home),
                      FRREACT_DESKTOP_PROJECTS=str(home/'projects'),FRREACT_DESKTOP_VAR=str(home/'var'),
                      FRREACT_RESEARCH_ROOT=str(home/'projects'),FRREACT_EXTERNAL_STORES='')
    from frreact_desktop.core.catalog import Catalog
    from frreact_desktop.core.object_model import Run
    from frreact_desktop.core.project_service import ProjectService
    from frreact_desktop.ui.context import AppContext
    from frreact_desktop.ui.mainwindow import MainWindow
    from frreact_desktop.ui.project_explorer import ProjectExplorer
    from frreact_desktop.ui.manual import ManualDialog
    from sandbox_review import results
    db=home/'catalog.sqlite'
    if inspect:
        if not db.is_file():
            raise ValueError("Prepare the teaching copy first")
        app=QApplication([])
        from PySide6.QtWidgets import QMessageBox
        catalog=Catalog(db)
        try:
            rows=results(catalog, home)
        finally:
            catalog.close()
        summary=json.dumps(rows,indent=2)
        print(summary, flush=True)
        QMessageBox.information(None,"QA Sandbox · Pressure and pore volume",summary)
        return 0
    if prepare:
        if db.exists():
            raise ValueError("Keep the existing demo. Prepare in a fresh work copy.")
        from sandbox_review import prepare as edit
        app=QApplication([])
        template=dict(grid=8, title='QA Sandbox',
                      stages=[dict(fluid=n, temperature_C=25., duration_s=86400.) for n in ('A','B')])
        draft=edit(home,template)
        if draft is None:
            return 1
    elif not interactive:
        app=QApplication([])
    db_id=""
    if interactive or prepare:
        from frreact_desktop.ui.native_task import register_example
        registry=Catalog(db)
        try:
            registry_has_projects=bool(registry.list_projects())
            db_id=register_example(registry)
        except (OSError, ValueError) as error:
            print(error, file=sys.stderr)
        finally:
            registry.close()
    if interactive and registry_has_projects:
        from frreact_desktop.ui.app import main
        return main(['--catalog',str(db),'--no-auto-scan'])
    catalog=Catalog(db)
    service=ProjectService(catalog)
    project,sample=service.create_synthetic_project('QASand')
    clay,_=service.create_synthetic_project('QAClay')
    revision=service.latest_revision(project.id)
    run_id = 'qa-synthetic'
    payload = dict(project_id=project.id, grid=8, title='QA Sandbox',
                   stages=[dict(fluid=name, temperature_C=25., duration_s=86400.) for name in ('A','B')])
    if prepare:
        payload.update(draft)
    if prepare or interactive:
        # Keep the generic five-phase example intact. The teaching revision is
        # a separate calcite-only synthetic model compatible with phreeqc.dat.
        for teaching_project in (project,clay):
            original=service.latest_revision(teaching_project.id)
            spec=original['spec']
            spec.update(name='QA Calcite', database_id=db_id, stages=payload['stages'],
                        temperature_C=payload['stages'][0]['temperature_C'],
                        grid=dict.fromkeys(('nx','ny','nz'),8),
                        minerals=[dict(name='Calcite',role='reactive',inventory_mol=2e-7,finite=True)],
                        rock=dict(primary_minerals=['Calcite'],secondary_minerals=[],
                                  reactive_minerals=['Calcite'],inert_minerals=[]),
                        notes='Synthetic sandbox demonstration only')
            service.create_revision(teaching_project.id,original['model_id'],spec,
                                    note='QA Calcite · 方解石教学副本')
        revision=service.latest_revision(project.id)
    catalog.upsert_run(Run(id=run_id, name=run_id, title=payload['title'], project_id=project.id,
                           model_revision_id=revision['id'], sample_id=sample.id, kind='synthetic',
                           grid='8', params=dict(request=payload), status='DRAFT'))
    if prepare:
        catalog.close()
        return 0
    if interactive:
        catalog.close()
        from frreact_desktop.ui.app import main
        return main(['--catalog',str(db),'--no-auto-scan'])
    ctx=AppContext(catalog)
    window=MainWindow(ctx,auto_scan=False,scan_external=False)
    window.show()
    app.processEvents()
    if not window.isVisible():
        raise ValueError("Main window failed to show")
    pane=ProjectExplorer(ctx)
    pane.resize(640,500)
    pane.show()
    app.processEvents()
    def visible():
        group=pane.tree.topLevelItem(0)
        return [group.child(i) for i in range(group.childCount()) if not group.child(i).isHidden()]
    QTest.keyClicks(pane.filter,'QASand')
    app.processEvents()
    items=visible()
    if len(items)!=1 or 'QASand' not in items[0].text(0):
        raise ValueError('Project filtering failed '+str([i.text(0) for i in items]))
    QTest.mouseClick(pane.tree.viewport(),Qt.LeftButton,pos=pane.tree.visualItemRect(items[0]).center())
    if pane.tree.currentItem()!=items[0]:
        raise ValueError('Selection failed')
    QTest.keyClick(pane.filter,Qt.Key_A,Qt.ControlModifier)
    QTest.keyClick(pane.filter,Qt.Key_Backspace)
    if len(visible())!=2:
        raise ValueError('Clearing filter failed')
    editor=ctx.model_windows.open(project.id, revision['id'],read_only=True)
    app.processEvents()
    if not editor.isVisible() or editor.project_id!=project.id:
        raise ValueError('Wrong model editor')
    ctx.model_windows.close_all()
    guide=ManualDialog()
    guide.show()
    app.processEvents()
    QTest.mouseClick(guide.next_button,Qt.LeftButton)
    if guide.index!=1:
        raise ValueError('Navigation failed')
    QTest.mouseClick(guide.prev_button,Qt.LeftButton)
    if guide.index!=0:
        raise ValueError('Return failed')
    guide.close()
    pane.close()
    ctx.set_project(project.id)
    window.open_tab('compute',{})
    app.processEvents()
    page=window._pages['compute']
    page.refresh()
    page.select_runs([run_id])
    if not page.execute_button.isVisible() or page.selected_run()['kind']!='synthetic':
        raise ValueError('Missing demo action')
    QTest.mouseClick(page.execute_button,Qt.LeftButton)
    while window.tasks._workers:
        app.processEvents()
        time.sleep(0.025)
    app.processEvents()
    run=catalog.get_run(run_id)
    fields=catalog.field_sets(run_id)
    if run['status']!='COMPLETED' or run['accepted_s']!=172800 or len(fields)!=4:
        raise ValueError('Sandbox execution failed '+window.tasks.log.toPlainText())
    window.close()
    app.processEvents()
    catalog.close()
    again=Catalog(db)
    try:
        print(json.dumps(results(again, home)), file=sys.stderr)
        if len(again.field_sets(run_id))!=4 or ProjectService(again).latest_revision(project.id)['id']!=revision['id']:
            raise ValueError('Revision did not persist')
    finally:
        again.close()
    print(json.dumps(dict(platform=app.platformName(),projects=2,filter_select_clear=True,
                          sandbox_s=172800,field_sets=4,main_window=True,editor=True,catalog_reopen=True,manual='next/back',submitted=0)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    action=cli.add_mutually_exclusive_group()
    action.add_argument('--prepare',action='store_true',help='Edit a fresh synthetic input copy')
    action.add_argument('--inspect',action='store_true',help='Read A/B pressure and pore volume')
    action.add_argument('--interactive',action='store_true',help='Open or reopen the isolated teaching catalog')
    args=cli.parse_args()
    if any(vars(args).values()):
        home=root/'var/qt-demo'
        home.mkdir(parents=True,exist_ok=True)
        raise SystemExit(exercise(home,**vars(args)))
    with TemporaryDirectory(prefix='frreact-qt-') as tmp:
        exercise(Path(tmp))
