"""Register native reaction failure artifacts without committing the failed timestep."""
import json
from pathlib import Path
from uuid import uuid4

from geochemistry.rc3 import native_failure

REPORT = 'diagnostics/native_failure.json'
FLAG = 'archive_native_failure'


def capture_request(store, project, run, database_id, knobs, n, context):
    owner = store.run_dir(project, run)
    stamp = 'native-failure-' + uuid4().hex
    return dict(destination=str(owner/'fields'/stamp), reactor_range=[0,n],
                database_id=database_id, knobs=knobs, context=context | {'run':run})


def for_partition(capture, rank, span):
    if capture is None:
        return None
    folder = Path(capture['destination']) / f'rank-{rank:03d}'
    return capture | dict(destination=str(folder), reactor_range=list(span))


def register(store, project, run, capture, error):
    owner = store.run_dir(project,run)
    root = Path(capture['destination'])
    files = [root/'attempt.json', *sorted(root.glob('rank-*/attempt.json'))]
    records, summaries = [], []
    for receipt in files:
        if not receipt.is_file():
            continue
        native = json.loads(receipt.read_bytes())
        if (native['schema']!=native_failure.SCHEMA or native['context']!=capture['context']
                or set(native['files_sha256'])!=native_failure.FILES):
            raise ValueError('Native failure report does not bind to the attempted step')
        for path, signature in native['files_sha256'].items():
            source = receipt.parent/path
            if native_failure.digest(source)!=signature:
                raise ValueError('Native failure archive changed before registration')
            records.append(store._describe_artifact(project,run,source,'native_failure'))
        records.append(store._describe_artifact(project,run,receipt,'native_failure'))
        summaries.append(dict(path=receipt.relative_to(owner).as_posix(),reactor_range=native['global_reactor_range'],
                              operation=native['operation'],native_error=native['native_error']))
    store._commit_artifacts(project,run,records,replace=False)
    report = dict(schema=native_failure.SCHEMA, context=capture['context'], captured=bool(summaries),
                  prepared_states=summaries, original_error=str(error),
                  capture_notes=getattr(error,'__notes__',[]))
    store.save_diagnostic(project,run,Path(REPORT).name,report)


def archive_links(reg, reaction):
    if not reaction:
        return None
    traces = reg.run(reaction)
    if traces['status']!='FAILED':
        return None
    files = {row['path']:row['artifact_id'] for row in traces['artifacts']}
    if REPORT not in files:
        return None
    _,path=reg.artifact(reaction,files[REPORT])
    summary=json.loads(path.read_bytes())
    return dict(run=reaction,summary_artifact=files[REPORT],captured=summary['captured'])
