"""Project-local, read-only provenance adapter for the unified workbench."""
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re

from .store import sha256_file

REPOSITORY = Path(__file__).resolve().parents[1]
MIGRATED_PACKAGE = 'A 包原始 ZIP'

_SHA256=re.compile(r'^[a-f0-9]{64}$')


def artifact_id(project_id, run_id, relative, sha256):
    key=json.dumps([project_id,run_id,relative,sha256],ensure_ascii=False,separators=(',',':'))
    return hashlib.sha256(key.encode()).hexdigest()


def local_file(owner,relative):
    owner=owner.resolve()
    path=(owner/relative).resolve()
    if not path.is_relative_to(owner) or not path.is_file():
        raise ValueError('file is absent or outside its registered owner')
    return path


class WorkflowRegistry:
    def __init__(self,store,project_id):
        self.store=store
        self.project_id=project_id
        self.root=store.project_dir(project_id)
        self.receipt_path=local_file(self.root,'input/import_receipt.json')
        data=self.receipt_path.read_bytes()
        self.receipt_sha256=hashlib.sha256(data).hexdigest()
        self.receipt=json.loads(data)
        if (self.receipt.get('checksums') or {}).get('all_ok') is False:
            raise ValueError('project receipt failed its import checks')
        self.package=self.receipt.get('source_package_sha256') or self.receipt.get('source_package_hash')
        self.shape=tuple(self.receipt['shape_zyx'])
        self.spacing=self.receipt.get('spacing_m_xyz')
        self.origin=self.receipt.get('origin_m_xyz')
        if len(self.shape)!=3 or any(type(v) is not int or v<=0 for v in self.shape):
            raise ValueError('invalid project ZYX shape')
        if any(not isinstance(v,(tuple,list)) or len(v)!=3 or not all(math.isfinite(x) for x in v) for v in (self.spacing,self.origin)):
            raise ValueError('invalid project coordinates')
        if min(self.spacing)<=0 or self.receipt.get('axis_order','ZYX')!='ZYX':
            raise ValueError('invalid imported coordinate convention')

    def coordinates(self):
        return dict(axis_order='ZYX',shape_zyx=self.shape,spacing=self.spacing,origin=self.origin,
                    length_unit='m',direction=self.receipt.get('direction'),
                    evidence=dict(spacing=self.receipt.get('spacing_evidence'),origin=self.receipt.get('origin_evidence'),
                                  direction=self.receipt.get('direction_evidence')))

    def verified_copy(self,store,expected_sha256,*,digest=sha256_file):
        """Bind the already parsed rock metadata to a byte-identical restored project."""
        import copy
        if self.receipt_sha256!=expected_sha256:
            raise ValueError('The project input receipt differs from the study registration')
        root=store.project_dir(self.project_id)
        receipt=local_file(root,'input/import_receipt.json')
        if digest(receipt)!=expected_sha256:
            raise ValueError('The restored project input receipt differs from the registered original')
        other=copy.copy(self)
        other.store,other.root,other.receipt_path=store,root,receipt
        return other

    def inputs(self):
        result=[]
        for name,row in self.receipt.get('arrays',{}).items():
            digest=row.get('sha256_a_raw') or row.get('sha256')
            result.append(dict(name=name,path=row['path'],sha256=digest,size_bytes=row.get('bytes'),dtype=row.get('dtype'),
                artifact_id=artifact_id(self.project_id,None,row['path'],digest),kind='A_structure_array'))
        return result

    def input(self, identifier):
        row=next((r for r in self.inputs() if r['artifact_id']==identifier),None)
        if row is None:raise ValueError('unknown imported input')
        path=local_file(self.root,row['path'])
        if not path.is_relative_to((self.root/'input'/'A_package').resolve()):
            raise ValueError('imported input is outside A_package')
        self.verify(path,row)
        return row,path

    @staticmethod
    def verify(path,row):
        if not _SHA256.fullmatch(row['sha256'] or '') or sha256_file(path)!=row['sha256']:
            raise ValueError('file does not match its registered SHA256')

    def run(self,run_id):
        m=self.store.read_manifest(self.project_id,run_id)
        if m.get('project_id')!=self.project_id or m.get('run_id')!=run_id:
            raise ValueError('run identity differs from its project owner')
        candidates={x for row in (m,m.get('parameters') or {},m.get('context') or {})
                    for key in ('source_run_id','source_field_run_id') if (x:=row.get(key))}
        source_id=next(iter(candidates)) if len(candidates)==1 else None
        source_status='NO_EXPLICIT_SOURCE' if not candidates else 'AMBIGUOUS'
        if source_id:
            try:
                parent=self.store.read_manifest(self.project_id,source_id)
                source_status='REGISTERED' if parent.get('project_id')==self.project_id and parent.get('run_id')==source_id else 'OWNER_MISMATCH'
            except (OSError,RuntimeError):
                source_status='MISSING'
        registered={row['path']:row for row in m.get('artifacts',[]) if row.get('path')}
        for figure in m.get('figures') or []:
            for entry in (figure.get('files') or {}).values():
                if isinstance(entry,dict) and entry.get('path') and entry.get('sha256'):
                    registered.setdefault(entry['path'],entry|{'kind':'figure_export'})
        artifacts=[dict(row,artifact_id=artifact_id(self.project_id,run_id,row['path'],row.get('sha256')))
                   for row in registered.values()]
        from .display_names import catalogue

        label=catalogue(self.store,self.project_id).get('runs',{}).get(run_id) or m.get('title') or run_id
        return dict(project_id=self.project_id,display_name=label,source_package_id=m.get('source_package_hash'),source_run_id=source_id,
                    source_status=source_status,source_references=sorted(candidates),scenario_id=m.get('scenario_id'),
                    run_id=run_id,status=m.get('status'),software_version=m.get('software_version'),run_type=m.get('run_type'),
                    artifacts=artifacts,figures=m.get('figures',[]),
                    scientific_validity=m.get('scientific_validity'),scientific_validation=m.get('scientific_validation'),
                    coordinate_contract=m.get('coordinate_contract'),manifest_sha256=sha256_file(
                        self.store.run_dir(self.project_id,run_id)/'run_manifest.json'))

    def _migrated_source(self, manifest, verify):
        recorded = manifest.get('source_package')
        digest = manifest.get('source_package_hash')
        if recorded and isinstance(digest,str) and _SHA256.fullmatch(digest):
            aliases_path=self.root/'settings/storage_source_aliases.json'
            entries=[]
            if aliases_path.is_file():
                aliases=json.loads(local_file(self.root,'settings/storage_source_aliases.json').read_text())
                if aliases.get('project_id')!=self.project_id or aliases.get('schema')!='ctpro-project-source-aliases/1.0':
                    raise ValueError('项目来源迁移记录身份不匹配')
                entries=aliases['archives']
            if self.receipt.get('source_archive_local_path'):
                entries=entries+[dict(recorded_path=self.receipt.get('source_package'),
                    sha256=self.receipt.get('source_package_sha256'),
                    relative_path=self.receipt['source_archive_local_path'])]
            for entry in entries:
                if (entry['recorded_path'],entry['sha256'])!=(recorded,digest):
                    continue
                candidate=(self.root/entry['relative_path']).resolve()
                if not candidate.is_relative_to(self.root/'input'):
                    raise ValueError('原始包迁移记录路径越界')
                exists=candidate.is_file()
                row=dict(name=MIGRATED_PACKAGE,relative_path=entry['relative_path'],sha256=digest,
                         original_path=recorded,state='RECORDED' if exists else 'MISSING',can_verify=exists)
                if exists and verify:
                    actual=sha256_file(candidate)
                    row.update(actual_sha256=actual,state='MATCH' if actual==digest else 'MISMATCH')
                return row
        record_path = self.root / 'settings/storage_migration.json'
        if not record_path.is_file():
            return None
        record = json.loads(local_file(self.root, 'settings/storage_migration.json').read_text())
        if (record.get('schema'), record.get('project_id')) != ('ctpro-project-migration/1.0', self.project_id):
            raise ValueError('项目迁移记录身份不匹配')
        source = record['source_archive']
        digest = source['sha256']
        if (source['recorded_path'], digest) != (manifest.get('source_package'), manifest.get('source_package_hash')):
            return None
        candidate = (REPOSITORY / source['repository_path']).resolve()
        if not candidate.is_relative_to(REPOSITORY / 'inbox') or not _SHA256.fullmatch(digest):
            raise ValueError('原始包迁移记录路径或哈希无效')
        exists = candidate.is_file()
        row = dict(name=MIGRATED_PACKAGE, relative_path=str(candidate), sha256=digest,
                   original_path=source['recorded_path'], state='RECORDED' if exists else 'MISSING',
                   can_verify=exists)
        if exists and verify:
            actual = sha256_file(candidate)
            row.update(actual_sha256=actual, state='MATCH' if actual == digest else 'MISMATCH')
        return row

    def lineage(self, run_id, input_name=None):
        """Read declared provenance, or hash one explicitly selected local dependency."""
        run = self.run(run_id)
        snapshot = local_file(self.store.run_dir(self.project_id, run_id), 'run_manifest.json').read_bytes()
        if hashlib.sha256(snapshot).hexdigest() != run['manifest_sha256']:
            raise ValueError('run manifest changed while reading provenance')
        manifest = json.loads(snapshot)
        inputs = manifest.get('input_hashes') or {}
        migrated = self._migrated_source(manifest, input_name == MIGRATED_PACKAGE)
        if input_name == MIGRATED_PACKAGE and migrated is not None:
            return migrated
        if input_name is not None and input_name not in inputs:
            raise ValueError('input is absent from the selected run manifest')
        rows = []
        for name, digest in inputs.items():
            if input_name is not None and name != input_name:
                continue
            relative = name
            if name == 'source_manifest' and run['source_run_id']:
                relative = f"results/{run['source_run_id']}/run_manifest.json"
            path = PurePosixPath(relative)
            parts = path.parts
            source_id = parts[1] if len(parts) >= 3 and parts[0] == 'results' and parts[1] != run_id else None
            is_local = (len(parts) >= 2 and parts[0] in {'input', 'model', 'results', 'settings'}
                        and path.as_posix() == relative and '..' not in parts and chr(92) not in relative)
            row = dict(name=name, sha256=digest, source_run_id=None, state='REFERENCE_ONLY', can_verify=False)
            if is_local:
                row.update(relative_path=relative, source_run_id=source_id)
                target = (self.root / relative).resolve()
                if not target.is_relative_to(self.root):
                    row['state'] = 'OUTSIDE_PROJECT'
                elif not target.is_file():
                    row['state'] = 'MISSING'
                elif not isinstance(digest, str) or not _SHA256.fullmatch(digest):
                    row['state'] = 'INVALID_DIGEST'
                else:
                    row.update(state='RECORDED', can_verify=True)
                    if input_name is not None:
                        source_manifest = source_id and parts[2:] == ('run_manifest.json',)
                        if source_manifest:
                            content = target.read_bytes()
                            actual = hashlib.sha256(content).hexdigest()
                        else:
                            actual = sha256_file(target)
                        row.update(actual_sha256=actual, state='MATCH' if actual == digest else 'MISMATCH')
                        if source_manifest and actual == digest:
                            try:
                                owner = json.loads(content)
                            except (ValueError, UnicodeError):
                                owner = None
                            if not isinstance(owner, dict) or (owner.get('project_id'), owner.get('run_id')) != (self.project_id, source_id):
                                row['state'] = 'OWNER_MISMATCH'
                            else:
                                row['open_source_run_id'] = source_id
            rows.append(row)
        if input_name is not None:
            return rows[0]
        if migrated is not None:
            rows.append(migrated)
        return {key: run[key] for key in ('project_id', 'run_id', 'scenario_id', 'source_package_id',
                                         'source_run_id', 'source_status', 'manifest_sha256')} | {'inputs': rows}

    def artifact(self,run_id, identifier):
        m=self.run(run_id)
        row=next((a for a in m['artifacts'] if a['artifact_id']==identifier),None)
        if row is None:raise ValueError('unknown run artifact')
        path=local_file(self.store.run_dir(self.project_id,run_id),row['path'])
        self.verify(path,row)
        return row,path
