"""Pin and replay the precise native state submitted to a failed reaction step."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from .raw_totals import native_input_file, normalize_native_input

from .fluids import database
from .database_input import phreeqc_database
from .runtime import engine_sha256

SCHEMA = 'frlbm.native-reaction-failure/1'
FILES = {'compiled_deck.pqi', 'effective_knobs.pqi', 'native/checkpoint.json',
         'native/engine.raw', 'submitted.npz'}
# Kept separate from the positive state indices used in qualification and retry code.
STATE = -928
SOURCE_COMPAT = {
    # Earlier histories use the original material conductance when no face field is supplied.
    'class_hydraulics.py': (
        '506318e034f196eb5072ad1fe20052dc5fba530dbae54697693e677a90e17c75',
        'fd98e30b0a794bcff9c230191d55ff65fe7aa19a3fc50049ad0faf328b59b0c7',
    ),
    # Registered histories keep the same construction when no packaged database is supplied.
    'finite_phase_model.py': (
        'f64ee1f9baf9577c8ce359dcc8d852bd146aef12015e46dd8eecf796be284fd5',
        'c5d393c9de9e84e75704f7970614b5f74110cd5b5c4a91153bb2627dad4e1449',
    ),
    'reaction.py': (
        'dde794763eb0ec0730d051fd4d083227d100360e68a685cbb68f1722cd8f5af5',
        '242e33cb98cdec712f2cb67dc8ea5c6d9d172263eaa50fc3460a3321d6bf052b',
    ),
    'pending_feed_state.py': (
        'ead80b77f88562d0776bbc93de0ae6fd0ca9287b6d43f310ecbc7ed242e7a018',
        'ed26979f857ef709cbf6085cee5fa9042add95228f1faba382e409552b888edb',
    ),
    'partitioned_reaction.py': (
        'b58ce09e6c413a5ddb25b653508b36241168ce0ced000dec7f7631c647d4a75d',
        'f2e412ec92e93d088ab1812f530aea80347308c9a65c57da77eea55007ce78b9',
    ),
    'history.py': (
        'd2075f61cabd605bed91e77069592e9347e804101dfcecf3c41f8e338edad6a0',
        'e0668bdfe52a1ad58db2fbb37f92ca8e35f8c8c79dae5dd049fa2a7697e24fd5',
    ),
}


def preceding_digest(name, observed):
    current, previous = SOURCE_COMPAT.get(name, (None, None))
    return previous if observed==current else observed


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def check(rm, result, operation):
    if result not in (None,0):
        raise ValueError(f'{operation}: {rm.GetErrorString()} (rc={result})')


def basis_command(phases, n):
    if not phases:
        return ''
    return f'EQUILIBRIUM_PHASES {n+1}\n'+''.join(f' {p} 0 0\n' for p in phases)+'END\n'


def run_cells(engine, operation, capture, transported):
    """Keep the pre-call state in memory and archive only a failed attempt."""
    rm = engine.rm
    c = engine.concentration()
    delivered = np.asarray(transported,dtype=float)
    if delivered.shape!=c.shape or not np.isfinite(delivered).all():
        raise ValueError('Capture requires the original submitted transport vector')
    supplied = dict(concentration_mol_L=c, transported_concentration_mol_L=delivered,
                    porosity=np.array(rm.GetPorosity()),
                    temperature_C=np.array(rm.GetTemperature()),pressure_atm=np.array(rm.GetPressure()),
                    representative_volume_L=engine.scaling.representative_L,
                    saturation=engine.scaling.saturation, density_kg_L=engine.frozen_fluid['SetDensityUser'],
                    physical_to_native_scale=engine.scaling.factor, inert_stock_mol=engine.inert)
    time_s, dt_s = float(rm.GetTime()), float(rm.GetTimeStep())
    engine.check(rm.StateSave(STATE),'pin submitted native reaction state')
    result = None
    try:
        result = rm.RunCells()
        engine.check(result,operation)
    except Exception as error:
        # Capture the native error before calling other native methods.
        try:
            engine.check(rm.StateApply(STATE),'restore submitted native reaction state')
            np.testing.assert_allclose(engine.concentration(),c,rtol=1e-12,atol=1e-14)
            archive(engine,capture,supplied,operation,str(error),result,time_s,dt_s)
        except Exception as capture_error:
            error.add_note(f'Native failure capture could not complete: {capture_error}')
        finally:
            try:
                engine.check(rm.StateDelete(STATE),'release submitted native reaction state')
            except Exception as cleanup_error:
                error.add_note(str(cleanup_error))
        raise
    engine.check(rm.StateDelete(STATE),'release submitted native reaction state')


def archive(engine, capture, submitted, operation, error, return_code, time_s, dt_s):
    dest = Path(capture['destination'])
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory(prefix='.pending-native-',dir=dest.parent) as pending:
        staging = Path(pending)/'prepared'
        staging.mkdir()
        engine.checkpoint(staging/'native')
        np.savez_compressed(staging/'submitted.npz',**submitted)
        (staging/'compiled_deck.pqi').write_text(engine.deck,encoding='utf-8')
        (staging/'effective_knobs.pqi').write_text(capture['knobs'],encoding='utf-8')
        files = {p.relative_to(staging).as_posix():digest(p) for p in staging.rglob('*') if p.is_file()}
        meta = dict(schema=SCHEMA,database_id=capture['database_id'],
                    database_sha256=engine.database_sha256,engine_sha256=engine.engine_sha256,
                    native_threads=engine.rm.GetThreadCount(),cells=engine.n,
                    global_reactor_range=capture['reactor_range'],
                    components=list(engine.components),phase_names=list(engine.phases),
                    component_basis_phases=list(engine.component_basis_phases),
                    component_h2o=engine.component_h2o,stock_units=engine.stock_units,
                    accepted_native_clock_s=engine.time,submitted_time_s=time_s,submitted_dt_s=dt_s,
                    operation=operation,native_error=error,return_code=return_code,context=capture['context'],files_sha256=files)
        if meta['global_reactor_range'][1]-meta['global_reactor_range'][0]!=engine.n:
            raise ValueError('Capture global reactor offsets do not match native block')
        (staging/'attempt.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        staging.replace(dest)


def replay(folder, *, attempt=False):
    """Validate, restore and optionally run exactly one captured native step."""
    import phreeqcrm

    meta = json.loads((folder/'attempt.json').read_bytes())
    if (meta.get('schema')!=SCHEMA or set(meta['files_sha256'])!=FILES
            or meta['engine_sha256']!=engine_sha256()
            or any(digest(folder/p)!=sha for p,sha in meta['files_sha256'].items())):
        raise ValueError('Native attempt archive or executable identity differs from its receipt')
    db, db_hash = database(meta['database_id'])
    if db_hash!=meta['database_sha256']:
        raise ValueError('Expected the frozen native thermodynamic database')
    checkpoint = json.loads((folder/'native/checkpoint.json').read_bytes())
    if (checkpoint['database_sha256']!=db_hash or checkpoint['engine_extension_sha256']!=meta['engine_sha256']
            or checkpoint['components']!=meta['components'] or checkpoint['n']!=meta['cells']
            or checkpoint['time_s']!=meta['accepted_native_clock_s']):
        raise ValueError('Native state and submitted attempt have different identities')
    path = folder/'native/engine.raw'
    with path.open('rb') as reader:
        is_gzip = reader.read(2)==b'\x1f\x8b'
    if is_gzip:
        with gzip.open(path,'rb') as stream:
            actual=hashlib.file_digest(stream,'sha256').hexdigest()
    else:
        actual=digest(path)
    if actual!=checkpoint['raw_sha256']:
        raise ValueError('Native RAW payload changed')

    rm = phreeqcrm.PhreeqcRM(meta['cells'],meta['native_threads'])
    try:
        rm.SetErrorHandlerMode(0)
        rm.SetScreenOn(False)
        check(rm,rm.SetComponentH2O(meta['component_h2o']),'set explicit solvent basis')
        with phreeqc_database(db) as loadable:
            check(rm,rm.LoadDatabase(str(loadable)),'load the bound database')
        deck = (folder/'compiled_deck.pqi').read_text(encoding='utf-8')
        check(rm,rm.RunString(True,True,False,normalize_native_input(deck)),'compile the original native model')
        check(rm,rm.RunString(True,False,True,'DELETE\n -all\nEND\n'),'clear workers')
        basis = basis_command(meta['component_basis_phases'],meta['cells'])
        if basis:
            check(rm,rm.RunString(False,True,False,basis),'register the original component basis')
        count = rm.FindComponents()
        if count!=len(meta['components']) or list(rm.GetComponents())!=meta['components']:
            raise ValueError('Native attempt reopened with different native components')
        with np.load(folder/'submitted.npz',allow_pickle=False) as payload:
            for name, key in (('SetRepresentativeVolume','representative_volume_L'),('SetPorosity','porosity'),
                              ('SetSaturationUser','saturation'),('SetDensityUser','density_kg_L'),
                              ('SetTemperature','temperature_C'),('SetPressure','pressure_atm')):
                check(rm,getattr(rm,name)(payload[key]),name)
            for op, value in (('SetUnitsSolution',2),('SetUnitsPPassemblage',meta['stock_units']),
                              ('SetUnitsKinetics',meta['stock_units']),('SetUnitsSurface',meta['stock_units']),
                              ('UseSolutionDensityVolume',False),('SetSelectedOutputOn',True)):
                check(rm,getattr(rm,op)(value),op)
            if is_gzip:
                with gzip.open(path,'rt',encoding='utf-8') as source:
                    check(rm,rm.RunString(True,False,False,normalize_native_input(source.read())),'reopen prepared chemistry')
            else:
                with native_input_file(path) as prepared:
                    check(rm,rm.RunFile(True,False,False,str(prepared)),'reopen prepared chemistry')
            knobs = (folder/'effective_knobs.pqi').read_text(encoding='utf-8')
            if knobs:
                check(rm,rm.RunString(True,False,False,knobs),'restore active solver knobs')
            readback = np.asarray(rm.GetConcentrations()).reshape(count,meta['cells']).T
            np.testing.assert_allclose(readback,payload['concentration_mol_L'],rtol=1e-11,atol=1e-13)
            np.testing.assert_array_equal(rm.GetTemperature(),payload['temperature_C'])
            np.testing.assert_array_equal(rm.GetPressure(),payload['pressure_atm'])
            difference = float(np.abs(readback-payload['concentration_mol_L']).max())
        check(rm,rm.SetTime(meta['submitted_time_s']),'restore submitted absolute time')
        check(rm,rm.SetTimeStep(meta['submitted_dt_s']),'restore submitted reaction timestep')
        out = dict(schema=SCHEMA,restored=True,maximum_absolute_concentration_error=difference,attempted=attempt)
        if attempt:
            status = rm.RunCells()
            out.update(return_code=status, native_error=rm.GetErrorString(),
                       reproduced_error=status not in (0,None) and status==meta['return_code']
                                        and rm.GetErrorString() in meta['native_error'])
        return out
    finally:
        rm.CloseFiles()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--attempt',action='store_true',help='Run one archived native attempt after exact readback')
    args = parser.parse_args()
    print(json.dumps(replay(args.archive,attempt=args.attempt),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
