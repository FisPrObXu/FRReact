"""Materialize transported component totals in pending native reaction input.

A pending feed is distinct from a committed reaction checkpoint. The caller
supplies independently conserved native mole totals and solvent mass.
"""
import re

import numpy as np
from geochemistry.rc3.raw_totals import normalize_native_input


SOLUTION = re.compile(r'(?m)^[ \t]*SOLUTION_RAW[ \t]+(\d+)\b[^\r\n]*')
KEYWORD = re.compile(r'(?m)^[ \t]*[A-Z][A-Z_]*_RAW\b|^[ \t]*(?:END|USE|SAVE)\b')
WATER_FIELDS = ('-total_h', '-total_o', '-mass_water')
WATER_LINES = {field:re.compile(r'(?m)^([ \t]*'+re.escape(field)+r'[ \t]+)[^\r\n]+')
               for field in WATER_FIELDS}
ACTIVITIES = re.compile(r'(?m)^[ \t]*-activities[ \t]*\n((?:[ \t]+[^\s-][^\n]*\n)+)')


def solution_activity_guess(raw, count):
    """Extract aqueous solver guesses without importing amounts or minerals."""
    text = raw.decode('utf-8')
    guesses = {}
    for section in SOLUTION.finditer(text):
        row = int(section[1])
        if row >= count:
            continue
        following = KEYWORD.search(text, section.end())
        source = text[section.end():following.start() if following else len(text)]
        activity = ACTIVITIES.search(source)
        if activity is None or row in guesses:
            raise ValueError(f'Native solution {row} lacks one activity guess')
        guesses[row] = activity[1]
    if sorted(guesses) != list(range(count)):
        raise ValueError('Native activity guesses differ from the active reactor axis')
    return ''.join(f'SOLUTION_MODIFY {row}\n -activities\n{values}'
                   for row,values in guesses.items())+'END\n'


def materialize(raw, native_h_o_and_water):
    """Replace the H and O totals (mol) and solvent mass (kg) of each solution.

    Row i supplies the native values for reactor i. The caller validates the
    full reread component vector and temperature/pressure before solving.
    """
    totals=np.asarray(native_h_o_and_water,dtype=float)
    if (totals.ndim!=2 or totals.shape[1]!=3 or not len(totals) or
            not np.all(np.isfinite(totals)&(totals>0.))):
        raise ValueError('Pending feed totals must be positive finite native H, O and water quantities')
    text=raw.decode('utf-8')
    sections=list(SOLUTION.finditer(text))
    if sorted(int(section[1]) for section in sections)!=list(range(len(totals))):
        raise ValueError('Pending native solutions do not match the submitted reactor rows')
    parts=[]
    previous=0
    for section in sections:
        following=KEYWORD.search(text,section.end())
        end=following.start() if following is not None else len(text)
        state=text[section.start():end]
        for field,value in zip(WATER_FIELDS,totals[int(section[1])],strict=True):
            state,count=WATER_LINES[field].subn(lambda match:match[1]+format(value,'.17g'),state)
            if count!=1:
                raise ValueError(f'Pending solution {section[1]} must have one {field} field')
        parts.extend((text[previous:section.start()],state))
        previous=end
    parts.append(text[previous:])
    return ''.join(parts).encode('utf-8')


def bind_native_solution(engine, concentration, volume_m3, pending_path, *, method='full_raw', activity_guess=None):
    """Assign absolute explicit-water inventories and verify native readback."""
    partitioned=getattr(engine,'bind_partitioned',None)
    if partitioned is not None:
        if activity_guess is not None:
            raise ValueError('Native activity guesses belong to an individual reactor partition')
        return partitioned(concentration,volume_m3,pending_path,method)
    c=np.asarray(concentration,dtype=float)
    volume=np.asarray(volume_m3,dtype=float)
    if (tuple(engine.components[:3])!=('H2O','H','O') or c.shape!=(engine.n,len(engine.components))
            or volume.shape!=(engine.n,) or not np.isfinite(c).all()
            or not np.all(np.isfinite(volume)&(volume>0))):
        raise ValueError('Invalid conserved native solution or liquid capacity')
    engine.check(engine.rm.SetConcentrations(np.ascontiguousarray(c.T).ravel()),'assign transported components')
    liters=(1000.*volume)*engine.scaling.factor
    water,h,o=c[:,:3].T
    gfw=float(np.asarray(engine.rm.GetGfw())[0])
    native_totals=np.column_stack(((2*water+h)*liters,(water+o)*liters,water*liters*gfw*1e-3))
    if method=='targeted':
        # The native concentration setter assigns all other solutes and charge.
        # A MODIFY block corrects only the explicit solvent inventory it carries.
        if not np.all(np.isfinite(native_totals)&(native_totals>0.)):
            raise ValueError('Targeted native solvent totals must be finite and positive')
        change=''.join(f'SOLUTION_MODIFY {i}\n -total_h {h:.17g}\n'
                       f' -total_o {o:.17g}\n -mass_water {mass:.17g}\n'
                       for i,(h,o,mass) in enumerate(native_totals))
        engine.check(engine.rm.RunString(True,False,False,change+'END\n'),'update conserved native solvent')
        solution_volume=np.asarray(engine.rm.GetSolutionVolume(),dtype=float)
    elif method=='full_raw':
        raw=engine.dump_native(pending_path)
        state=materialize(raw,native_totals)
        engine.check(engine.rm.RunString(True,False,False,normalize_native_input(state.decode())),'restore conserved pending feed')
        solution_volume=np.empty(engine.n)
        text=state.decode('utf-8')
        for section in SOLUTION.finditer(text):
            following=KEYWORD.search(text,section.end())
            end=following.start() if following else len(text)
            match=re.search(r'(?m)^[ \t]*-soln_vol[ \t]+([^\r\n]+)',text[section.end():end])
            if match is None:
                raise ValueError('The native solution is missing its original volume')
            solution_volume[int(section[1])]=float(match[1])
    else:
        raise ValueError('Invalid native solution assignment method')
    if activity_guess is not None:
        conserved = engine.concentration().copy()
        engine.check(engine.rm.RunString(True,False,False,activity_guess),'seed native aqueous activities')
        np.testing.assert_array_equal(engine.concentration(),conserved)
    np.testing.assert_allclose(engine.concentration(),c,rtol=1e-11,atol=1e-12)
    if solution_volume.shape!=(engine.n,) or not np.all(np.isfinite(solution_volume)&(solution_volume>0)):
        raise ValueError('The assigned native solution must have positive volume')
    return np.column_stack((native_totals,solution_volume))


def advance_materialized(engine, concentration, volume_m3, time_s, dt_s, pending_path, *,
                         method='full_raw', capture=None, saturation_phases=(), activity_guess=None):
    """Run the original finite chemistry after a conserved, reread pending feed."""
    if not np.isfinite(time_s) or not np.isfinite(dt_s) or dt_s<0. or time_s<engine.time:
        raise ValueError('Invalid materialized reaction clock')
    partitioned=getattr(engine,'advance_partitioned',None)
    if partitioned is not None:
        extra={'capture':capture} if capture is not None else {}
        if saturation_phases:
            extra['saturation_phases']=saturation_phases
        return partitioned(concentration,volume_m3,time_s,dt_s,pending_path,method,**extra)
    bind_native_solution(engine,concentration,volume_m3,pending_path,method=method,activity_guess=activity_guess)
    return solve_bound_feed(engine,concentration,time_s,dt_s,capture=capture,saturation_phases=saturation_phases)


def solve_bound_feed(engine, concentration, time_s, dt_s, *, capture=None, saturation_phases=()):
    """Advance a trial whose complete native feed was already assigned."""
    if not np.isfinite(time_s) or not np.isfinite(dt_s) or dt_s<0. or time_s<engine.time:
        raise ValueError('Invalid materialized reaction clock')
    engine.check(engine.rm.SetTime(time_s),'materialized feed reaction time')
    engine.check(engine.rm.SetTimeStep(dt_s),'materialized feed reaction duration')
    if capture is None:
        engine.check(engine.rm.RunCells(),'materialized feed native reaction')
    else:
        from geochemistry.rc3.native_failure import run_cells

        run_cells(engine,'materialized feed native reaction',capture,concentration)
    engine.time=time_s
    headers=tuple(map(str,engine.rm.GetSelectedOutputHeadings()))
    if headers!=engine.head or not engine.native_solution_scalars:
        raise ValueError('Unexpected native chemistry result layout')
    selected=np.asarray(engine.rm.GetSelectedOutput()).reshape(len(headers),engine.n).T
    nphase=len(engine.phases)
    minerals=(np.where(engine.modes=='equilibrium',selected[:,2:2+nphase],0.)
              +np.where(engine.modes=='kinetic',selected[:,2+nphase:2+2*nphase],0.))
    offset=2+3*nphase
    extra=selected[:,offset+4:offset+4+engine.native_extra_count].copy()
    scalars=selected[:,offset:offset+4].copy()
    engine._checkpoint_exact_state=scalars.copy(),extra.copy()
    answer=dict(c=engine.concentration(),stock_mol=minerals/engine.scaling.factor[:,None]+engine.inert,
                native_extra=extra,native_solution_scalars=scalars,pH=selected[:,0].copy())
    if saturation_phases:
        indices=[engine.phases.index(name) for name in saturation_phases]
        si=selected[:,2+2*nphase:2+3*nphase][:,indices]
        valid=np.isfinite(si)&(si!=-99.99)
        answer.update(saturation_index=np.where(valid,si,np.nan),saturation_index_valid=valid)
    return answer
