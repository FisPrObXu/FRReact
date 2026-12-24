"""Native independent reactors for the fixed-temperature comparison."""
from pathlib import Path
from tempfile import TemporaryDirectory
import re

import numpy as np
from .gem_aqueous import oxygen
from .gem_system import fingerprint, require
from .rm_point import aqueous_name
from .g1_native_equilibrium import snapshot_blocks, unpack_snapshot
from .charge_policy import MODES, KNOB_NAMES
from geochemistry.rc3.fluids import ATM_PA
from geochemistry.rc3.database_input import phreeqc_database
from geochemistry.v200.aqueous_preparation import raw_state


class PointBatch:
    def __init__(self, table, spec, phases, dissolve):
        require(fingerprint(table)==spec['source'], 'Table mismatch')
        self.table, self.spec = table, spec
        self.phases = list(phases)
        self.dissolve = set(dissolve)
        self.rows = rows = {r['key']:r for r in table['species']}
        self.axes = spec['axes']
        self.names = list(map(aqueous_name,spec['aqueous']))+['H2','O2']
        self.water = self.names.index('H2O')
        self.water_mass = rows['H2O(aq)']['mass_kg_mol']
        self.masters = [spec['aqueous'].index(k) for k in spec['masters']]
        self.minerals = [spec['aliases'][k] for k in self.phases]
        self.T = spec['temperature_C']
        self.P = spec['pressure_Pa']/ATM_PA
        def atoms(comp):
            return [comp.get(k,0.) for k in self.axes]
        self.atom_aq = np.array([atoms(rows[k]['atoms']) for k in spec['aqueous']]+
                                [atoms({'H':2}),atoms({'O':2})])
        self.z = np.array([rows[k]['charge'] for k in spec['aqueous']]+[0.,0.])
        self.atom_s = np.array([atoms(rows[k]['atoms']) for k in phases]).reshape(-1,len(self.axes))
        self.alka = np.array([table['valence'][k] if k not in ('B','C','N','S','Sred','Si','P')
                              else {'N':-1,'S':-2,'P':-3}.get(k,0.) for k in self.axes[2:]])
        rx = spec['reactions']
        self.secondary = [j for j,k in enumerate(spec['aqueous']) if k in rx]
        keys = [spec['aqueous'][j] for j in self.secondary]+self.phases
        self.coefs = np.array([rx[k]['components'] for k in keys])
        self.logk = np.array([rx[k]['dissociation'] for k in keys])
        expr = ['TC','PRESSURE','-LA("H+")','TOT("water")','CHARGE_BALANCE','MU','SOLN_VOL',
                'LK_SPECIES("OH-")']
        for fn,names in [('MOL',self.names),('LA',self.names),('EQUI',self.minerals),('SI',self.minerals)]:
            expr.extend(f'{fn}("{k}")' for k in names)
        self.columns = [f'c{i}' for i in range(len(expr))]
        self.punch = ('SELECTED_OUTPUT 1\n -reset false\n -high_precision true\nUSER_PUNCH 1\n -headings '+
                      ' '.join(self.columns)+'\n -start\n'+
                      ''.join(f'{10*j} PUNCH {s}\n' for j,s in enumerate(expr,1))+' -end\nEND\n')

    def deck(self, index, fluid, solid, guess=None):
        require(set(fluid)<=set(self.axes)-{'O'} and set(solid)==set(self.phases)
                and all(np.isfinite(x) and x>=0. for x in (*fluid.values(),*solid.values())),
                'Unexpected aqueous or solid entry')
        totals = [fluid.get(k,0.) for k in self.axes[2:]]
        raw = dict(temp=self.T,pressure=self.P,pH=6.,pe=2.,mu=.6,ah2o=.98,mass_water=1.,
                   total_h=fluid['H'],total_o=oxygen(self.table['valence'],fluid),cb=0.,
                   total_alkalinity=self.alka@totals)
        if guess:
            for k in ('pH','pe','mu','ah2o'):
                raw[k] = guess[k]
        text = f'SOLUTION_RAW {index}\n'+''.join(f'  -{k} {v:.17g}\n' for k,v in raw.items())
        text += '  -totals\n'+''.join(f'    {k} {v:.17g}\n' for k,v in zip(self.axes[2:],totals) if v>0.)
        if guess:
            text += '  -activities\n'+''.join(f'    {k} {v:.17g}\n' for k,v in guess['activities'].items())
        if self.phases:
            text += f'EQUILIBRIUM_PHASES {index}\n'
            for k,name in zip(self.phases,self.minerals):
                flag = ' dissolve_only' if k in self.dissolve else ''
                text += f' {name} 0 {solid[k]:.17g}{flag}\n'
        return text+'END\n'

    def run(self, db, jobs, *, restart=None, guesses=None):
        import phreeqcrm
        n = len(jobs)
        rm = phreeqcrm.PhreeqcRM(n,1)
        rm.SetErrorHandlerMode(0)
        rm.SetScreenOn(False)
        def checked(rc):
            if rc not in (None,0):
                raise ValueError(rm.GetErrorString())
        with phreeqc_database(db) as loadable:
            checked(rm.LoadDatabase(str(loadable)))
        # This solution declares the RM component list only. It is never reacted.
        basis = (f'SOLUTION 1\n temp {self.T}\n pressure {self.P:.17g}\n pH 6\n units mol/kgw\n'+
                 ''.join(f' {k} 1e-5\n' for k in self.axes[2:])+'END\n')
        checked(rm.RunString(False,True,False,basis))
        require(rm.FindComponents()==len(self.axes)+2 and
                list(rm.GetComponents())==['H2O','H','O','Charge']+self.axes[2:], 'RM component discovery')
        for prop in ['SetPorosity','SetSaturationUser','SetRepresentativeVolume']:
            checked(getattr(rm,prop)([1.]*n))
        checked(rm.SetSelectedOutputOn(True))
        checked(rm.SetTimeStep(0.))
        import os
        knob_values = MODES['difficult']
        if os.getenv("FRREACT_PHREEQC_TOLERANCE") != "historical":
            # KNOBS follows SELECTED_OUTPUT: retain output precision without its solver tolerance.
            knob_values = (1e-8, *knob_values[1:])
        knobs = 'KNOBS\n'+''.join(f' -{k} {str(v).lower()}\n' for k,v in
                                  zip(KNOB_NAMES,knob_values,strict=True))+'END\n'
        checked(rm.RunString(True,False,False,self.punch+knobs))
        if restart is None:
            deck = ''.join(self.deck(j,fluid,solid,(guesses or {}).get(j)) for j,(fluid,solid) in enumerate(jobs))
            checked(rm.RunString(True,False,False,deck))
            checked(rm.SetTemperature([self.T]*n))
            checked(rm.SetPressure([self.P]*n))
            checked(rm.RunCells())
            require(list(rm.GetSelectedOutputHeadings())==self.columns,'Wrong selected output')
            values = np.array(rm.GetSelectedOutput()).reshape(len(self.columns),n).T.copy()
        else:
            raw, values = restart
            checked(rm.RunString(True,False,False,raw+'\nEND\n'))
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)/'state.raw'
            checked(rm.SetDumpFileName(str(dest)))
            checked(rm.DumpModule(True,False))
            return dest.read_text(),values

    def solve(self, db, jobs):
        raw,values = self.run(db,jobs)
        try:
            return raw,values,self.audit(jobs,raw,values),[]
        except ValueError as exc:
            if not str(exc).startswith(('Physical inventory','Oxygen projection','Charge or ionic','Affinity ')):
                raise
        # Only replace numerical starting estimates. Reassemble the same
        # input inventory, oxygen, alkalinity, stock, and bounds from jobs.
        blocks = [{} for _ in jobs]
        for tag,i,body in snapshot_blocks(raw):
            blocks[int(i)][tag] = body
        guesses, failures = {},[]
        for j,(state,job) in enumerate(zip(blocks,jobs,strict=True)):
            single = ''.join(f'    {k} 0\n{s}' for k,s in state.items())
            try:
                self.audit([job],single,values[j:j+1])
            except ValueError as exc:
                if not str(exc).startswith(('Physical inventory','Oxygen projection','Charge or ionic','Affinity ')):
                    raise
                guesses[j] = raw_state(unpack_snapshot(state)[0])
                failures.append(dict(index=j,reason=str(exc),raw=single,values=values[j].tolist()))
        require(guesses,'Cannot isolate native rejection')
        retried,out = self.run(db,jobs,guesses=guesses)
        keep = [j for j in range(len(jobs)) if j not in guesses]
        require(np.array_equal(values[keep],out[keep]),'Retry altered another reactor')
        return retried,out,self.audit(jobs,retried,out),failures

    def audit(self, jobs, raw, values):
        require(values.shape==(len(jobs),len(self.columns)) and np.isfinite(values).all(),'Invalid output')
        states = [{} for _ in jobs]
        for tag,j,text in snapshot_blocks(raw):
            require(0<=int(j)<len(jobs) and tag not in states[int(j)],'Duplicate RM state')
            states[int(j)][tag] = text
        n = len(self.names)
        ns = len(self.phases)
        results = []
        for (fluid,solid), row, blocks in zip(jobs,values,states,strict=True):
            require(set(blocks)==({'SOLUTION_RAW','EQUILIBRIUM_PHASES_RAW'} if ns else {'SOLUTION_RAW'}),
                    'Incomplete local state')
            q = unpack_snapshot(blocks)[2]
            temp,pressure,ph,kg,cb,mu,vol = row[:7]
            require(temp==q['temp']==self.T and abs(pressure-self.P)<1.e-11 and
                    abs(q['pressure']-self.P)<1.e-11 and kg>0 and vol>0 and
                    np.allclose([ph,kg,cb,mu,vol],[q[k] for k in ('pH','mass_water','cb','mu','soln_vol')],
                                rtol=1.e-12,atol=1.e-15),'Different raw water')
            x = row[8:8+n]*kg
            la = row[8+n:8+2*n]
            stock = row[8+2*n:8+2*n+ns]
            si = row[8+2*n+ns:]
            prior = np.array([solid[k] for k in self.phases])
            require((x>=0.).all() and (stock>=0.).all() and abs(ph+la[self.names.index('H+')])<1.e-10,
                    'Invalid species or pH')
            if ns:
                fields = re.findall(r'-(component|moles|dissolve_only|si)\s+(\S+)',blocks['EQUILIBRIUM_PHASES_RAW'])
                expected = {name:(stock[j],int(k in self.dissolve),0.) for j,(name,k) in
                            enumerate(zip(self.minerals,self.phases))}
                native = {}
                for k,v in fields:
                    if k=='component':
                        name=v
                        native[name]={}
                    else:
                        native[name][k]=float(v)
                require({name:(d['moles'],d['dissolve_only'],d['si']) for name,d in native.items()}==expected,
                        'Different raw phases')
            water = x[self.water]
            aq = x@self.atom_aq
            ic = np.array([fluid['H'],oxygen(self.table['valence'],fluid)]+[fluid.get(k,0.) for k in self.axes[2:]])
            raw_ic = np.array([q['total_h'],q['total_o']]+[q['totals'].get(k,0.) for k in self.axes[2:]])
            total = ic+prior@self.atom_s
            err = aq+stock@self.atom_s-total
            limits = 1.e-12+1.e-11*np.abs(total)
            require((abs(err)<=limits).all() and (abs(aq-raw_ic)<=1.e-12+1.e-11*abs(aq)).all()
                    and abs(err[1])<1.e-10 and abs(water*self.water_mass-kg)<1.e-11,
                    f'Physical inventory {err} {aq-raw_ic} {water*self.water_mass-kg}')
            require(abs(cb)<1.e-12 and abs(x@self.z-cb)<1.e-12 and
                    abs(x@(self.z**2)/(2*kg)-mu)<1.e-8,'Charge or ionic strength')
            # The other engine stores O as a dependent component. Bound the
            # omitted degree of freedom explicitly before projecting onto that basis.
            discrepancy = aq[1]-oxygen(self.table['valence'],dict(zip(self.axes[2:],aq[2:]),H=aq[0]))
            require(abs(discrepancy)<1.e-12,'Oxygen projection loses redox inventory')
            # PHREEQC applies its own pressure term even with only log K
            # supplied. Read it from the native water dissociation constant,
            # independently of the returned phase assemblage. Track it apart
            # from the mass-action error. Never change the returned SI.
            shift = row[7]+self.spec['reactions']['OH-']['dissociation']
            pred = self.coefs@la[self.masters]-self.logk+self.coefs[:,1]*shift
            active = x[self.secondary]/kg>1.e-13
            dev = abs(pred[:len(active)]-la[self.secondary])[active].max(initial=0.)
            require(dev<1.e-7,f'Wrong aqueous activities {dev}')
            gap = 0.
            for j,k in enumerate(self.phases):
                bound = k in self.dissolve
                if bound and prior[j]==0.:
                    require(stock[j]==0.,'Forbidden precipitation')
                    continue
                require(abs(pred[len(active)+j]-si[j])<1.e-7,'Wrong saturation index '+k)
                if bound:
                    require(stock[j]<=prior[j]*(1.+1.e-14),'Exceeded finite stock')
                upper = bound and np.isclose(stock[j],prior[j],rtol=1.e-14,atol=0.)
                violation = max(-si[j],0.) if upper else max(si[j],0.) if stock[j]==0. else abs(si[j])
                require(violation<1.e-7,f'Affinity {k} {violation}')
                gap = max(gap,violation)
            metrics = [abs(err).max(),abs(cb),abs(discrepancy),dev,gap,abs(x[-2]),abs(x[-1]),shift]
            results.append((stock,[water,raw_ic[0],*raw_ic[2:]],vol/1000.,ph,metrics))
        return results
