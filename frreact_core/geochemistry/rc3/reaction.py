"""Independent-cell PhreeqcRM with explicitly scaled rock, water and minerals."""
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from .fluids import ATM_PA,database_binding,master_species,solution_block
from .database_input import phreeqc_database
from .runtime import engine_sha256
from .raw_totals import native_input_file, normalize_native_input
from .kinetic_options import deck_options
from .kinetic_laws import LAW, compile_surface_rate

PHASE=re.compile(r'^[A-Za-z0-9_()+.:-]+$')


@dataclass
class Scaling:
    bulk_L: np.ndarray
    water_L: np.ndarray
    phi: np.ndarray
    saturation: np.ndarray
    representative_L: np.ndarray
    factor: np.ndarray

    @classmethod
    def create(cls,bulk_m3,water_m3,representative_L,saturation=1.):
        b=np.asarray(bulk_m3,float)*1000; w=np.asarray(water_m3,float)*1000
        rv=np.broadcast_to(np.asarray(representative_L,float),b.shape).copy()
        s=np.broadcast_to(np.asarray(saturation,float),b.shape).copy()
        if b.ndim!=1 or not b.size or b.shape!=w.shape or not np.all(np.isfinite(b)&np.isfinite(w)&np.isfinite(rv)&np.isfinite(s)&(b>0)&(w>0)&(rv>0)&(s>0)&(s<=1)):
            raise ValueError('invalid reaction volume')
        p=w/b/s
        if np.any(p>1+1e-12):raise ValueError('water exceeds pore capacity')
        return cls(b,w,np.minimum(p,1.),s,rv,rv/b)

    def phase_input(self, stock, option):
        # PHREEQCRM option 2 takes mol/L of rock; option 0 takes mol/L of RV.
        normalized=np.asarray(stock)*self.factor[:,None]
        denom=self.representative_L*(1-self.phi) if option==2 else self.representative_L
        if np.any((denom==0)&np.any(normalized!=0,axis=1)):raise ValueError('option 2 cannot store solid on zero-rock support; use option 0 for wall allocations')
        return np.divide(normalized,denom[:,None],out=np.zeros_like(normalized),where=denom[:,None]>0)


class ReactionInput:
    """Compile the same cell model used by native initialization and checkpoint checks."""

    def __init__(self,database_id,recipes,recipe_ids,scaling,phase_names,inventory_mol,surface_m2,
                 definitions,stock_units=2,*,component_h2o=False,native_solution_scalars=False,
                 diagnostic_native_extra=(),database_override=None,observe_phases=(),component_basis_phases=(),
                 kinetic_cvode=False, kinetic_controls=None):
        if type(kinetic_cvode) is not bool:
            raise ValueError('kinetic_cvode must be boolean')
        options=deck_options('cvode' if kinetic_cvode else 'rk',
                             {} if kinetic_controls is None else kinetic_controls)
        self.db,self.database_sha256=database_binding(database_id,database_override)
        self.scaling=scaling; n=len(scaling.bulk_L); self.n=n
        self.initial_stock=np.asarray(inventory_mol,float); self.phases=tuple(phase_names)
        self.stock_units=stock_units
        self.component_h2o=bool(component_h2o)
        self.native_solution_scalars=bool(native_solution_scalars)
        self.modes=np.full((n,len(phase_names)),'inactive',dtype='U12')
        self.area_internal=np.asarray(surface_m2,float)*scaling.factor[:,None]
        if self.initial_stock.shape!=self.area_internal.shape or self.initial_stock.shape!=(n,len(self.phases)) or np.any(~np.isfinite(self.initial_stock)|(self.initial_stock<0)) or np.any(~np.isfinite(self.area_internal)|(self.area_internal<0)):
            raise ValueError('invalid per-cell phase inventory or area')
        if stock_units not in (0,2) or len(definitions)!=n or len(recipe_ids)!=n or len(set(self.phases))!=len(self.phases) or any(not PHASE.fullmatch(x) for x in self.phases):
            raise ValueError('invalid reaction definition dimensions or names')
        rec={r['recipe_id']:r for r in recipes}
        if len(rec)!=len(recipes) or any(x['database_id']!=database_id for x in rec.values()) or any(k not in rec for k in recipe_ids):raise ValueError('invalid reaction recipe identity')
        ix={key:i for i,key in enumerate(rec,1)}
        master=master_species(self.db)
        text=[solution_block(r,ix[k],master)[0] for k,r in rec.items()]
        opts=scaling.phase_input(self.initial_stock,stock_units)
        ic=np.full((7,n),-1,np.int32);ic[0]=[ix[k] for k in recipe_ids]
        phase_blocks=[]; kinetics_blocks=[]; rates={}
        self.inert=np.zeros_like(self.initial_stock)
        for cell,cfg in enumerate(definitions):
            e=[]; kin=[]
            for j,phase in enumerate(self.phases):
                d=cfg.get(phase); amount=opts[cell,j]
                if d is None:
                    if amount or self.area_internal[cell,j]:raise ValueError('stock without reaction configuration')
                    continue
                mode=d['reaction_mode']; self.modes[cell,j]=mode
                if mode=='inert':
                    self.inert[cell,j]=self.initial_stock[cell,j];continue
                if mode=='equilibrium':
                    modifier=' dissolve_only' if d.get('dissolve_only',False) else ''
                    e.append(f' {phase} {float(d.get("target_si",0.)): .17g} {amount:.17g}'+modifier)
                elif mode=='kinetic':
                    name=f'RC3_{j}'
                    if d.get('kinetic_law')==LAW:
                        parameters,tol,script=compile_surface_rate(
                            d,phase,self.area_internal[cell,j],scaling.factor[cell])
                    elif d.get('kinetic_law')=='constant_specific_surface_rate':
                        k=float(d['kinetic_parameters']['rate_mol_m2_s'])
                        if not np.isfinite(k) or k<0:
                            raise ValueError('invalid kinetic rate')
                        a=float(self.area_internal[cell,j]/(self.initial_stock[cell,j]*scaling.factor[cell])) if amount>0 else 0.
                        parameters=(k,a)
                        tol=max(1e-21,amount*scaling.representative_L[cell]*1e-10)
                        script='10 SAVE M*PARM(1)*PARM(2)*TIME'
                    else:
                        raise ValueError('unimplemented kinetic law')
                    if name in rates and rates[name]!=script:
                        raise ValueError('each phase must have one kinetic law per native module')
                    rates[name]=script
                    packed=' '.join(f'{q:.17g}' for q in parameters)
                    kin.append(f'{name}\n -formula {phase} 1\n -m {amount:.17g}\n -m0 {amount:.17g}\n -parms {packed}\n -tol {tol:.17g}')
                else:raise ValueError('unimplemented mineral mode')
            if e:
                ic[1,cell]=cell+1;phase_blocks.append(f'EQUILIBRIUM_PHASES {cell+1}\n'+'\n'.join(e)+'\n')
            if kin:
                ic[6,cell]=cell+1
                kinetics_blocks.append(f'KINETICS {cell+1}\n'+options+'\n'.join(kin)+'\n')
        for name in rates:
            text.append(f'RATES\n{name}\n-start\n{rates[name]}\n-end\n')
        self.head=('pH','charge_equiv',*(f'eq_{j}' for j in range(len(self.phases))),
                   *(f'kin_{j}' for j in range(len(self.phases))),*(f'si_{j}' for j in range(len(self.phases))))
        expr=['-LA("H+")','CHARGE_BALANCE']
        expr.extend(f'EQUI("{p}")' for p in self.phases)
        expr.extend(f'KIN("RC3_{j}")' if f'RC3_{j}' in rates else '0' for j in range(len(self.phases)))
        expr.extend(f'SI("{p}")' for p in self.phases)
        if self.native_solution_scalars:
            self.head+=('raw_total_h_mol','raw_total_o_mol','raw_water_kg','raw_solution_volume_L')
            expr.extend(('TOTMOLE("H")','TOTMOLE("O")','TOT("water")','SOLN_VOL'))
        self.native_extra_expressions=tuple(diagnostic_native_extra)
        self.native_extra_count=len(self.native_extra_expressions)
        for i,expression in enumerate(diagnostic_native_extra):
            # Only internal diagnostic callers supply expressions. Do not
            # expose a general PHREEQC BASIC input through scenario data.
            if '\n' in expression or '\r' in expression:raise ValueError('invalid diagnostic scalar')
            self.head+=(f'raw_extra_{i}',)
            expr.append(expression)
        # PHREEQC tests O at 0.01 times this tolerance. A 1e-14
        # setting demanded sub-binary64 closure in real wet cells.
        # The independently computed transport ledger remains unchanged.
        solver_options=('KNOBS\n -convergence_tolerance 1e-13\n'
                        if any('prepared_solution_raw' in row for row in recipes) else '')
        self.observed_phases=tuple(observe_phases)
        if len(set(self.observed_phases))!=len(self.observed_phases) or any(
                not PHASE.fullmatch(p) or p in self.phases for p in self.observed_phases):
            raise ValueError('invalid observation phase names')
        base_head=self.head
        self.head+=tuple(f'obs_si_{j}' for j in range(len(self.observed_phases)))
        prefix=''.join(text+['END\n']+phase_blocks+kinetics_blocks)
        def deck(head, expressions):
            return prefix+('SELECTED_OUTPUT 1\n -reset false\n -high_precision true\n'
                'USER_PUNCH 1\n -headings '+' '.join(head)+'\n -start\n'+
                '\n'.join(f'{10*(i+1)} PUNCH {x}' for i,x in enumerate(expressions))+
                '\n -end\n'+solver_options+'END\n')
        self._model_deck=deck(base_head,expr)
        self.deck=deck(self.head,expr+[f'SI("{p}")' for p in self.observed_phases]) if self.observed_phases else self._model_deck
        self.component_basis_phases=tuple(component_basis_phases)
        if len(set(self.component_basis_phases))!=len(self.component_basis_phases) or not set(self.component_basis_phases)<=set(self.phases):
            raise ValueError('component discovery phases must be distinct configured phase names')
        self._recipe_records=rec
        self._initial_mapping=ic

    def model_identity(self):
        h=hashlib.sha256(self._model_deck.encode())
        for a in (self.scaling.bulk_L,self.scaling.water_L,self.scaling.phi,self.scaling.saturation,
                  self.scaling.representative_L,self.initial_stock,self.area_internal):
            h.update(np.ascontiguousarray(a,dtype='<f8').tobytes())
        h.update(str((self.stock_units,self.component_h2o)).encode())
        if self.component_basis_phases:
            h.update(json.dumps(self.component_basis_phases).encode())
        return dict(database_sha256=self.database_sha256,model_sha256=h.hexdigest(),n=self.n)


class ReactionModule(ReactionInput):
    def __init__(self,database_id,recipes,recipe_ids,scaling,phase_names,inventory_mol,surface_m2,definitions,
                 stock_units=2,*,component_h2o=False,native_solution_scalars=False,diagnostic_native_extra=(),
                 database_override=None,native_threads=1,observe_phases=(),component_basis_phases=(),
                 kinetic_cvode=False, kinetic_controls=None):
        import phreeqcrm
        super().__init__(database_id,recipes,recipe_ids,scaling,phase_names,inventory_mol,surface_m2,
                         definitions,stock_units,component_h2o=component_h2o,
                         native_solution_scalars=native_solution_scalars,diagnostic_native_extra=diagnostic_native_extra,
                         database_override=database_override,observe_phases=observe_phases,
                         component_basis_phases=component_basis_phases,kinetic_cvode=kinetic_cvode,
                         kinetic_controls=kinetic_controls)
        self.engine_sha256=engine_sha256()
        n=self.n
        rec=self._recipe_records
        ic=self._initial_mapping
        del self._recipe_records,self._initial_mapping
        if type(native_threads) is not int or not 1<=native_threads<=30:
            raise ValueError("invalid native worker count")
        self.rm=phreeqcrm.PhreeqcRM(n,native_threads)
        self.native_threads=int(self.rm.GetThreadCount())
        if self.native_threads!=native_threads and n>=native_threads:
            raise ValueError(f'PhreeqcRM returned {self.native_threads} threads for {native_threads} requested')
        self.rm.SetErrorHandlerMode(0); self.rm.SetScreenOn(False)
        self.check(self.rm.SetComponentH2O(self.component_h2o),'SetComponentH2O')
        with phreeqc_database(self.db) as loadable:
            self.check(self.rm.LoadDatabase(str(loadable)),'LoadDatabase')
        self.check(self.rm.RunString(True,True,False,normalize_native_input(self.deck)),'compile chemistry')
        self.check(self.rm.RunString(True,False,True,'DELETE\n -all\nEND\n'),'clear workers')
        if self.component_basis_phases:
            # A zero-inventory assemblage on InitialPhreeqc exposes the
            # common basis to FindComponents. Its number is outside all
            # worker phase mappings, and it is never run or distributed.
            basis=(f'EQUILIBRIUM_PHASES {n+1}\n'+
                   ''.join(f' {phase} 0 0\n' for phase in self.component_basis_phases)+'END\n')
            self.check(self.rm.RunString(False,True,False,basis),'register uncoupled component basis')

        num=self.rm.FindComponents(); self.components=tuple(map(str,self.rm.GetComponents()))
        if num!=len(self.components):raise ValueError('inconsistent FindComponents')
        def row(key,default=None):return np.array([rec[x].get(key) if rec[x].get(key) is not None else default for x in recipe_ids],float)
        self.frozen_fluid=dict(SetDensityUser=row('density_kg_L',1.),
            SetTemperature=row('temperature_C'),SetPressure=row('absolute_pressure_Pa')/ATM_PA)
        for op,value in dict(SetRepresentativeVolume=scaling.representative_L,SetPorosity=scaling.phi,SetSaturationUser=scaling.saturation,
                SetUnitsSolution=2,SetUnitsPPassemblage=stock_units,SetUnitsKinetics=stock_units,SetUnitsSurface=stock_units,
                **self.frozen_fluid,UseSolutionDensityVolume=False,SetSelectedOutputOn=True).items():
            self.check(getattr(self.rm,op)(value),op)
        self.check(self.rm.InitialPhreeqc2Module(ic.ravel()),'Initialize per-cell chemistry')
        self.time=0.
        self._checkpoint_exact_state=None

    def check(self,rc,op):
        if rc not in (None,0):raise ValueError(f'{op}: {self.rm.GetErrorString()} (rc={rc})')

    def concentration(self):
        return np.asarray(self.rm.GetConcentrations(),float).reshape(len(self.components),self.n).T.copy()

    def run(self,c,time_s,dt_s,*,capture=None):
        if not np.isfinite(time_s) or not np.isfinite(dt_s) or dt_s<0 or time_s<self.time:
            raise ValueError('invalid reaction time')
        x=np.asarray(c,float)
        if x.shape!=(self.n,len(self.components)) or not np.isfinite(x).all():raise ValueError('invalid concentrations')
        self.check(self.rm.SetConcentrations(np.ascontiguousarray(x.T).ravel()),'SetConcentrations')
        self.check(self.rm.SetTime(time_s),'SetTime');self.check(self.rm.SetTimeStep(dt_s),'SetTimeStep')
        if capture is None:
            self.check(self.rm.RunCells(),'RunCells')
        else:
            from .native_failure import run_cells

            run_cells(self,'RunCells',capture,x)
        self.time=time_s
        heads=tuple(map(str,self.rm.GetSelectedOutputHeadings()))
        if heads!=self.head:raise ValueError('unexpected selected-output columns')
        out=np.asarray(self.rm.GetSelectedOutput()).reshape(len(heads),self.n).T
        p=len(self.phases); engine_stock=np.where(self.modes=='equilibrium',out[:,2:2+p],0)+np.where(self.modes=='kinetic',out[:,2+p:2+2*p],0)
        native_si=out[:,2+2*p:2+3*p].copy()
        # PHREEQC saturation_index initializes this sentinel and returns
        # before calculation when the phase is not supported by the solution.
        si_valid=np.isfinite(native_si)&(native_si!=-99.99)
        state=dict(c=self.concentration(),pH=out[:,0].copy(),charge_equiv=out[:,1].copy(),
                    stock_mol=engine_stock/self.scaling.factor[:,None]+self.inert,
                    SI=np.where(si_valid,native_si,np.nan),SI_valid=si_valid,SI_native=native_si,
                    internal_stock_mol=engine_stock,representative_water_L=self.scaling.representative_L*self.scaling.phi*self.scaling.saturation)
        if self.native_solution_scalars:state['native_solution_scalars']=out[:,2+3*p:6+3*p].copy()
        offset=2+3*p+4*self.native_solution_scalars
        if self.native_extra_count:
            state['native_extra']=out[:,offset:offset+self.native_extra_count].copy()
        if self.observed_phases:
            observed=out[:,offset+self.native_extra_count:]
            valid=np.isfinite(observed)&(observed!=-99.99)
            state.update(observation_SI=np.where(valid,observed,np.nan),observation_SI_valid=valid)
        if self.native_solution_scalars and self.native_extra_count:
            self._checkpoint_exact_state=(state['native_solution_scalars'].copy(),state['native_extra'].copy())
        return state

    def _write_native_dump(self,path):
        path=Path(path).resolve()
        if path.exists():raise FileExistsError(path)
        self.check(self.rm.SetDumpFileName(str(path)),'SetDumpFileName')
        self.check(self.rm.DumpModule(True,False),'DumpModule')
        return path

    def dump_native(self,path):
        path=self._write_native_dump(path)
        raw=path.read_bytes()
        raw=gzip.decompress(raw) if raw.startswith(b'\x1f\x8b') else raw
        if b'SOLUTION_RAW' not in raw:raise ValueError('native checkpoint lacks solutions')
        return raw

    def dump_native_fingerprint(self,path):
        path=self._write_native_dump(path)
        with path.open('rb') as stream:
            head=stream.read(65536)
            if head.startswith(b'\x1f\x8b') or b'SOLUTION_RAW' not in head:
                raise ValueError('file-based native checkpoint requires an uncompressed solution dump')
            stream.seek(0)
            return hashlib.file_digest(stream,'sha256').hexdigest()

    def identity(self):
        return self.model_identity()|dict(components=self.components)

    def checkpoint(self,out,*,include_native_precision=False,file_native=False):
        out=Path(out);out.mkdir(exist_ok=False)
        path=out/'engine.raw'
        if file_native and not include_native_precision:
            raw_hash=self.dump_native_fingerprint(path)
        else:
            raw=self.dump_native(path)
            raw_hash=hashlib.sha256(raw).hexdigest()
        meta=self.identity()|dict(time_s=self.time,raw_sha256=raw_hash,
            engine_extension_sha256=self.engine_sha256,
            scope='Native RM state plus same-deck initialization contract; caller separately snapshots transport clock and integrated balances.')
        if include_native_precision:
            # The algorithm is currently restricted to explicitly tested DB
            # and fixed internal selected-output expressions.
            from .native_precision import EXTRA,supplement,supplement_extra
            if self.db.name!='PHREEQC_ThermoddemV1.10_15Dec2020.dat' or self.native_extra_expressions!=tuple(EXTRA.values()) or self._checkpoint_exact_state is None:
                raise ValueError('native precision checkpoint is not available for this model')
            values,extras=self._checkpoint_exact_state
            canonical,diffs=supplement(raw,values)
            _,match=supplement_extra(canonical,extras)
            f=out/'native_precision.npz'
            np.savez_compressed(f,values=values,extras=extras)
            meta['native_precision']=dict(schema='rc3-native-solution-precision/1',payload_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                                          decimal_differences=diffs,confirmed_extra_fields=match)
        (out/'checkpoint.json').write_text(json.dumps(meta,indent=2)+'\n')
        return meta

    def restore(self,out,*,file_native=False,solution_precision=None):
        out=Path(out); meta=json.loads((out/'checkpoint.json').read_text()); identity=self.identity()
        if any(meta[k]!=(list(v) if isinstance(v,tuple) else v) for k,v in identity.items()):
            raise ValueError('checkpoint identity mismatch')
        if meta.get('engine_extension_sha256',self.engine_sha256)!=self.engine_sha256:
            raise ValueError('checkpoint native engine checksum mismatch')
        source=out/'engine.raw'
        if solution_precision is not None and ('native_precision' in meta or not self.component_h2o):
            raise ValueError('External native precision requires an explicit-water model without a precision sidecar')
        load_file=file_native and 'native_precision' not in meta and solution_precision is None
        if load_file:
            with source.open('rb') as stream:
                load_file=stream.read(2)!=b'\x1f\x8b'
                if load_file:
                    stream.seek(0)
                    raw_hash=hashlib.file_digest(stream,'sha256').hexdigest()
        if not load_file:
            raw=source.read_bytes()
            # Historical v2.5 snapshots sometimes wrapped an already-compressed native dump.
            for _ in range(2):
                if not raw.startswith(b'\x1f\x8b'):
                    break
                raw=gzip.decompress(raw)
            raw_hash=hashlib.sha256(raw).hexdigest()
        if raw_hash!=meta['raw_sha256']:raise ValueError('checkpoint RAW checksum mismatch')
        t=float(meta['time_s'])
        if not np.isfinite(t) or t<0:raise ValueError('invalid checkpoint time')
        if 'native_precision' in meta:
            from .native_precision import supplement,supplement_extra,EXTRA
            info=meta['native_precision']; f=out/'native_precision.npz'
            if info['schema']!='rc3-native-solution-precision/1' or hashlib.sha256(f.read_bytes()).hexdigest()!=info['payload_sha256']:
                raise ValueError('native-precision payload checksum mismatch')
            if self.db.name!='PHREEQC_ThermoddemV1.10_15Dec2020.dat' or self.native_extra_expressions!=tuple(EXTRA.values()):
                raise ValueError('native-precision restore is unavailable for this model')
            with np.load(f,allow_pickle=False) as z:
                if z['values'].shape!=(self.n,4) or z['extras'].shape!=(self.n,len(EXTRA)):raise ValueError('native-precision axes mismatch')
                text,diffs=supplement(raw,z['values'])
                text,match=supplement_extra(text,z['extras'])
            if diffs!=info['decimal_differences'] or match!=info['confirmed_extra_fields']:
                raise ValueError('native-precision state does not reproduce recorded RAW validation')
        elif solution_precision is not None:
            from .native_precision import supplement

            text,_=supplement(raw,solution_precision)
        elif not load_file:
            text=raw.decode('utf-8')
        if load_file:
            with native_input_file(source) as prepared:
                self.check(self.rm.RunFile(True,False,False,str(prepared)),'restore native RAW file')
        else:
            self.check(self.rm.RunString(True,False,False,normalize_native_input(text)),'restore native RAW')
        self._checkpoint_exact_state=None
        self.check(self.rm.SetTime(t),'restore native clock')
        self.check(self.rm.SetTimeStep(0.),'clear native timestep')
        self.time=t

    def close(self):self.check(self.rm.CloseFiles(),'CloseFiles')
