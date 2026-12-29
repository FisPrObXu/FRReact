"""Single-threaded, rank-local PhreeqcRM cells. Each solve starts from an explicit inventory."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from .gem_system import require
from .rm_ht_database import project, database, names, name, OFFSET

TRACE_RULE='rm-master-activity/1'


def raw(temperature,atm,z,solids,guess=(5.,-1.)):
    text=['SOLUTION_RAW 0',f' -temp {temperature:.15g}',f' -pressure {atm:.17g}',
          f' -pH {guess[0]}',f' -pe {guess[1]+OFFSET}',' -mu 0.35',' -ah2o 0.98',' -mass_water 1.',
          " -total_h %.17g"%z['H']," -total_o %.17g"%z['O'],' -cb 0',' -total_alkalinity 0',' -totals']
    text+=['    %s %.17g'%(i,v) for i,v in z.items() if i not in ('H','O') and v>0]
    if len(guess)>2:
        text.append(' -activities')
        for k,la in guess[2].items():
            text.append(f'   {k} {la:.16g}')
    if solids:
        text+=['EQUILIBRIUM_PHASES 0']
        text+=[' %s 0 %.17g%s'%(k,v,' dissolve_only' if lock else '') for k,(v,lock) in solids.items()]
    return '\n'.join(text+['END',''])


class Cell:
    def __init__(self,t,phases,keys,db,*,compact=False,projection=None):
        import phreeqcrm as rm
        self.tc,self.atm=t['T_K']-273.15,t['P_Pa']/101325.
        if projection is None:
            self.a,self.base,self.rx=project(t,phases)
        else:
            # A reset always gets fresh arrays, output indices and a native
            # worker. Keep its public reaction records private to this cell.
            a,base,rx=projection
            self.a,self.base=dict(a),list(base)
            self.rx=[dict(r,coeff=list(r['coeff'])) for r in rx]
        self.keys,self.phases,self.db=keys,phases,db
        self.aq=[k for k,v in self.a.items() if v['state']=='Aqueous' and k!='e-']
        rows=[self.a[k] for k in self.aq]
        def atoms(k):
            return [self.a[k]['atoms'].get(x,0.) for x in keys]
        self.atom=np.array([atoms(k) for k in self.aq])
        self.stoich=np.array([atoms(k) for k in phases])
        self.charge=np.array([v['charge'] for v in rows])
        self.volume=np.array([v['V_m3_mol'] for v in rows])
        self.water=self.aq.index('H2O(aq)')
        self.labels_phase=[name(k) for k in phases]
        self.target=np.array([r['logK'] for r in self.rx])
        self.coef=np.array([r['coeff'] for r in self.rx])
        self.secondary=len(self.rx)-len(phases)
        self.solid_masters=self.coef[self.secondary:]!=0
        tc,atm=self.tc,self.atm
        a,rx=self.a,self.rx
        node=rm.PhreeqcRM(1,1)
        self.node=node
        node.SetErrorHandlerMode(0)
        node.SetScreenOn(False)
        check=self.check
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'point.dat'
            path.write_text(self.db)
            check(node.LoadDatabase(str(path)))
        basis=f'SOLUTION 1\n temp {tc}\n pressure {atm:.17g}\n pH 6\n units mol/kgw\n'
        basis+=''.join(' '+k+' 1e-6\n' for k in names if k not in ('H','O'))+'END\n'
        check(node.RunString(False,True,False,basis))
        self.compact=compact
        if compact:
            check(node.SetSpeciesSaveOn(True))
        count=node.FindComponents()
        require(count==len(names)+2,'Invalid RM components '+str(node.GetComponents()))
        for op in ('SetPorosity','SetSaturationUser','SetRepresentativeVolume'):
            check(getattr(node,op)([1.]))
        check(node.SetSelectedOutputOn(True))
        check(node.SetTimeStep(0.))
        cols=dict(T='TC',P='PRESSURE',pH='-LA("H+")',pe='-LA("e-")',kg='TOT("water")',
                  cb='CHARGE_BALANCE',I='MU',V='SOLN_VOL',aw='ACT("H2O")')
        for i,row in a.items():
            if row['state']!='Aqueous' or i=='e-':continue
            cols['m:'+i]='MOL("'+name(i)+'")'
            cols['la:'+i]='LA("'+name(i)+'")'
        for r in rx:
            cols['lk:'+r['key']]=('LK_PHASE' if r['solid'] else 'LK_SPECIES')+'("'+r['label']+'")'
            if r['solid']:
                cols['si:'+r['key']]='SI("'+r['label']+'")'
                cols['eq:'+r['key']]='EQUI("'+r['label']+'")'
        self.cols=list(cols)
        if compact:
            species=list(node.GetSpeciesNames())
            require(set(species)=={name(k) for k in self.aq},'Wrong native RM species')
            position={k:i for i,k in enumerate(species)}
            self.mapping=np.array([position[name(k)] for k in self.aq])
            # GetSpeciesConcentrations may round an extremely dilute master to
            # zero even though PHREEQC uses its finite LA in a mineral SI.
            # Read native master LA as well. No added atoms or activity floor.
            direct={'la:'+k for k in self.base[:-1]}
            aqueous={k:i for i,k in enumerate(self.aq)}
            self.master_position=np.array([aqueous[k] for k in self.base[:-1]])
            self.native_columns=np.array([i for i,k in enumerate(self.cols)
                                          if not k.startswith(('m:','la:')) or k in direct])
            cols={self.cols[i]:cols[self.cols[i]] for i in self.native_columns}
        labels=['x'+str(j) for j in range(len(cols))]
        out='SELECTED_OUTPUT 1\n -reset false\n -high_precision true\nUSER_PUNCH 1\n -headings '+' '.join(labels)+'\n -start\n'
        funcs=list(cols.values())
        out+=''.join(f'{10+i} PUNCH '+', '.join(funcs[i:i+24])+'\n'
                     for i in range(0,len(funcs),24))+' -end\nEND\n'
        tol='1e-12'
        out+=f'KNOBS\n -iterations 100\n -convergence_tolerance {tol}\n -diagonal_scale true\nEND\n'
        check(node.RunString(True,False,False,out))
        check(node.SetTemperature([tc]))
        check(node.SetPressure([atm]))
        self.labels=labels
        self.indices={}
        position={k:i for i,k in enumerate(self.cols)}
        def ix(kind,labels):
            return np.array([position[kind+':'+k] for k in labels])
        self.mi=ix('m',self.aq)
        self.ai=ix('la',self.aq)
        self.bi=ix('la',self.base[:-1])
        self.ei=ix('eq',phases)
        self.si=ix('si',phases)
        self.ki=ix('lk',[r['key'] for r in self.rx])
        self.ui=ix('la',[r['key'] for r in self.rx if not r['solid']])
        self.umi=ix('m',[r['key'] for r in self.rx if not r['solid']])
        self.fresh=True

    def check(self,code):
        if code not in (0,None):
            raise ValueError(self.node.GetErrorString()[:350] or str(code))

    def run(self,z,solids=None,guess=(5.,-1.)):
        inv={k:v for k,v in zip(self.keys,z,strict=True) if v>0}
        require(np.isfinite(z).all() and min(z)>=0 and 'H' in inv and 'O' in inv,'Invalid inventory')
        text=raw(self.tc,self.atm,inv,solids,guess)
        if not self.fresh:
            text='DELETE\n -all\nEND\n'+text
        self.fresh=False
        node=self.node
        self.check(node.RunString(True,False,False,text))
        self.check(node.RunCells())
        data=np.asarray(node.GetSelectedOutput())
        if not self.indices:
            require(list(node.GetSelectedOutputHeadings())==self.labels,'RM layout changed')
            self.indices=dict(zip(self.cols,range(len(self.cols))))
        require(data.shape==(len(self.labels),),'Invalid RM output shape')
        if self.compact:
            # PhreeqcRM exports mol/L. Its own solution volume undoes the
            # conversion. Only the species-volume sum reaches CT storage.
            full=np.empty(len(self.cols))
            full[self.native_columns]=data
            m=node.GetSpeciesConcentrations()[self.mapping]*data[7]/data[4]
            lg=node.GetSpeciesLog10Gammas()[self.mapping]
            la=np.full_like(m,-99.99)
            positive=m>0.
            np.log10(m,out=la,where=positive)
            np.add(la,lg,out=la,where=positive)
            la[self.water]=math.log10(data[8])
            j=self.master_position
            lost=(m[j]==0.) & (full[self.bi]!=-99.99)
            la[j[lost]]=full[self.bi[lost]]
            full[self.mi],full[self.ai]=m,la
            data=full
        require(np.isfinite(data).all(),'Invalid RM output')
        return data

    def audit(self,d,z,solids=None):
        tc,atm,ph,pe,kg,cb,ionic,litres,aw=d[:9]
        require(abs(tc-self.tc)<1e-7 and abs(atm-self.atm)<1e-7 and min(kg,litres,aw)>0,'T/P or solvent mismatch')
        molality=d[self.mi]
        log_activity=d[self.ai]
        m=molality*kg
        # PHREEQC MOL for an absent species returns a 1e-99 sentinel.
        # A missing master is not a trace source in the following time step.
        m[(log_activity==-99.99)&(molality<=1.e-98)]=0.
        elem=m@self.atom
        volume=m@self.volume
        final=d[self.ei]
        if solids:
            start=np.array([solids.get(k,(0.,False))[0] for k in self.labels_phase])
            delta=final-start
            valid=all(k in solids or x==0. for k,x in zip(self.labels_phase,final))
        else:
            delta=final
            valid=not final.any()
        require(m.min()>=0 and final.min()>=0 and volume>0 and valid,'RM inventory leak')
        err=abs(elem-z+delta@self.stoich)
        charge=max(abs(m@self.charge),abs(cb))
        balanced=(err<1.e-12+1.e-11*z).all()
        if solids and not balanced:
            target=z-delta@self.stoich
            if min(target)<0 or not (err<1.e-7*(1+abs(z))).all():
                raise ValueError(f'Invalid phase transfer {self.keys[err.argmax()]} residual={max(err):.4g}, '
                                 f'min_target {self.keys[target.argmin()]}={min(target):.4g}')
            # Re-speciate the exact remaining inventory. The outer active set
            # checks every final affinity again after the water correction.
            corrected=self.audit(self.run(target,guess=(ph,pe-OFFSET)),target)
            corrected.delta=delta
            corrected.polished=True
            return corrected
        if not balanced or charge>=1.e-12:
            j=int(np.argmax(err/(1.e-12+1.e-11*z)))
            raise ValueError(f'RM {self.keys[j]} difference={err[j]:.4g}, charge={charge:.4g}, raw={cb:.4g}')
        la=np.empty(len(self.base))
        la[:-1]=d[self.bi]
        la[-1]=-pe
        projected=self.coef@la
        n=self.secondary
        si=d[self.si]
        missing=self.solid_masters@(la==-99.99)
        require(np.array_equal(si==-99.99,missing),'Indeterminate SI')
        solid_error=np.max(abs(si-projected[n:]+self.target[n:]),where=~missing,initial=0.)
        aq_error=np.max(abs(d[self.ui]-projected[:n]-self.target[:n]),where=d[self.umi]>1e-12,initial=0.)
        shift=d[self.ki]-self.target
        residual=max(solid_error,aq_error,np.max(abs(shift)))
        si[missing]=-np.inf
        activity=10.**log_activity
        activity[log_activity==-99.99]=0.
        return SimpleNamespace(ph=ph,pe=pe-OFFSET,water=m[self.water],volume=volume,elements=elem,
            ionic_strength=ionic,activity=dict(zip(self.aq,activity)),
            saturation=dict(zip(self.phases,si)),si=si,delta=delta,shift=shift,
            checks=np.array([err.max(),charge,aq_error,solid_error]),residual=residual,
            hint=dict(zip(self.aq,log_activity)),raw_litre=litres)


def calibrate(t,p,keys,ab,water):
    z=np.array([water['inventory'].get(k,0.) for k in keys])
    cell=Cell(t,p,keys,database(t,p,ab))
    raw=cell.run(z)
    diff=raw[cell.ki]-cell.target
    correction=dict(zip([r['key'] for r in cell.rx],diff.tolist()))
    require(max(abs(v) for v in diff)<2. and all(abs(d-r['coeff'][1]*correction['OH-']*
            (-1 if r['solid'] else 1))<1.e-7 for r,d in zip(cell.rx,diff)),'Unexpected log K shift')
    return correction
