"""PHREEQC projections at fixed liquid T,P, with finite redox and mobile Ti(IV)."""
import math
from copy import deepcopy

import numpy as np
from .gem_system import require, fingerprint
from .rm_point import MASTERS, expression

VERSION='frreact.phreeqcrm-hydrothermal/1'
R=8.31451
# PHREEQC checks a dummy pH 7, pe 4 solution at database load. Change
# the electron potential origin only. Subtract OFFSET from output pe.
OFFSET=5.
names={k:v for k,v in MASTERS.items() if k!='Sred'}
names['Ti']='Ti(OH)4(aq)'
def name(k):
    return k.removesuffix('(aq)').replace('KhSO4','KHSO4').replace(',','_')

def formula(atoms):
    return ''.join(k+(f'{v:g}' if v!=1 else '') for k,v in atoms.items() if v)

def project(t,phases):
    a={r['key']:r for r in t['species'] if r['state']=='Aqueous' or r['key'] in phases}
    if len(phases)==24:
        from geochemistry import continuous_ht as ht
        require('Illite-Al' in phases and [k for k in phases if k!='Illite-Al']==ht.catalogue()[ht.PRIMARY]['minerals'],
                'Only the full HT assemblage plus Illite-Al may use 24 phases')
    require(len(set(phases))==len(phases) and len(phases) in (23,24)
            and set(t['kg_mol'])==set(names),'Wrong mineral/element axes')
    base=list(names.values())+['e-']
    a['e-']=dict(atoms={},G_J_mol=OFFSET*R*t['T_K']*math.log(10.),charge=-1.,state='Aqueous')
    def vector(key):
        return np.array([a[key]['atoms'].get(i,0.) for i in names]+[a[key]['charge']])
    m=np.array([vector(k) for k in base])
    require(np.linalg.matrix_rank(m)==len(base),'Invalid aqueous basis')
    g=np.array([a[k]['G_J_mol'] for k in base])
    out=[]
    for k,r in a.items():
        if k in base: continue
        v=vector(k)
        energy=r['G_J_mol']
        c=np.round(np.linalg.solve(m.T,v),10)
        require(abs(c@m-v).max()<1e-11,'Cannot conserve '+k)
        solid=r['state']=='Solid'
        label=name(k)
        key=formula(r['atoms']) if solid else label
        plus=[(name(i),j) for i,j in zip(base,c) if j>0.]
        minus=[(name(i),-j) for i,j in zip(base,c) if j<0.]
        lhs=expression([(key,1)]+minus)
        rhs=expression(plus)
        # PHREEQC phases use dissolution, aqueous species use formation.
        lk=(energy-math.fsum(c*g))/(R*t['T_K']*math.log(10.))
        out.append(dict(key=k,label=label,solid=solid,logK=float(lk if solid else -lk),
                        eq=(lhs+' = '+rhs) if solid else (rhs+' = '+lhs),coeff=c.tolist()))
    require(len({q['label'] for q in out})==len(out) and sum(q['solid'] for q in out)==len(phases),'Incomplete RM reactions')
    return a,base,sorted(out,key=lambda q:phases.index(q['key']) if q['solid'] else -1)

def params(t,ref):
    # Recover two EDH parameters from a saved W solution at this T,P.
    # No G, N, rock-contact or measured pH values enter this calculation.
    aq=[r for r in t['species'] if r['state']=='Aqueous' and set(r['atoms'])<=ref['inventory'].keys()]
    d=ref['native']
    require(aq[-1]['key']=='H2O(aq)' and len(aq)==len(d['gam']),'Incompatible W activities')
    rho=t['denW'][0]/1000
    eps=t['epsW'][0]
    A=1.82483e6*math.sqrt(rho)/(eps*t['T_K'])**1.5
    B=50.2916*math.sqrt(rho/(eps*t['T_K']))
    I=d['IS']
    k=math.sqrt(I)
    X=d['xDC'][-1]/sum(d['xDC'])
    lg=np.log10(d['gam'][:-1])
    zz=np.array([r['charge']**2 for r in aq[:-1]])
    n=lg[zz==0][0]
    a=(A*k/(n-lg[zz==1][0])-1)/(B*k)
    b=(n-(math.log(X)+1-X)/math.log(10.))/I
    require(max(abs(lg-(n-zz*A*k/(1+B*k*a))))<1e-7 and 0<a<12.,'Unexpected activity law')
    return float(a),float(b)

def database(t,phases,ab,adjust=None):
    return render(t,ab,project(t,phases),adjust)


def render(t,ab,projection,adjust=None):
    """Render a single fixed point with its current log K corrections."""
    _,base,rx=projection
    def gamma(key):
        if key in ('e-','H2O(aq)'):return []
        return ['  -gamma %.14g %.14g' % tuple(ab)]
    lines=['SOLUTION_MASTER_SPECIES','E e- 1 0 0']
    for i,k in names.items():
        alk={'H':-1,'C':2,'P':2}.get(i,0)
        lines.append(f"{i} {name(k)} {alk} {i} {1000.*t['kg_mol'][i]:.12g}")
    lines+=['H(0) H2 0 H','H(1) H+ -1 H','O(0) O2 0 O','O(-2) H2O 0 0',
        'Fe(2) Fe+2 0 Fe','Fe(3) Fe+3 -2 Fe','S(6) SO4-2 0 S','S(-2) HS- 1 S','SOLUTION_SPECIES']
    for k in base:
        lines+=[f'{name(k)} = {name(k)}',*gamma(k)]
    for solid in (False,True):
        if solid: lines.append('PHASES')
        for q in rx:
            if q['solid']!=solid:continue
            if solid: lines.append(q['label'])
            lk=q['logK']-(adjust or {}).get(q['key'],0.)
            lines+=[q['eq'],f'  -log_k {lk:.16g}']
            if not solid: lines+=gamma(q['key'])
    return '\n'.join(lines+['END',''])

def quartz_reference(t):
    """Fournier & Potter 1982, pure water. Neutral silica proxy, mol/kg."""
    T=t['T_K']
    x=math.log10(1000./t['denW'][0])
    return (-4.66206+0.0034063*T+2179.7/T-1.1292e6/T**2+1.3543e8/T**3
            +(-.001418*T-806.97/T)*x+3.9465e-4*T*x*x)


def titanium_constants(tc):
    """ANL-WIS-GS-000003 rev 01 table 6-6. 1/T secant, last segment above 300."""
    require(200<=tc<=340.,'Ti model outside reviewed CT range')
    grid=[200.,250.,300.]
    i=0 if tc<250 else 1
    a,b=grid[i:i+2]
    w=(tc-a)/(b-a)*(b+273.15)/(tc+273.15)
    return [row[i]+w*(row[i+1]-row[i]) for row in
            [(-7.7149,-7.7510,-7.8065),(-2.5995,-2.8028,-2.9964),(8.4703,8.0123,7.8416)]]


def extend(source):
    """Anchor titanium hydrolysis to the local rutile and water reference.

    The three reactions have zero assumed excess volume. This omits
    differential pressure terms for these fits only. No dissolved Ti seed.
    """
    t=deepcopy(source)
    tc=t['T_K']-273.15
    require(225<=tc<=340 and 17e6<=t['P_Pa']<=20e6 and t['P_Pa']>t['Psat_Pa']
            and 'rm_ht' not in t,'Invalid isothermal liquid point')
    rt=R*t['T_K']*math.log(10.)
    a={v['key']:v for v in t['species']}
    def g(k):return a[k]['G_J_mol']
    def vol(k):return a[k]['V_m3_mol']
    salt=g('H+')
    w=g('H2O(aq)')
    q0=(g('Quartz')-g('SiO2(aq)'))/rt
    dq=quartz_reference(t)-q0
    require(abs(dq)<.06,'Quartz correction outside envelope')
    a['Quartz']['G_J_mol']+=rt*dq
    kr,k3,k5=titanium_constants(tc)
    ti=g('Rutile')+2*w-rt*kr
    vt=vol('Rutile')+2*vol('H2O(aq)')
    dv=vol('H2O(aq)')-vol('H+')
    for k,n,z,mu,v in [('Ti(OH)4(aq)',4,0,ti,vt), ('Ti(OH)3+',3,1,ti+salt-w+rt*k3,vt-dv),
                       ('Ti(OH)5-',5,-1,ti+w-salt+rt*k5,vt+dv)]:
        atoms={'Ti':1,'O':n,'H':n}
        require(k not in a,'Repeated titanium hydrolysis species')
        t['species'].append(dict(key=k,atoms=atoms,state='Aqueous',charge=z,G_J_mol=mu,V_m3_mol=v,
                          mass_kg_mol=sum(x*t['kg_mol'][e] for e,x in atoms.items())))
    t['rm_ht']=dict(version=VERSION,parent=fingerprint(source),quartz_logK_shift=dq,
                     ti_logK=[kr,k3,k5],ti_extrapolated=tc>300,ti_dV=0.)
    return t
