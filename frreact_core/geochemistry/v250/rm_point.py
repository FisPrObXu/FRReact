"""Compile an isothermal PhreeqcRM projection of a GEM fixed-valence table.

The source G0 values already include pressure. Supply log K only, with no
second enthalpy or reaction-volume correction. Recheck the effective log K
at the requested T,P from the native activities on every contact.
"""
import math
import numpy as np

from .gem_system import require, fingerprint
from .gem_aqueous import oxygen


MASTERS = dict(H='H+', O='H2O(aq)', Al='Al+3', B='B(OH)3(aq)', Br='Br-', C='CO3-2',
               Ca='Ca+2', Cl='Cl-', F='F-', Fe='Fe+2', K='K+', Li='Li+', Mg='Mg+2',
               Mn='Mn+2', N='NO3-', Na='Na+', P='PO4-3', S='SO4-2', Si='SiO2(aq)', Sred='HS-')


def formula(row):
    atoms = row['atoms']
    require(all(x>0 and int(x)==x for x in atoms.values()),'Non-integral phase formula')
    return ''.join(k+(str(int(v)) if v!=1 else '') for k,v in atoms.items())


def aqueous_name(key):
    return {'H2S(aq)':'H2Sred','HS-':'HSred-','KhSO4(aq)':'KHSO4'}.get(key,key.removesuffix('(aq)'))


def expression(terms):
    return ' + '.join((f'{n:g} ' if n!=1 else '')+k for k,n in terms if n>0)


def compile_point(table, components, phases, solvent):
    axes = ['H','O']+sorted(set(components)-{'H'})
    require('H' in components and set(components)<=MASTERS.keys()-{'O'} and len(set(phases))==len(phases)
            and table['P_Pa']>table['Psat_Pa']>0.,'Unsupported liquid system')
    rows = {r['key']:r for r in table['species'] if set(r['atoms'])<=set(axes)}
    masters = [MASTERS[k] for k in axes]
    def vector(key):
        row = rows[key]
        a = row['atoms']
        charge = dict(a,Zz=row['charge'])
        o = charge.pop('O',0.)
        require(abs(oxygen(table['valence'],charge)-o)<1.e-12, 'Invalid species charge '+key)
        return np.array([a.get(k,0.) for k in axes])
    basis = np.array([vector(key) for key in masters])
    energy = np.array([rows[key]['G_J_mol'] for key in masters])
    require(all(table[k]==solvent[k] for k in ('sha256','version','T_K','P_Pa'))
            and (solvent['H+'],solvent['H2O'])==tuple(energy[:2]),'Different solvent reference')
    rt = 8.31451*table['T_K']*math.log(10.)
    h2 = (2*solvent['H+']-solvent['H2'])/rt
    o2 = (2*solvent['H2O']-4*solvent['H+']-solvent['O2'])/rt
    lines = ['SOLUTION_MASTER_SPECIES','E e- 1 0 0']
    for k,key in zip(axes,masters,strict=True):
        alk = {'H':-1,'C':2,'Sred':1}.get(k,0)
        lines.append(f"{k} {aqueous_name(key)} {alk} {k} {1000.*table['kg_mol'][k]:.12g}")
    lines.extend(['H(0) H2 0 H','H(1) H+ -1 H','O(0) O2 0 O','O(-2) H2O 0 0',
                  'SOLUTION_SPECIES','e- = e-'])
    lines.extend(f'{aqueous_name(k)} = {aqueous_name(k)}' for k in masters)
    lines.extend(['2 H+ + 2 e- = H2',f'  -log_k {h2:.17g}',
                  '2 H2O = O2 + 4 H+ + 4 e-',f'  -log_k {o2:.17g}'])
    aqueous = [k for k,r in rows.items() if r['state']=='Aqueous']
    names = list(map(aqueous_name,aqueous))
    require(len(names)==len(set(names)) and set(masters)<=set(aqueous),'Bad master set')
    aliases = {k:k.replace(',','_') for k in phases}
    require(len(set(aliases.values()))==len(phases),'Non-unique phases')
    reactions = {}
    for solid,keys in ((False,[k for k in aqueous if k not in masters]),(True,phases)):
        if solid:
            lines.append('PHASES')
        for key in keys:
            r = rows[key]
            require((r['state']=='Solid')==solid,'Unexpected phase type')
            n = np.linalg.solve(basis.T,vector(key))
            require(np.array_equal(n,np.rint(n)) and np.array_equal(n@basis,vector(key)),
                    'Non-integral basis transform '+key)
            n = n.astype(int)
            terms = list(zip(map(aqueous_name,masters),n.tolist(),strict=True))
            neg = [(k,-v) for k,v in terms if v<0]
            lk = (r['G_J_mol']-math.fsum(n*energy))/(8.31451*table['T_K']*math.log(10.))
            if solid:
                lines.append(aliases[key])
                eq = expression([(formula(r),1)]+neg)+' = '+expression(terms)
            else:
                eq = expression(terms)+' = '+expression([(aqueous_name(key),1)]+neg)
            lines.extend(['  '+eq,f'  -log_k {lk if solid else -lk:.17g}'])
            reactions[key] = dict(components=n.tolist(),dissociation=lk)
    return '\n'.join(lines+['END','']), dict(source=fingerprint(table),axes=axes,masters=masters,
        aqueous=aqueous,aliases=aliases,reactions=reactions,temperature_C=table['T_K']-273.15,
        pressure_Pa=table['P_Pa'])
