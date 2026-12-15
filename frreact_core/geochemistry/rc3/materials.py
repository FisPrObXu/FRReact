"""Explicit dry-solid inventory conversion; no inference from hydraulic labels."""
import numpy as np

UNITS=('wt% dry rock','mol/kg dry rock','mol/L rock','absolute mol per cell')


def inventory_mol(amount, unit, solid_m3, *, density_kg_m3=None, molar_mass_kg_mol=None):
    """For mol/L rock, 'rock' is the explicitly defined dry solid support."""
    a=float(amount); v=np.asarray(solid_m3,float)
    if not np.isfinite(a) or a<0 or np.any(~np.isfinite(v)|(v<0)):raise ValueError('invalid stock or volume')
    if unit not in UNITS:raise ValueError('unsupported inventory unit')
    if unit=='absolute mol per cell':return np.where(v>0,a,0.)
    if unit=='mol/L rock':return a*v*1000.
    if density_kg_m3 is None or not np.isfinite(density_kg_m3) or density_kg_m3<=0:
        raise ValueError('dry solid density required')
    if unit=='mol/kg dry rock':return a*v*density_kg_m3
    if a>100 or molar_mass_kg_mol is None or not np.isfinite(molar_mass_kg_mol) or molar_mass_kg_mol<=0:
        raise ValueError('wt% requires 0–100 and positive molar mass')
    return a/100*v*density_kg_m3/molar_mass_kg_mol


def validate_mineral(record, database_phases):
    required={'database_phase_name','mineral_role','reaction_mode','initial_inventory','inventory_unit',
              'reactive_surface_area','kinetic_law','kinetic_parameters','evidence_type','evidence_source','uncertainty','confidence'}
    if not required<=record.keys():raise ValueError('missing mineral fields: '+', '.join(sorted(required-record.keys())))
    if record['database_phase_name'] not in database_phases:raise ValueError('phase missing from loaded database')
    if record['mineral_role'] not in ('primary mineral','secondary mineral','replacement product','uncertain material'):
        raise ValueError('unrecognized role')
    if record['reaction_mode'] not in ('equilibrium','kinetic','inert'):raise ValueError('unrecognized reaction mode')
    if record['reaction_mode']=='kinetic' and (not record['kinetic_law'] or not isinstance(record['kinetic_parameters'],dict)):
        raise ValueError('kinetics requires explicit law and parameters')
    if float(record['reactive_surface_area'])<0 or not np.isfinite(float(record['reactive_surface_area'])):
        raise ValueError('invalid reactive surface')
    if record['evidence_type']=='SEM_2D_AREA' and record.get('inventory_basis')!='independent_assumption':
        raise ValueError('SEM area cannot define 3D stock; identify a separate assumption')
    return inventory_mol(record['initial_inventory'],record['inventory_unit'],0.,
                         density_kg_m3=record.get('density_kg_m3'),molar_mass_kg_mol=record.get('molar_mass_kg_mol'))


def solid_support_m3(role, porosity, voxel_m3):
    p=np.asarray(porosity,float); r=np.asarray(role)
    if p.shape!=r.shape or not np.all(np.isfinite(p)&(p>=0)&(p<=1)) or not np.isfinite(voxel_m3) or voxel_m3<=0:
        raise ValueError('invalid solid support geometry')
    if np.any((r=='resolved_void')&(p!=1)):raise ValueError('resolved void may not own solid volume')
    return np.where(r=='resolved_void',0.,voxel_m3*(1-p))
