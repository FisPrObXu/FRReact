"""Bind the conserved FRLBM mineral basis to registered database phases."""
import math

from geochemistry.rc3.phases import catalog

LLNL='llnl'
THERMODDEM='thermoddem_v1_10'
SUPPORTED=(LLNL,THERMODDEM)
THERMODDEM_NAMES={
    'Quartz':'Quartz(alpha)',
    'Albite':'Albite(low)',
    'K-Feldspar':'Microcline',
    'Fluorapatite':'Fluorapatite(Natur)',
    'Clinochlore-7A':'Clinochlore',
    'Muscovite':'Muscovite(ordered)',
}


# Frozen element stoichiometry of the FRLBM conserved mineral basis (formula-unit element counts).
# These are the basis definition, not a database product; they are the reference the Thermoddem
# native names are checked against so the production path needs no second database.
PHASE_ELEMENTS = {
    'Quartz': {'Si': 1.0, 'O': 2.0},
    'Albite': {'Na': 1.0, 'Al': 1.0, 'Si': 3.0, 'O': 8.0},
    'Anorthite': {'Ca': 1.0, 'Al': 2.0, 'Si': 2.0, 'O': 8.0},
    'K-Feldspar': {'K': 1.0, 'Al': 1.0, 'Si': 3.0, 'O': 8.0},
    'Annite': {'K': 1.0, 'Fe': 3.0, 'Al': 1.0, 'Si': 3.0, 'O': 12.0, 'H': 2.0},
    'Diopside': {'Ca': 1.0, 'Mg': 1.0, 'Si': 2.0, 'O': 6.0},
    'Fluorapatite': {'Ca': 5.0, 'P': 3.0, 'O': 12.0, 'F': 1.0},
    'Ilmenite': {'Fe': 1.0, 'Ti': 1.0, 'O': 3.0},
    'Pyrite': {'Fe': 1.0, 'S': 2.0},
    'Magnetite': {'Fe': 3.0, 'O': 4.0},
    'Clinochlore-7A': {'Mg': 5.0, 'Al': 2.0, 'Si': 3.0, 'O': 18.0, 'H': 8.0},
    'Muscovite': {'K': 1.0, 'Al': 3.0, 'Si': 3.0, 'O': 12.0, 'H': 2.0},
    'Epidote': {'Ca': 2.0, 'Fe': 1.0, 'Al': 2.0, 'Si': 3.0, 'O': 13.0, 'H': 1.0},
    'Diaspore': {'Al': 1.0, 'O': 2.0, 'H': 1.0},
    'Anhydrite': {'Ca': 1.0, 'S': 1.0, 'O': 4.0},
    'Rutile': {'Ti': 1.0, 'O': 2.0},
    'Pyrophyllite': {'Al': 2.0, 'Si': 4.0, 'O': 12.0, 'H': 2.0},
    'Kaolinite': {'Al': 2.0, 'Si': 2.0, 'O': 9.0, 'H': 4.0},
    'Gypsum': {'Ca': 1.0, 'S': 1.0, 'O': 6.0, 'H': 4.0},
    'Halite': {'Na': 1.0, 'Cl': 1.0},
    'Chlorite(Cca-2)': {'Mg':2.964,'Fe':1.927,'Al':2.483,'Ca':0.011,'Si':2.633,'O':18.,'H':8.},
    'Illite(IMt2)': {'Na':0.044,'K':0.762,'Si':3.387,'Al':2.04,'Fe':0.376,'Mg':0.241,'O':12.,'H':2.},
    'Smectite(MX80)': {'Na':0.409,'K':0.024,'Ca':0.009,'Si':3.738,'Al':1.86,'Mg':0.214,'Fe':0.208,'O':12.,'H':2.},
    'Actinolite': {'Ca':2.,'Mg':2.25,'Fe':2.5,'Al':0.5,'Si':7.75,'O':24.,'H':2.},
    'Hedenbergite': {'Ca':1.,'Fe':1.,'Si':2.,'O':6.},
    'Enstatite(alpha)': {'Mg':1.,'Si':1.,'O':3.},
    'Ferrosilite(alpha)': {'Fe':1.,'Si':1.,'O':3.},
}


def aliases(database_id, phases):
    """Keep the inventory order and verify each physical formula unit."""
    phases=tuple(phases)
    if database_id==LLNL:
        if any(p not in PHASE_ELEMENTS for p in phases):
            solid=solid_phases(database_id)
            if any(p not in PHASE_ELEMENTS and p not in solid for p in phases):
                raise ValueError('选中的矿相不在当前数据库的固相目录中')
        return {phase:phase for phase in phases}
    if database_id!=THERMODDEM:
        raise ValueError('Unsupported FRLBM history database')
    result={phase:THERMODDEM_NAMES.get(phase,phase) for phase in phases}
    selected=catalog(database_id)
    for phase,native in result.items():
        reference=PHASE_ELEMENTS.get(phase)
        if reference is None:
            if native not in selected or selected[native]['state']!='solid':
                raise ValueError(f'库存相 {phase} 缺少可解析的数据库固相计量')
            continue
        if native not in selected or selected[native]['elements']!=reference:
            raise ValueError(f'数据库相 {native} 与库存相 {phase} 的元素计量不一致')
    return result


def solid_phases(database_id):
    return {name: row for name,row in catalog(database_id).items() if row['state']=='solid'}


def volume_declarations(database_id, records):
    """Resolve explicitly registered geometric volumes against database solid identities."""
    if not isinstance(records,dict):
        raise ValueError('数据库矿相体积须按矿相名登记')
    native=solid_phases(database_id)
    mapped=aliases(database_id,records)
    if database_id==THERMODDEM and set(records)&set(THERMODDEM_NAMES.values()):
        raise ValueError('请使用已有岩石矿相的规范名称，避免重复登记同一数据库相')
    volumes={}
    for name,row in records.items():
        if mapped[name] not in native or not isinstance(row,dict) or set(row)!={'molar_volume_cm3_mol','source'}:
            raise ValueError(f'矿相 {name} 须为数据库固相并登记摩尔体积及来源')
        value,source=row['molar_volume_cm3_mol'],row['source']
        if (type(value) not in (float,int) or not math.isfinite(value) or value<=0
                or not isinstance(source,str) or not 0<len(source.strip())<=300):
            raise ValueError(f'矿相 {name} 须提供正有限的摩尔体积及来源')
        volumes[name]=float(value)
    return volumes


def dissolution_only(chemistry):
    """Return finite equilibrium stocks that can dissolve without precipitating."""
    phases=chemistry.get('dissolve_only_phases',[])
    if (not isinstance(phases,list) or any(not isinstance(p,str) for p in phases)
            or len(phases)!=len(set(phases))
            or set(phases)-set(chemistry.get('equilibrium_phases',()))
            or set(phases)&set(chemistry.get('kinetic_phases',{}))):
        raise ValueError('仅溶解矿相必须是无重复的平衡矿相子集')
    return tuple(phases)


def phase_modes(chemistry, basis):
    """Validate optional explicit inert and SI-only selections for project templates."""
    dissolution_only(chemistry)
    active=set(chemistry['equilibrium_phases']) | set(chemistry.get('kinetic_phases',{}))
    db=chemistry['database']
    known={'inert_phases':basis,'si_diagnostic_phases':catalog(db)}
    for kind,names in known.items():
        if kind not in chemistry:
            continue
        phases=chemistry[kind]
        if (not isinstance(phases,list) or any(not isinstance(p,str) for p in phases)
                or len(phases)!=len(set(phases)) or set(phases)-names.keys()
                or set(phases)&active):
            raise ValueError('惰性或仅 SI 诊断矿相必须已登记、无重复并且不参与反应')
