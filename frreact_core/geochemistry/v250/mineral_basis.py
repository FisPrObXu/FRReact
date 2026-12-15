"""Frozen mineral axes and geometric molar volumes for finite solid stocks."""

import numpy as np


PRIMARY = {'Quartz':22.69, 'Albite':100.09, 'Anorthite':100.79, 'K-Feldspar':108.72,
           'Annite':165.12, 'Diopside':66.02, 'Fluorapatite':157.60,
           'Ilmenite':32.14, 'Pyrite':23.95, 'Magnetite':44.52, 'Clinochlore-7A':213.80}
PRODUCTS = {'Muscovite':140.71, 'Epidote':138.99, 'Diaspore':17.77, 'Anhydrite':46.,
            'Clinochlore-7A':213.80, 'Rutile':18.82, 'Pyrophyllite':128.70, 'Kaolinite':99.30}
LEGACY = PRIMARY | PRODUCTS
# The FRLBM geometric volume at 25 C is evaluated independently of database log K.
# USGS PHREEQC documentation, PHASES example 1, CaSO4·2H2O, 73.9 cm3/mol.
# USGS TEI-821, Table 2.1, standard molar volume of halite at 298.15 K.
SALTS = {'Gypsum':73.9,'Halite':27.018}
# ThermoChimie TCIII-2022-02E table 2, matched formula units at 298.15 K.
BROTHERS_CLAYS = {'Chlorite(Cca-2)':211.83,'Illite(IMt2)':139.18,'Smectite(MX80)':134.92}
# Robie and Hemingway, USGS Bulletin 2131, p. 34, per formula unit.
BROTHERS_PYROXENES = {'Hedenbergite':67.95,'Enstatite(alpha)':31.31,'Ferrosilite(alpha)':33.00}
BROTHERS_B20 = {m:v for m,v in LEGACY.items() if m!='Epidote'} | BROTHERS_CLAYS
BROTHERS_R3 = BROTHERS_B20 | BROTHERS_PYROXENES
R4_PRIMARY = {
    'Quartz': PRIMARY['Quartz'], 'K-Feldspar': PRIMARY['K-Feldspar'],
    'Albite': PRIMARY['Albite'], 'Anorthite': PRIMARY['Anorthite'],
    'Annite': PRIMARY['Annite'],
    # Evans and Yang (1998), table 3, 922.5 Å³ and Z=2 for measured actinolite.
    'Actinolite': 277.77,
    'Magnetite': PRIMARY['Magnetite'], 'Ilmenite': PRIMARY['Ilmenite'],
    'Fluorapatite': PRIMARY['Fluorapatite'], 'Pyrite': PRIMARY['Pyrite'],
}
R4_SECONDARY = BROTHERS_CLAYS | {p: PRODUCTS[p] for p in
    ('Muscovite','Pyrophyllite','Diaspore','Kaolinite','Rutile','Anhydrite')}
R4_E19 = R4_PRIMARY | R4_SECONDARY
R4_DISSOLUTION_ONLY = ('Annite','Actinolite')
SUPPORTED = LEGACY | SALTS | BROTHERS_CLAYS | BROTHERS_PYROXENES | R4_E19
BASES = (LEGACY, LEGACY | {'Gypsum':SALTS['Gypsum']},
         LEGACY | {'Halite':SALTS['Halite']}, LEGACY | SALTS, BROTHERS_B20, BROTHERS_R3, R4_E19)
FIELD = 'phase_molar_volume_cm3_mol'
DATABASE_VOLUMES = 'database_phase_volumes'

# Exact revisions with unchanged 18-phase calculations can still use the old signatures.
_LEGACY_FILE_SIGNATURES = {
    'regional_pipeline.py': ('474ef81c8be2248bf60f0843a8e86117a2162d6b159727a3f75f91fbaadeed43',
                              'f3ff709a75cc842208a36b68be745d9801f567b050c97f49de6361aa9c5b9ffc'),
    'fine_feedback.py': ('14ecc25a60c145ff854aa7c54e697760b87ac589a44b303ed145a7fbb397b8bf',
                          '6ba5b4e5fec916b1bc55b010cfee81134b28dffdbf6b889ce0da1321a9dcb534'),
    'feedback_cycle.py': ('f9b2707edec2116b49cb948eaf67a83471b92c6c3f66b9cad6d5f3f84eaf1323',
                           'd6398f42578ba8f30986cc7cbd9871301d0af8a4b732cf5510a113b9f2cffe15'),
    'regional_feedback.py': ('f77b29a502838c16a16c87ae84ffe63edaef3bf6615e1c3aa7825e4030ba4fae',
                              '31b54892709a10666217f1929524a33ae72a3bf4899b95da92db0e12bac69e89'),
    'coarse_feedback.py': ('ec58657129c52dcd38a64a6ca19ba2d232acfa203039a3921df269a8f9ba5659',
                            'd009a28622db4b98a56bce9bc6f539549c92c361439b5c09ca3c07d9bba107fd'),
}


def legacy_file_signatures(hashes):
    for name, (known, previous) in _LEGACY_FILE_SIGNATURES.items():
        if hashes.get(name)==known:
            hashes[name]=previous
    return hashes


def for_config(config):
    chemistry=config.get('chemistry',{})
    phases=set(chemistry.get('equilibrium_phases',()))|set(chemistry.get('kinetic_phases',{}))
    for row in config.get('classes',{}).values():
        phases.update(row['solid_volume_fractions'])
    profile=chemistry.get('phase_profile','legacy')
    extra=database_volumes(chemistry.get('database'),chemistry.get(DATABASE_VOLUMES,{}))
    if profile=='declared':
        names=chemistry['mineral_order']
        available=SUPPORTED|extra
        if (not isinstance(names,list) or not names or len(names)!=len(set(names))
                or set(names)-available.keys() or (phases|extra.keys())-set(names)):
            raise ValueError('声明矿物轴须覆盖配方与反应矿物，并逐项具有登记的摩尔体积')
        return {name:available[name] for name in names}
    profiles={'brothers_b20':BROTHERS_B20,'brothers_r3':BROTHERS_R3,'brothers_r4_e19':R4_E19}
    if profile in profiles:
        basis=profiles[profile]|extra
        if chemistry.get('database')!='thermoddem_v1_10' or phases-basis.keys():
            raise ValueError('Brothers 矿相需使用 Thermoddem V1.10 和对应的固相体积基底')
        return basis
    if profile!='legacy' or phases-(LEGACY | SALTS | extra).keys():
        raise ValueError('存在未登记摩尔体积的矿相')
    return LEGACY | {name:volume for name,volume in SALTS.items() if name in phases} | extra


def database_volumes(database_id, records):
    if records == {}:
        return {}
    from .phase_database import volume_declarations

    extra=volume_declarations(database_id, records)
    if any(name in SUPPORTED and volume!=SUPPORTED[name] for name,volume in extra.items()):
        raise ValueError('已有 FRReact 矿相使用其原登记摩尔体积')
    return dict(sorted(extra.items()))


def from_metadata(metadata):
    declared=metadata.get(FIELD,LEGACY)
    if DATABASE_VOLUMES in metadata:
        names=metadata.get('mineral_order',list(declared))
        ordered=for_config({'chemistry':{'phase_profile':'declared','mineral_order':names,
            'database':metadata['basis_database'],DATABASE_VOLUMES:metadata[DATABASE_VOLUMES]}})
        if declared!=ordered:
            raise ValueError('数据库扩展矿相与归档的摩尔体积或矿相列不一致')
        return ordered
    if 'mineral_order' in metadata:
        ordered=for_config({'chemistry':{'phase_profile':'declared','mineral_order':metadata['mineral_order']}})
        if declared!=ordered:
            raise ValueError('声明矿物的摩尔体积与归档不一致')
        return ordered
    for basis in BASES:
        if declared==basis:
            return basis
    raise ValueError('归档矿相与固体摩尔体积表不匹配')


def from_source(source):
    names=tuple(source['phase_names'])
    if FIELD in source:
        values=np.asarray(source[FIELD],dtype=float)
        if (values.shape!=(len(names),) or len(set(names))!=len(names)
                or not np.all(np.isfinite(values)&(values>0))):
            raise ValueError('归档数据库矿相体积与矿相列不一致')
        return dict(zip(names,values.tolist(),strict=True))
    if 'class_model_schema' in source and source['class_model_schema'].item()=='frreact.class-material/1':
        return for_config({'chemistry':{'phase_profile':'declared','mineral_order':list(names)}})
    for basis in BASES:
        if names==tuple(basis):
            return basis
    raise ValueError('归档矿相列的顺序或基底未登记')


def volumes(basis):
    return np.array(list(basis.values()))*1e-6


def metadata(basis, chemistry=None):
    records=(chemistry or {}).get(DATABASE_VOLUMES)
    if records:
        return {FIELD:basis,DATABASE_VOLUMES:records,'basis_database':chemistry['database']}
    return {FIELD:basis} if basis!=LEGACY else {}


def source_fields(basis, chemistry):
    return {FIELD:np.array(list(basis.values()))} if chemistry.get(DATABASE_VOLUMES) else {}


def copied_declarations(metadata):
    return ({key:metadata[key] for key in (DATABASE_VOLUMES,'basis_database')}
            if DATABASE_VOLUMES in metadata else {})
