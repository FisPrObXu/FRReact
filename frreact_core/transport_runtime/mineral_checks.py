"""Bind explicit specimen phases to the database, existing class support and native A0."""
import math
import numpy as np

from geochemistry.v250 import class_material, mineral_basis, phase_database
from transport_runtime.contract import INPUTS, read, sha256_file

REVIEW=INPUTS/'phase-review'
SOURCES=REVIEW/'sources.json'
SULFUR_SOLIDS={'S(alpha)','S(beta)','S(gamma)'}


def endmember_volumes():
    """Optional declarations, only for specimens selecting the cited geometric reference."""
    table=read(SOURCES)
    records={}
    for phase,row in table['endmembers'].items():
        volume=math.sqrt(3)/2*row['a_A']**2*row['c_A']
        if abs(volume-row['V_A3'])>row['V_uncertainty_A3'] or row['Z']!=3:
            raise ValueError(f'Check the hexagonal cell parameters and formula count of {phase}')
        # One cubic angstrom = 1e-24 cm3. Use the tabulated volume, not rounded axes.
        v=round(row['V_A3']*0.602214076/row['Z'],2)
        source=(f"{table['crystal_source']['doi']} Table 2, {row['name']}, 450 C synthesis, "
                f"{row['V_A3']} A^3, Z={row['Z']} ({row['Z_source']}). Fixed geometric reference.")
        records[phase]=dict(molar_volume_cm3_mol=v,source=source)
    return records


def review_classes(cfg,site):
    """Report incompatibility with the frozen kernel before any equilibrium calculation."""
    chemistry=cfg['chemistry']
    db=chemistry['database']
    basis=mineral_basis.for_config(cfg)
    class_material.validate(cfg,basis)
    rules=cfg['class_model']
    classes=cfg['classes']
    destinations=rules['precipitation']
    if not {'Anhydrite','Halite'}<=basis.keys():
        raise ValueError('The qualified interface kernel indexes both Anhydrite and Halite. Review the kernel before using this axis.')
    if not {'2','3'}<=classes.keys() or site in ('2','3'):
        raise ValueError('The current shared capacity operator uses body classes 2 and 3, distinct from the interface class')
    for label in ('2','3'):
        if set(classes[label]['material']['volume_phases'])!=set(basis):
            raise ValueError(f'Incomplete shared body volume support in class {label}')
    if any(('2' in row)!=('3' in row) for row in destinations.values()):
        raise ValueError('The current shared capacity operator needs identical target sets on body classes 2 and 3')
    if set(destinations.get('Anhydrite',{}))!={site}:
        raise ValueError('The qualified solver checks Anhydrite growth only on the wetted interface')
    if not any(site in destinations[k] for k in rules.get('capacity_limited_precipitation',{})):
        raise ValueError('No volume-active throat mineral on the selected interface')
    if rules['hydraulics']!='evolving':
        raise ValueError('The specimen model requires evolving hydraulic feedback')
    declarations=chemistry.get(mineral_basis.DATABASE_VOLUMES,{})
    native=phase_database.aliases(db,basis)
    if len(set(native.values()))!=len(basis):
        raise ValueError('Duplicate native phase identity')
    catalog=phase_database.solid_phases(db)
    references=endmember_volumes()
    source=read(SOURCES)
    rows={}
    for name,vm in basis.items():
        rule=destinations.get(name,{})
        declaration=declarations.get(name)
        if not rule:
            raise ValueError('No declared precipitation support for equilibrium phase '+name)
        data=catalog[native[name]]
        if name in references and data['elements']!=source['endmembers'][name]['elements']:
            raise ValueError('Alunite endmember identity changed for '+name)
        # A complete record pasted under the opposite phase must also fail.
        # Independently documented references remain eligible for scientific review.
        for expected,reference in references.items():
            if declaration and declaration['source']==reference['source']:
                if name!=expected or declaration!=reference:
                    raise ValueError(f'{name} inconsistent with the cited crystal record for {expected}')
        occupied=[k for k,c in classes.items() if class_material.porosities(c)[1]<1.
                  and c['solid_volume_fractions'].get(name,0)>0]
        active=[k for k,c in classes.items() if c['material']['accessible']
                and name in c['material']['reactive_phases']]
        affected=set(rule)|(set(occupied)&set(active))
        volume=[k for k,c in classes.items() if name in c['material']['volume_phases']]
        evolving=[k for k in volume if classes[k]['material'].get('permeability_exponent')]
        if name not in mineral_basis.SUPPORTED and not affected.issubset(evolving):
            raise ValueError(f'New phase {name} lacks explicit volume or hydraulic feedback at {sorted(affected-set(evolving))}')
        rows[name]=dict(native=native[name],formula=data['formula'],elements=data['elements'],
            molar_volume_cm3_mol=vm,volume_source=declaration['source'] if declaration else 'FRReact frozen mineral_basis',
            initial_classes=occupied,reactive_classes=active,precipitation=rule,
            volume_classes=volume,hydraulic_classes=evolving,
            limited_to_wetted_target=name in rules.get('capacity_limited_precipitation',{}))
    return dict(database=db,site=site,phases=rows,reference_sha256=sha256_file(SOURCES),
        sulfur_solid_entries=sorted(SULFUR_SOLIDS&basis.keys()))


def verify_support(data,a0,record):
    """Use the actual A0 operator and archived element matrix, including user-defined phases."""
    from geochemistry.v250.interface_domains import ReactionOwners
    from transport_runtime.adaptive import layout_for
    material=data['materials']
    target=material.ids[data['target']]
    audit=review_classes(data['config'],target)
    rows=audit['phases']
    if (list(rows)!=list(material.phases) or set(rows)!=set(a0['minerals'])
            or data['aliases']!={k:r['native'] for k,r in rows.items()}):
        raise ValueError('Mineral axes or database mapping changed in A0')
    declared=data['grid'].get('geohistory_input',{}).get('phase_review')
    if declared is not None and declared!=audit:
        raise ValueError('The declared class permissions or phase identities differ from the built model')
    if a0.get('label_mapping'):
        audit['label_mapping']=a0['label_mapping']
    audit['specimen_review_sha256']=record['sources']['phase_review']['sha256']
    layout=layout_for(data,material,data['parent']['water_volume_m3'])
    owners=ReactionOwners.from_material(material,layout,target)
    masks=owners.masks()
    shared=owners.shared_body_capacity()
    if (not np.array_equal(material.vm,shared.molar_volume)
            or not np.array_equal(material.vm,mineral_basis.volumes(mineral_basis.from_metadata(data['grid'])))):
        raise ValueError('Archived volume axis differs from model')
    for j,(phase,row) in enumerate(rows.items()):
        item=a0['minerals'][phase]
        if (data['phase_catalog'][row['native']]['elements']!=row['elements']
                or material.vm[j]!=row['molar_volume_cm3_mol']*1e-6):
            raise ValueError('Database atoms or geometric volume differ for '+phase)
        initial=float(material.initial_stock[...,j].sum())
        np.testing.assert_allclose(initial,item['initial_mol'],rtol=2e-10,atol=1e-22)
        if not row['initial_classes'] and (initial!=0 or item['occupied_native_input_sites']!=0):
            raise ValueError('Initial mass without a specimen source for '+phase)
        row.update(initial_mol=initial,equilibrated_mol=item['final_mol'],
            initial_solid_m3=initial*material.vm[j],equilibrated_solid_m3=item['final_mol']*material.vm[j],
            initial_allowed_sites=item['allowed_native_sites'],
            shared_capacity_sites=int(shared.precipitate[:,:,j].any(axis=1).sum()),
            mobile_sites_at_A0=int(masks[:layout.n_mobile,j].sum()),
            film_sites_at_A0=int(masks[layout.n_mobile:,j].sum()))
    return audit
