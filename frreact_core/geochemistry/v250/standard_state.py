"""Isolated standard-state export. No equilibrium calls in this process."""
import hashlib
import json
import math
from pathlib import Path
import sys


if __package__:
    from . import gem_redox
else:
    import gem_redox

SUPCRTBL_WINDOW = (250.,300.,17e6,20e6)


def _database_raw(template, rt):
    """Load the exact raw thermodynamic database bound to the template.

    Registered sources derived from a non-embedded database carry an explicit
    ``database_file`` reference with its SHA-256.  Its bytes must match the
    template identity; there is no silent fallback to an embedded database.
    """
    ref = template.get('database_file')
    if ref is not None:
        if (not isinstance(ref, dict)
                or set(ref) != {'path', 'sha256'}
                or not isinstance(ref.get('path'), str)
                or not Path(ref['path']).is_absolute()
                or not isinstance(ref.get('sha256'), str)
                or len(ref['sha256']) != 64):
            raise ValueError('Invalid external database reference')
        if ref['sha256'] != template.get('sha256'):
            raise ValueError('External database digest does not match template')
        path = Path(ref['path'])
        if path.is_symlink() or not path.is_file():
            raise ValueError('External database file missing')
        try:
            if path.stat().st_size > 64_000_000:
                raise ValueError('External database file too large')
            raw_bytes = path.read_bytes()
        except OSError as exc:
            raise ValueError(f'External database file unreadable: {path.name}') from exc
        if hashlib.sha256(raw_bytes).hexdigest() != template['sha256']:
            raise ValueError('Unreviewed database or changed external database file')
        try:
            raw = raw_bytes.decode('utf-8')
            parsed = json.loads(raw)
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError('Invalid external database JSON') from exc
        if not isinstance(parsed, dict) or not isinstance(parsed.get('Species'), dict):
            raise ValueError('Invalid external database JSON')
        return raw
    try:
        return rt.Embedded.getAsString(template['database'])
    except Exception as exc:
        raise ValueError('Unreviewed database: no embedded or external database source') from exc


def _window(limits):
    """Resolve the compiler-verified window supplied by a registered source.

    ``None`` retains the historical SUPCRTBL window for existing direct calls;
    newly generalized sources pass an explicit capability window instead of
    relying on this module as a global temperature/pressure gate.
    """
    if limits is None:
        return SUPCRTBL_WINDOW
    if isinstance(limits, (list, tuple)):
        if len(limits) != 4:
            raise ValueError('Invalid temperature/pressure window')
        window = tuple(float(x) for x in limits)
    elif isinstance(limits, dict):
        node = limits
        if isinstance(node.get('capabilities'), dict):
            caps = node['capabilities']
            node = caps.get('ct_projection', node)
        if isinstance(node.get('ct_projection'), dict) and 'temperature_window_C' not in node:
            node = node['ct_projection']
        try:
            tw = node['temperature_window_C']
            pw = node['pressure_window_Pa']
            if len(tw) != 2 or len(pw) != 2:
                raise KeyError
            window = (float(tw[0]), float(tw[1]), float(pw[0]), float(pw[1]))
        except (KeyError, TypeError, ValueError, IndexError):
            raise ValueError('DataSource has no registered temperature/pressure capability') from None
    else:
        raise ValueError('DataSource has no registered temperature/pressure capability')
    if not all(math.isfinite(x) for x in window) or window[0] > window[1] or window[2] > window[3]:
        raise ValueError('Invalid temperature/pressure capability window')
    return window


def record_coverage(template, probes=None, *, limits=None):
    """Audit raw record temperature/pressure declarations without exporting.

    The result deliberately does not turn the presence of model parameters or
    missing/defaulted bounds into a coverage claim.  This is an offline probe
    used by the point-applicability report; ``export`` keeps its independent
    compiler window and record check unchanged.
    """
    import reaktoro as rt
    raw = _database_raw(template, rt)
    if (hashlib.sha256(raw.encode()).hexdigest() != template.get('sha256')
            or rt.__version__ != template.get('version')):
        raise ValueError('Unreviewed database or changed database identity')
    parsed = json.loads(raw)
    records = parsed.get('Species')
    if not isinstance(records, dict):
        raise ValueError('Invalid database Species table')
    template_rows = template.get('species')
    if not isinstance(template_rows, list) or not template_rows:
        raise ValueError('Template has no species table')
    window = _window(limits)
    t0, t1, p0, p1 = window

    def inspect_record(row):
        name = row.get('key')
        if gem_redox.finite(template) and name in gem_redox.DATA:
            return dict(name=name, model=row['model'], family=row['model'],
                        declared_Tmin=298.15, declared_Tmax=643.15,
                        declared_Pmin=1e5, declared_Pmax=50e6,
                        has_Tmin=True, has_Tmax=True, has_Pmin=True, has_Pmax=True)
        record = records.get(name)
        if not isinstance(record, dict):
            raise ValueError('Template species missing from database: %s' % name)
        models = record.get('StandardThermoModel')
        if not isinstance(models, dict) or not models:
            raise ValueError('Missing StandardThermoModel record: %s' % name)
        family = sorted(models)[0]
        data = models[family] if isinstance(models[family], dict) else {}
        return dict(
            name=name, model=row.get('model') or family,
            family=family,
            declared_Tmin=data.get('Tmin'),
            declared_Tmax=data.get('Tmax'),
            has_Tmin='Tmin' in data,
            has_Tmax='Tmax' in data,
            declared_Pmin=data.get('Pmin'),
            declared_Pmax=data.get('Pmax'),
            has_Pmin='Pmin' in data,
            has_Pmax='Pmax' in data,
        )

    template_records = [inspect_record(row) for row in template_rows]
    raw_families = {}
    for name, record in records.items():
        models = record.get('StandardThermoModel')
        if not isinstance(models, dict) or not models:
            continue
        family = sorted(models)[0]
        data = models[family] if isinstance(models[family], dict) else {}
        slot = raw_families.setdefault(family, dict(
            raw_count=0, with_Tmin=0, with_Tmax=0, explicit_Tmin=set(),
            explicit_Tmax=set(), missing_bounds=0))
        slot['raw_count'] += 1
        if 'Tmin' in data:
            slot['with_Tmin'] += 1
            slot['explicit_Tmin'].add(data.get('Tmin'))
        if 'Tmax' in data:
            slot['with_Tmax'] += 1
            slot['explicit_Tmax'].add(data.get('Tmax'))
        if 'Tmin' not in data or 'Tmax' not in data:
            slot['missing_bounds'] += 1
    raw_summary = {}
    for family, slot in sorted(raw_families.items()):
        raw_summary[family] = dict(
            raw_count=slot['raw_count'], with_Tmin=slot['with_Tmin'],
            with_Tmax=slot['with_Tmax'],
            missing_Tmin_or_Tmax=slot['missing_bounds'],
            distinct_explicit_Tmin=sorted(slot['explicit_Tmin'], key=lambda x: (x is None, str(x))),
            distinct_explicit_Tmax=sorted(slot['explicit_Tmax'], key=lambda x: (x is None, str(x))),
        )
    template_summary = {}
    for rec in template_records:
        slot = template_summary.setdefault(rec['family'], dict(
            template_count=0, with_Tmin=0, with_Tmax=0, missing_Tmin_or_Tmax=0,
            declared_Tmin=sorted({r['declared_Tmin'] for r in template_records
                                  if r['family'] == rec['family'] and r['has_Tmin']},
                                 key=lambda x: (x is None, str(x))),
            declared_Tmax=sorted({r['declared_Tmax'] for r in template_records
                                  if r['family'] == rec['family'] and r['has_Tmax']},
                                 key=lambda x: (x is None, str(x))),
            names_without_explicit_bounds=sorted(
                r['name'] for r in template_records
                if r['family'] == rec['family']
                and not (r['has_Tmin'] and r['has_Tmax'])),
        ))
        slot['template_count'] += 1
        slot['with_Tmin'] += int(rec['has_Tmin'])
        slot['with_Tmax'] += int(rec['has_Tmax'])
        slot['missing_Tmin_or_Tmax'] += int(not (rec['has_Tmin'] and rec['has_Tmax']))
    template_probes = template_records
    probe_rows = []
    for index, probe in enumerate(probes or []):
        if isinstance(probe, dict):
            label = probe.get('label') or ('probe-%d' % index)
            temperature_C = probe.get('temperature_C')
            pressure_Pa = probe.get('pressure_Pa')
        elif isinstance(probe, (list, tuple)) and len(probe) >= 2:
            label = 'probe-%d' % index
            temperature_C, pressure_Pa = probe[0], probe[1]
        else:
            raise ValueError('Invalid probe record')
        if not all(isinstance(x, (int, float)) and math.isfinite(x)
                   for x in (temperature_C, pressure_Pa)):
            raise ValueError('Invalid probe temperature/pressure')
        temperature_K = float(temperature_C) + 273.15
        pressure = float(pressure_Pa)
        rejections = []
        for rec in template_probes:
            lo = rec['declared_Tmin']
            hi = rec['declared_Tmax']
            bad_t = ((lo is not None and temperature_K < float(lo))
                     or (hi is not None and temperature_K > float(hi)))
            if bad_t:
                rejections.append(dict(
                    name=rec['name'], family=rec['family'],
                    declared_Tmin=lo, declared_Tmax=hi,
                    temperature_K=temperature_K))
        psat = None
        water_error = None
        water_props_evaluable = False
        electro_props_evaluable = False
        try:
            psat = float(rt.waterSaturationPressureWagnerPruss(temperature_K))
            water = rt.waterThermoPropsWagnerPruss(
                temperature_K, pressure, rt.StateOfMatter.Liquid)
            water_props_evaluable = bool(math.isfinite(float(water.D)))
            electric = rt.waterElectroPropsJohnsonNorton(temperature_K, pressure, water)
            electro_props_evaluable = bool(math.isfinite(float(electric.epsilon)))
        except Exception as exc:  # report evaluation failure, fail closed below
            water_error = str(exc)
        probe_rows.append(dict(
            label=label, temperature_C=float(temperature_C),
            temperature_K=temperature_K, pressure_Pa=pressure,
            pressure_MPa=pressure / 1e6, pressure_bar=pressure / 1e5,
            compiler_window_C=[t0, t1], compiler_window_Pa=[p0, p1],
            within_compiler_window=bool(
                t0 <= float(temperature_C) <= t1 and p0 <= pressure <= p1),
            declared_record_rejections=rejections,
            all_template_records_within_declared_bounds=not rejections,
            template_records_without_explicit_bounds=sum(
                1 for rec in template_records
                if not (rec['has_Tmin'] and rec['has_Tmax'])),
            record_count_checked=len(template_records),
            psat_Pa=psat,
            single_liquid=bool(psat is not None and pressure > psat),
            single_liquid_margin_Pa=(pressure - psat) if psat is not None else None,
            water_props_evaluable=water_props_evaluable,
            electro_props_evaluable=electro_props_evaluable,
            water_error=water_error,
        ))
    extension_requirements = [
        '不能仅修改温度/压力上限；扩大窗口前须以来源记录核验每个模板物种的温压适用区间',
        'HKF/WaterHKF 原始记录缺少显式 Tmin/Tmax；HollandPowell 记录的 Tmax=9999 不是经核验的高温覆盖',
        '须逐点评估相分离（饱和蒸气压 Psat）与单液相约束，并在 psat≥P 时关闭液相外推',
        '高温延伸须重新核验水热力学/电学性质、水活度与活度模型盐度适用域及液体密度黏度参数',
        '高温或气相出现时须核验独立气相/挥发流体生成能力与 EOS；当前模型仅支持液相且 EOS 禁用',
        '须在隔离目录完成原生编译、冷读回和单格残差/Audit 后方可声明覆盖；本报告不作覆盖声明',
    ]
    return dict(
        schema='frreact.supcrtbl-record-audit/1',
        database=template.get('database'),
        version=template.get('version'),
        sha256=template.get('sha256'),
        template_species_count=len(template_records),
        raw_species_count=len(records),
        template_families=template_summary,
        raw_families=raw_summary,
        template_records_without_explicit_temperature_bounds=sorted(
            r['name'] for r in template_records
            if not (r['has_Tmin'] and r['has_Tmax'])),
        template_records_without_explicit_pressure_bounds=sorted(
            r['name'] for r in template_records
            if not (r['has_Pmin'] and r['has_Pmax'])),
        probes=probe_rows,
        compiler_window_C=[t0, t1],
        compiler_window_Pa=[p0, p1],
        coverage_claimed=False,
        source_backed_window_extended=False,
        extension_requirements=extension_requirements,
        note=('原始记录审计只报告模板物种记录中显式声明的 Tmin/Tmax 与 Psat/物性可评估性；'
              '缺少显式边界、Tmax=9999 或物性可算均不构成适用性/覆盖证明。'),
    )


def export(template, temperature, pressure, *, limits=None, upgrade=False):
    import reaktoro as rt
    t, p = temperature+273.15, pressure
    if not math.isfinite(temperature) or not math.isfinite(pressure):
        raise ValueError('Unreviewed database or outside selected hydrothermal range')
    t0, t1, p0, p1 = _window(limits)
    raw = _database_raw(template, rt)
    if (hashlib.sha256(raw.encode()).hexdigest() != template['sha256']
            or rt.__version__ != template['version'] or not t0 <= temperature <= t1
            or not p0 <= p <= p1):
        raise ValueError('Unreviewed database or outside selected hydrothermal range')
    records = json.loads(raw)['Species']
    db = rt.Database.fromStringJSON(raw)
    if upgrade:
        template = gem_redox.upgrade(template, db, records)
    redox = gem_redox.finite(template)
    if redox:
        gem_redox.validate(template)
        calibration = gem_redox.exchange(db)
        if template.get('alunite') != calibration:
            raise ValueError('Changed alunite calibration')
        if p <= float(rt.waterSaturationPressureWagnerPruss(t)):
            raise ValueError('P <= Psat, single liquid cannot be certified')
    water = rt.waterThermoPropsWagnerPruss(t, p, rt.StateOfMatter.Liquid)
    electric = rt.waterElectroPropsJohnsonNorton(t, p, water)
    def derivatives(obj, name):
        return [float(getattr(obj, name+s))*u for s,u in
                zip(('', 'T', 'TT', 'P', 'PP'), (1, 1, 1, 1e5, 1e10))]
    result = dict(template, T_K=t, P_Pa=p, denW=derivatives(water,'D'),
                  epsW=derivatives(electric,'epsilon'), Psat_Pa=float(rt.waterSaturationPressureWagnerPruss(t)))
    if redox:
        # Standard fugacity of 1 bar. This reference never enters the inventory.
        result['oxygen_gas_reference_J_mol'] = float(db.species('O2(g)').props(t,1e5).G0)
    for rec in result['species']:
        name = rec['key']
        if redox and name in gem_redox.DATA:
            rec.update(gem_redox.mineral(name, template['kg_mol'], t, p, calibration))
            continue
        record_limits = records[name]['StandardThermoModel'][rec['model']]
        if not record_limits.get('Tmin',0) <= t <= record_limits.get('Tmax',math.inf):
            raise ValueError('Temperature outside record '+name)
        if not record_limits.get('Pmin',0) <= p <= record_limits.get('Pmax',math.inf):
            raise ValueError('Pressure outside record '+name)
        if redox:
            record = records[name]
            counts = {}
            for token in record['Elements'].split():
                count, atom = token.split(':')
                counts[atom] = counts.get(atom,0.) + float(count)
            if (rec['atoms'] != counts or rec['charge'] != record.get('Charge',0.)
                    or rec['state'] != record['AggregateState']):
                raise ValueError('Changed formula or charge '+name)
        species = db.species(name)
        state = species.props(t,p)
        rec.update(G_J_mol=float(state.G0), V_m3_mol=float(state.V0))
        if rec['state']=='Solid' and rec['V_m3_mol'] <= 0:
            raise ValueError('Invalid solid volume '+name)
        if float(species.molarMass()) != rec['mass_kg_mol']:
            raise ValueError('Changed species '+name)
    return result


if __name__ == '__main__':
    args = sys.argv[1:]
    limits = None
    upgrade = '--finite-redox' in args
    if upgrade:
        args.remove('--finite-redox')
    if '--window' in args:
        i = args.index('--window')
        if len(args) < i + 5:
            raise SystemExit('--window requires tmin tmax pmin pmax')
        limits = tuple(float(x) for x in args[i+1:i+5])
        args = args[:i] + args[i+5:]
    probes = None
    if '--probes-json' in args:
        i = args.index('--probes-json')
        if len(args) < i + 2:
            raise SystemExit('--probes-json requires JSON list')
        probes = json.loads(args[i+1])
        args = args[:i] + args[i+2:]
    if '--record-audit' in args:
        args = [x for x in args if x != '--record-audit']
        if args:
            raise SystemExit('usage: standard_state.py --record-audit [--probes-json JSON] [--window tmin tmax pmin pmax]')
        json.dump(record_coverage(json.load(sys.stdin), probes, limits=limits),
                  sys.stdout, allow_nan=False)
        raise SystemExit(0)
    if len(args) != 2:
        raise SystemExit('usage: standard_state.py TEMPERATURE_C PRESSURE_PA [--window tmin tmax pmin pmax]')
    json.dump(export(json.load(sys.stdin), float(args[0]), float(args[1]), limits=limits, upgrade=upgrade),
              sys.stdout, allow_nan=False)
