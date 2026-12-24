"""Immutable non-isothermal CT stage packages. A0 always uses the model point."""
import math
from copy import deepcopy
from pathlib import Path
from . import gem_design as gd
from .gem_decisions import activity_contract, verify_model_activity, native_ipm_activity
from .gem_system import fingerprint, require, verified, parse as _parse_ipm


def _capability_window(plan):
    """Compiler window comes from the registered source, never a global gate."""
    from frreact_desktop.core.gem_source_registry import supcrtbl_capabilities, tp_window, SUPCRTBL_DATABASE
    model = plan.get('model') or {}
    record = model.get('source_capabilities') or plan.get('source_capabilities')
    if not isinstance(record, dict):
        table = plan.get('table') or {}
        if table.get('database') == SUPCRTBL_DATABASE:
            record = supcrtbl_capabilities(table)
        else:
            raise ValueError('数据源未登记 CT 编译能力，不能确定温压范围')
    window = tp_window(record)
    if window is None:
        raise ValueError('数据源未登记 CT 温度/压力编译窗口')
    return window, record


def _require_point(plan,t,p):
    window, record = _capability_window(plan)
    t0, t1, p0, p1 = window
    require(isinstance(t,(int,float)) and not isinstance(t,bool)
            and isinstance(p,(int,float)) and not isinstance(p,bool)
            and all(math.isfinite(x) for x in (t,p))
            and t0 <= t <= t1 and p0 <= p <= p1,
            ('温压点超出已审查的 SUPCRTBL 单液相窗口 250–300 °C, 17–20 MPa'
             if (t0,t1,p0,p1)==(250.,300.,17e6,20e6) else
             f'温压点超出已登记 CT 编译窗口 {t0:g}–{t1:g} °C, {p0/1e6:g}–{p1/1e6:g} MPa'))


def point_key(plan,t,p):
    return fingerprint(dict(model=plan['model'],inputs=plan['inputs'],initial=plan['initial'],
                            config=plan['physical'],initial_mol=plan['initial_mol'],
                            inventory={k:w['inventory'] for k,w in plan['waters'].items()},
                            temperature_C=t,pressure_Pa=p))


def at_point(plan,key):
    if not key:
        return plan
    point=plan['points'][key]
    physical=deepcopy(plan['physical'])
    physical['config']['hydraulics'].update(point['hydraulics'])
    return dict(plan,physical=physical,**{k:point[k] for k in
                ('table','waters','systems','permissions','volume')})


def geometry_volumes(plan,table,*,compile=False):
    """Bind CT feedback to A0 when requested, preserving native V0 and G0."""
    policy=plan['model'].get('solid_volume_basis','stage')
    require(policy in ('stage','initial'),'Unknown CT solid volume basis')
    key='V_geometry_m3_mol'
    require(all(key not in r for r in plan['table']['species']),'Invalid A0 volume override')
    reference={r['key']:r['V_m3_mol'] for r in plan['table']['species'] if r['state']=='Solid'}
    for r in table['species']:
        if policy=='initial' and r['state']=='Solid':
            value=reference.get(r['key'])
            require(value is not None and math.isfinite(value) and value>0,'Missing A0 solid volume')
            if compile:
                r[key]=value
            require(r.get(key)==value,'Changed A0 geometry volume')
        else:
            require(key not in r,'Unexpected geometry volume')


def compile_point(plan,t,p,directory):
    """Export single-point DCH/IPM/DBR including the full template and CT subsets."""
    contract=verify_model_activity(plan['model'])
    effective=contract['effective']
    _require_point(plan,t,p)
    _, capability = _capability_window(plan)
    source=Path(plan['inputs']['source']['path'])
    table=gd.point(source,t,p,capability=capability)
    geometry_volumes(plan,table,compile=True)
    model=plan['model']
    activity=effective['background']
    dest=Path(directory)
    waters={k:gd.solution(dest/('feed-'+k),table,w,activity,effective['mode'],
                          code=effective['code'],params=effective['params'])
            for k,w in plan['waters'].items()}
    template=gd.assemble(dest/'model',table,plan['template_totals'],model['phases'],
                         activity,effective['mode'],code=effective['code'],
                         params=effective['params'])
    initial_key=gd.initial_water_key(model,plan['waters'])
    hydraulics=gd.hydraulic_reference(table,waters[initial_key])
    physical=deepcopy(plan['physical'])
    physical['config']['hydraulics'].update(hydraulics)
    active=dict(plan,physical=physical,table=table,waters=waters)
    gd.compile_systems(active,dest)
    return dict(template=template,hydraulics=hydraulics,**{k:active[k] for k in
                ('table','waters','systems','permissions','volume')})


def verify_point(plan,key,t,p):
    _require_point(plan,t,p)
    active=at_point(plan,key)
    point=plan['points'][key]
    table=active['table']
    geometry_volumes(plan,table)
    require(key==point_key(plan,t,p) and table['T_K']==t+273.15 and table['P_Pa']==p
            and table['sha256']==plan['table']['sha256'],'Stage does not match the CT model or T/P')
    signature=lambda tab:[(r['key'],r['atoms'],r['mass_kg_mol'],r['charge']) for r in tab['species']]
    require(signature(table)==signature(plan['table']) and active['permissions']==plan['permissions'],
            'Inconsistent phase basis or spatial access: 阶段温压点相清单或权限与初始体系不一致；请返回模型编辑器重新生成')
    missing_groups=sorted(set(plan['systems'])-set(active['systems']))
    extra_groups=sorted(set(active['systems'])-set(plan['systems']))
    require(not missing_groups and not extra_groups,
            f'Inconsistent phase basis or spatial access: 阶段温压点 {key} 分区组不一致，'
            f'缺少 {missing_groups or "无"}，多出 {extra_groups or "无"}；请返回模型编辑器重新生成')
    require({k:w['inventory'] for k,w in active['waters'].items()}==
            {k:w['inventory'] for k,w in plan['waters'].items()}
            and all(w['native']['TK']==table['T_K'] and w['native']['P']==p for w in active['waters'].values())
            and point['hydraulics']==gd.hydraulic_reference(
                table,active['waters'][gd.initial_water_key(plan['model'],plan['waters'])]),
            'Changed stage fluid or hydraulic reference')
    main=point['template']
    system,payload=verified(main['binding'])
    contract=verify_model_activity(plan['model'])
    effective=contract['effective']
    ipm=_parse_ipm(payload['ipm'],'ipm')[1]
    native=native_ipm_activity(ipm)
    require(native['code']==effective['code']
            and native['background']==effective['background']
            and main['binding'].get('mode')==effective['mode'],
            '阶段原生模板的活度策略与模型决策不符')
    require(max(abs(float(a)-float(b)) for a,b in zip(native['PMc'][:5],effective['params']))<=1e-4,
            '阶段原生模板的活度参数与模型决策不符')
    gd.check_tp(system,t,p)
    with gd.GemNode(main['binding']) as node:
        require(node.identity==main['identity'],'Changed stage template')
        gd.Audit(main['binding'],node.dump(),table)
    gd.verify(active)


def verify_schedule(plan,schedule):
    checked={}
    for s in schedule:
        key=s.get('point')
        if not key:
            require('temperature_C' not in s and 'pressure_Pa' not in s,'Missing native stage package')
            continue
        tp=s['temperature_C'],s['pressure_Pa']
        if key not in checked:
            verify_point(plan,key,*tp)
            checked[key]=tp
        require(checked[key]==tp,'Stage points disagree')
    require(set(checked)==set(plan.get('points',{})),'Orphan stage template')


def point_at(schedule,clock):
    if not clock:
        return None
    row,=[s for s in schedule if s['start_s']<clock<=s['end_s']]
    return row.get('point')


def stage_inputs(spec, stages=None):
    """Resolve prescribed, isothermal feed/contact points including initial water.

    A thermodynamic point can be shared. A reaction state additionally depends
    on its position, dose, recipe, physical model and every preceding state.
    """
    plan = spec['gem_ct']
    initial = gd.initial_water_key(plan['model'], plan['waters'])
    boundary = plan['initial']['boundary']
    seen = set()
    rows = []
    sequence = spec['stages'] if stages is None else stages
    require(isinstance(sequence, (list,tuple)) and bool(sequence), '请添加进液阶段')
    first = gd.first_feed_key(plan['model'],plan['waters'])
    clock = 0.
    for index, stage in enumerate([dict(fluid=initial), *sequence]):
        require(isinstance(stage,dict), f'阶段 {index} 记录无效')
        fluid = stage.get('fluid')
        require(fluid in plan['waters'], f'阶段 {index} 请绑定进液')
        require(index!=1 or fluid==first, f'首段应为 {first}')
        if index:
            require(fluid not in seen, f'阶段 {index} {fluid} 已有同名归档端点，请选择不同配方')
            seen.add(fluid)
        t = stage.get('temperature_C', spec['temperature_C'])
        p = stage.get('pressure_Pa', spec['pressure_Pa'])
        q = stage.get('inlet_flow_m3_s', boundary['inlet_flow_m3_s']) if index else 0.
        duration = stage.get('duration_s') if index else 0.
        require(all(type(v) in (int, float) and math.isfinite(v)
                    for v in (t,p,q,duration)) and (not index or min(q,duration)>0),
                f'阶段 {index} 请核对温压、历时与入口流量')
        if plan['table'].get('balance_basis'):
            _require_point(plan,t,p)
            require(10<=t<=350 and 1e5<=p<=5e7,
                    f'阶段 {index} 超出 CT 氯化物黏度代理范围（10–350 °C，0.1–50 MPa），请修改温压')
        steps = stage.get('transport_steps',plan['steps'])
        require(type(steps) is int and steps==plan['steps'] and steps>0,
                f"阶段 {index} 输运步数须与原生体系一致，请填 {plan['steps']}")
        if index:
            require(duration>=86400 and math.isfinite(clock+duration) and clock+duration>clock
                    and math.isfinite(float(q)*duration), f'阶段 {index} 历时至少为一天，供液总量须有限')
            clock += duration
        rows.append(dict(index=index, fluid=fluid, temperature_C=float(t), pressure_Pa=float(p),
                         inlet_flow_m3_s=float(q), duration_s=int(duration) if index and duration == int(duration) else duration,
                         transport_steps=steps))
    return rows


def required_points(spec):
    """Return non-initial CT temperatures and absolute pressures, once each."""
    rows = stage_inputs(spec)
    initial = (rows[0]['temperature_C'], rows[0]['pressure_Pa'])
    points = {}
    for row in rows[1:]:
        tp = row['temperature_C'], row['pressure_Pa']
        if tp != initial:
            points[point_key(spec['gem_ct'], *tp)] = tp
    return points


def stage_manifest(spec, *, verify=True, through=None):
    """Export a dependent sequence, with distinct table and state identities."""
    plan = spec['gem_ct']
    rows = stage_inputs(spec)
    if through is not None:
        require(type(through) is int and 0<=through<len(rows),'阶段索引超出范围')
        rows = rows[:through+1]
    previous = fingerprint({k:v for k,v in plan.items() if k not in ('points','waters')})
    checked = set()
    for row in rows:
        t,p = row['temperature_C'],row['pressure_Pa']
        key = None
        if (t,p) != (spec['temperature_C'],spec['pressure_Pa']):
            key = point_key(plan,t,p)
            require(key in plan.get('points',{}), f"阶段 {row['index']} 缺少匹配的温压点，请重新生成")
            if verify and key not in checked:
                verify_point(plan,key,t,p)
                checked.add(key)
        active = at_point(plan,key)
        table = active['table']
        require((table['T_K'],table['P_Pa'])==(t+273.15,p),'初始或阶段温压包过期，请重新生成')
        water = active['waters'][row['fluid']]
        require(water['inventory']==spec['solutions'][row['fluid']]['composition'],
                '进液组成已变更，请重新生成')
        row.update(point=key,table_sha256=fingerprint(table),feed_sha256=fingerprint(water),
                   source=spec['solutions'][row['fluid']].get('source'),parent_sha256=previous,
                   systems_sha256=fingerprint(active['systems']))
        previous = row['state_sha256'] = fingerprint(row)
    return rows


def require_stage_state(row, cached, parent):
    require(cached.get('state_sha256')==row['state_sha256'] and
            cached.get('parent_sha256')==row['parent_sha256']==parent,
            '阶段输入或父态已变化，请从首个变化阶段重新计算')
