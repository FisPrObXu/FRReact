"""Read-only database and native partition inventory of a saved model revision."""
from hashlib import sha256
from pathlib import Path

from frreact_core.geochemistry.v250.gem_system import parse, verified, require, check_tp


def inventory(spec):
    """The source subset, master template and local supports have different axes."""
    require(spec['chemistry_engine']=='GEMS3K','请先选择 GEMS3K 模型修订')
    plan=spec.get('gem_ct')
    if plan:
        table=plan['table']
        solids=[v['key'] for v in table['species'] if v['state']=='Solid']
        aqueous=[v['key'] for v in table['species'] if v['state']=='Aqueous']
        axes=sorted(table['kg_mol'])
        ref=plan['inputs']['source']
        model=plan['model']
        notes=[]
        from frreact_core.geochemistry.v250.gem_design import generic_model
        generic = generic_model(model)
        from frreact_desktop.core import gem_source_registry as registry
        try:
            if sha256(Path(ref['path']).read_bytes()).hexdigest()!=ref['sha256']:
                notes.append('来源模板已更改，请在模型编辑器重新生成')
            if generic:
                from frreact_desktop.core.gem_preflight import verify_ct_source
                verify_ct_source(plan)
            else:
                registry.validate_supcrtbl_table(Path(ref['path']), expected_sha256=ref['sha256'],
                                                 plan_table=table)
        except OSError:
            notes.append('找不到来源模板，请检查安装和原始路径')
        except ValueError as exc:
            notes.append('来源模板未经核验  '+str(exc))
        missing=set(plan['model']['phases'])-set(solids)
        if missing:
            notes.append('缺少固相数据  '+'、'.join(sorted(missing)))
        if model.get('source_capabilities') is not None:
            caps=model['source_capabilities']
            source_id=model.get('source_id') or 'registered'
            branch=model.get('source_branch')
            fingerprint=model.get('source_fingerprint')
            label=model.get('source_name') or source_id
        elif table.get('database')==registry.SUPCRTBL_DATABASE:
            caps=registry.supcrtbl_capabilities()
            source_id='gems:supcrtbl'; branch=None
            fingerprint=table['sha256']; label='SUPCRTBL'
        else:
            caps={'schema':registry.SCHEMA,'capabilities':{}}
            source_id='unregistered'; branch=model.get('source_branch')
            fingerprint=model.get('source_fingerprint'); label=source_id
        window=registry.tp_window(caps)
        if window is None:
            cap=registry.capability(caps,'ct_projection')
            scope=cap.get('reason') or '未登记 CT 编译温压窗口'
            cap_text='编译窗口  未登记  '+str(scope)
        else:
            t0,t1,p0,p1=window
            scope=registry.capability(caps,'ct_projection').get('window_scope') or 'compiler_verified'
            cap_text=('编译窗口  %g–%g °C，%g–%g MPa（%s；非数据库全局范围）'
                      %(t0,t1,p0/1e6,p1/1e6,scope))
        if branch is not None:
            notes.append('来源分支  '+str(branch))
        if fingerprint:
            notes.append('来源指纹  '+str(fingerprint))
        provider = ('Reaktoro '+str(table['version'])
                    if (source_id=='gems:supcrtbl'
                        or table.get('database')==registry.SUPCRTBL_DATABASE)
                    else str(label)+' '+str(table['version']))
        details=[*notes,'热力学数据源 · 模型选用的记录',table['database'],
                 provider,'数据库 SHA-256  '+table['sha256'],
                 cap_text,'已生成  %.6g °C，%.6g MPa'%(table['T_K']-273.15,table['P_Pa']/1e6),
                 '标准态模板  '+ref['path'],'模板 SHA-256  '+ref['sha256'],
                 '元素与组分  '+'、'.join(axes),'固相  '+'、'.join(solids),
                 '水相物种  '+'、'.join(aqueous),
                 '此处列出修订使用的数据子集。可装载的求解体系见下方各分区。']
        yield ('热力学数据',label,len(axes),len(aqueous),len(solids),table['sha256'][:12]),details
    entries=[('模板','原生体系',spec.get('gem_system'),None)]
    if plan:
        for group,record in sorted(plan['systems'].items()):
            role='界面水' if group.startswith('film-') else '移动水'
            entries.append((role,group,record['binding'],record['identity']))
    for role,key,binding,identity in entries:
        try:
            system,payload=verified(binding)
            _,dch=parse(payload['dch'],'dch')
            gas=[k for k,c in zip(system['phases'],dch['ccPH'],strict=True) if c in ('g','f')]
            t=system['temperature_C']
            p=system['pressure_Pa']
            if plan:
                check_tp(system,table['T_K']-273.15,table['P_Pa'])
                require(not gas,'已启用自由气相，不适用于本 CT 模型')
            if identity:
                require(identity['system_sha256']==binding['sha256'] and
                        all(identity[k]==system[k] for k in ('components','species','phases')),
                        '原生读回清单与修订不符')
            details=['已核对文件摘要  '+key,'来源  '+binding['source'],binding['entry'],
                     '体系 SHA-256  '+binding['sha256'],
                     '温度  %g–%g °C    绝压  %g–%g MPa'%(t[0],t[-1],p[0]/1e6,p[-1]/1e6),
                     '独立气相  '+('、'.join(gas) if gas else '关闭'),
                     '初猜  '+binding['mode']]
            if identity:
                details.extend(['生成时原生读回  GEMS3K '+identity['engine_version'],
                                '分区矿物  '+'、'.join(plan['permissions'][key])])
            details.extend(k.upper()+'  '+v for k,v in system['files'].items())
            for label,axis in [('IC','components'),('相','phases'),('DC','species')]:
                details.append(label+'\n'+'  '.join(f'{i} {s}' for i,s in enumerate(system[axis])))
            yield (role,key,len(system['components']),len(system['species']),
                   len(system['phases']),binding['sha256'][:12]),details
        except (ValueError,TypeError,OSError,KeyError) as exc:
            yield (role,key,'—','—','—','需核对'),[key,str(exc),'返回模型编辑器的计算体系页，重新生成或选择原生清单。']
