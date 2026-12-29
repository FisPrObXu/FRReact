"""Read-only display shared by the model and experiment tabs."""
from PySide6.QtWidgets import QPlainTextEdit
from .language import current
from ..core.rm_ht_queue import registered, SOLVER


class FrozenHistory(QPlainTextEdit):
    def __init__(self):
        super().__init__()
        self.setReadOnly(True)
        self.setProperty("keepOriginalText",True)
        self.revision=None
        if current():
            current().changed.connect(self.render)
        self.hide()

    def load(self,cat,revision,spec):
        self.revision=revision
        self.cat=cat
        self.plan=spec['rm_ht']
        self.render()
        self.show()

    def render(self,*_):
        if not self.revision:return
        en=getattr(current(),'code','en')=='en'
        def tr(a,b):return a if en else b
        p=self.plan
        m=p['model']
        experiment=p.get('experiment')
        subtitle=(tr('Frozen model   ·   Prescribed doses','冻结模型   ·   限定供液剂量') if experiment else
                  tr('Frozen model   ·   Continuous supply','冻结模型   ·   持续供水情景'))
        lines=[m['specimen']+'   ·   PhreeqcRM HT   ·   '+self.revision,
               subtitle,
               ' × '.join(map(str,m['shape_zyx'][::-1]))+f"   ·   PETSc   ·   MPI × {m['ranks']}",
               tr('A0   ·   Water speciation only. All precursor minerals retained.',
                  'A0   ·   仅水相配分。保留全部初始矿物。'),
               tr('Ti(IV) hydrolysis constants extrapolated above 300 °C.',
                  'Ti(IV) 水解常数在 300 °C 以上采用外推。'),'']
        if p.get('continuous_ht'):
            profile=p['continuous_ht']
            lines.insert(2,profile['source']+'   ·   '+profile['sha256'])
        if experiment and experiment.get('version')=='ht-dose-history/1':
            if experiment.get('equilibrium_illite'):
                lines.extend([tr('Illite-Al   ·   Reversible local equilibrium. Zero initial mass.',
                                 '铝质伊利石   ·   局部双向平衡，起始库存为零。'),
                              tr('Illite above 300 °C is a model extrapolation.',
                                 '伊利石在 300 °C 以上使用模型外推。')])
            lines.extend([tr('Control','对照工单')+'   ·   '+experiment['control'],
                          tr('Protolith analogue','原岩类比')+'   ·   U1527 T5   ·   '+p['parent_rock']['reference'],
                          tr('Dissolution only','仅溶解')+'   ·   '+', '.join(m['dissolution_only']),
                          tr('Supply duration only. Synthetic feeds.','时间为累计供水历时。配方为假设情景。'),''])
        rows=self.cat.query('SELECT id FROM runs WHERE model_revision_id=? AND solver=? ORDER BY created',
                            (self.revision,SOLVER))
        for row in rows:
            d=registered(self.cat,row['id'])
            lines.append(row['id'])
            for i,s in enumerate(d['schedule']):
                point=p.get('points',{}).get(s.get('point'),p)
                t=point['table']
                flow=s.get('inlet_flow_m3_s',p['initial']['boundary']['inlet_flow_m3_s'])
                lines.append(f"{s['bath']}   ·   {s['start_s']/31557600:g}–{s['end_s']/31557600:g} yr"
                    f"   ·   {t['T_K']-273.15:.12g} °C   ·   {t['P_Pa']/1e6:.12g} MPa   ·   {flow:.7g} m³/s")
                if experiment and experiment.get('version')=='ht-dose-history/1':
                    bath=s['bath']
                    if bath=='N':
                        dose=f"Fe(in) / Fe(A0) = {experiment['nominal_N_Fe_to_solid_Fe']:g}"
                    else:
                        wr=experiment['initial_WR'] if not i else experiment['late_WR']
                        dose=f"W/R = {wr[bath] if isinstance(wr,dict) else wr:g} kg/kg"
                    lines.append(f"    {dose}   ·   pH {point['waters'][bath]['pH']:.3f}")
            lines.extend([tr('Database','数据库')+'   ·   '+d['database_sha256'],''])
        if m.get('phase_error_weights'):
            lines.append(tr('Mineral tolerance factors','逐相误差限收紧倍数'))
            lines.extend(f"    {name}   × {factor:g}" for name,factor in m['phase_error_weights'].items())
            lines.append('')
        lines.extend([tr('Mineral candidates','候选矿物')+f"   ·   {len(m['phases'])}",
                      '     '.join(m['phases']),'',tr('Components','组分'),'     '.join(m['components'])])
        self.setPlainText('\n'.join(lines))
