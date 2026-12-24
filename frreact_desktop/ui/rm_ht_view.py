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
        lines=[m['specimen']+'   ·   PhreeqcRM HT   ·   '+self.revision,
               tr('Frozen model   ·   Continuous supply','冻结模型   ·   持续供水情景'),
               ' × '.join(map(str,m['shape_zyx'][::-1]))+f"   ·   PETSc   ·   MPI × {m['ranks']}",
               tr('A0   ·   Water speciation only. All precursor minerals retained.',
                  'A0   ·   仅水相配分。保留全部初始矿物。'),
               tr('Ti(IV) hydrolysis constants extrapolated above 300 °C.',
                  'Ti(IV) 水解常数在 300 °C 以上采用外推。'),'']
        if p.get('continuous_ht'):
            profile=p['continuous_ht']
            lines.insert(2,profile['source']+'   ·   '+profile['sha256'])
        rows=self.cat.query('SELECT id FROM runs WHERE model_revision_id=? AND solver=? ORDER BY created',
                            (self.revision,SOLVER))
        for row in rows:
            d=registered(self.cat,row['id'])
            lines.append(row['id'])
            for s in d['schedule']:
                t=p.get('points',{}).get(s.get('point'),p)['table']
                flow=s.get('inlet_flow_m3_s',p['initial']['boundary']['inlet_flow_m3_s'])
                lines.append(f"{s['bath']}   ·   {s['start_s']/31557600:g}–{s['end_s']/31557600:g} yr"
                    f"   ·   {t['T_K']-273.15:.12g} °C   ·   {t['P_Pa']/1e6:.12g} MPa   ·   {flow:.7g} m³/s")
            lines.extend([tr('Database','数据库')+'   ·   '+d['database_sha256'],''])
        lines.extend([tr('Mineral candidates','候选矿物')+f"   ·   {len(m['phases'])}",
                      '     '.join(m['phases']),'',tr('Components','组分'),'     '.join(m['components'])])
        self.setPlainText('\n'.join(lines))
