"""Explicit conservative advection/diffusion on the chemistry graph."""
import math
import numpy as np


class GraphTransport:
    def __init__(self,grid,recipes,schedule,duration_s):
        self.grid=grid
        self.recipes={k:np.asarray(v,float) for k,v in recipes.items()}
        self.schedule=schedule
        self.duration=float(duration_s)
        if not math.isfinite(self.duration) or self.duration<=0:raise ValueError('invalid stop time')
        lengths={a.shape for a in self.recipes.values()}
        if len(lengths)!=1 or len(next(iter(lengths)))!=1 or any(not np.isfinite(a).all() for a in self.recipes.values()):
            raise ValueError('recipes require a common finite component order')
        self.size=next(iter(lengths))[0]
        self.inflow=grid.boundary_outward_q_m3_s<0
        self.outflow=grid.boundary_outward_q_m3_s>0
        self.fins=grid.boundary_face[self.inflow]
        # Sum contributions to shared cells in the same order between processes.
        self.inlet_faces=tuple(sorted(set(self.fins)))
        self.bins=grid.boundary_cell[self.inflow]
        self.bouts=grid.boundary_cell[self.outflow]
        self.qin=-grid.boundary_outward_q_m3_s[self.inflow]
        self.qout=grid.boundary_outward_q_m3_s[self.outflow]
        self.events={0.,self.duration}
        time_tol=1e-12*self.duration
        for label in self.inlet_faces:
            if label not in schedule:raise ValueError(f'no fluid schedule for incoming face {label}')
            previous=0.
            for row in schedule[label]:
                a,b=row['start_s'],row['end_s']
                if row['recipe_id'] not in self.recipes or abs(a-previous)>time_tol or not a<b<=self.duration+time_tol:
                    raise ValueError(f'invalid schedule on {label}')
                self.events.update((float(a),min(self.duration,float(b))));previous=b
            if abs(previous-self.duration)>time_tol:raise ValueError(f'schedule does not cover runtime on {label}')
        self.events=tuple(sorted(self.events))
        outgoing=np.zeros(len(grid.water_m3))
        np.add.at(outgoing,grid.internal_from,grid.internal_q_m3_s)
        np.add.at(outgoing,self.bouts,self.qout)
        for i in (0,1):np.add.at(outgoing,grid.diffusion_endpoints[:,i],grid.diffusion_m3_s)
        rate=float(np.max(outgoing/grid.water_m3))
        self.stable_dt=.8/rate if rate else self.duration

    def step(self,c,t,dt):
        g=self.grid; c=np.asarray(c,float)
        if c.shape!=(len(g.water_m3),self.size) or not np.isfinite(c).all():raise ValueError('invalid active concentrations')
        e=min((r for r in self.events if r>t),default=self.duration)
        if dt<=0 or dt>min(self.stable_dt,e-t)*(1+1e-12):raise ValueError('step crosses a recipe event or CFL limit')
        v=g.water_m3*1000.
        mol_rate=np.zeros_like(c); flux_q=g.internal_q_m3_s[:,None]*1000.*c[g.internal_from]
        np.add.at(mol_rate,g.internal_from,-flux_q);np.add.at(mol_rate,g.internal_to,flux_q)
        i,j=g.diffusion_endpoints.T
        diff=g.diffusion_m3_s[:,None]*1000.*(c[i]-c[j])
        np.add.at(mol_rate,i,-diff);np.add.at(mol_rate,j,diff)
        inc=np.empty((len(self.fins),self.size))
        for label in self.inlet_faces:
            recipe=next(x['recipe_id'] for x in self.schedule[label] if x['start_s']<=t<x['end_s'])
            ix=self.fins==label;inc[ix]=self.qin[ix,None]*1000.*self.recipes[recipe]
        out=self.qout[:,None]*1000.*c[self.bouts]
        np.add.at(mol_rate,self.bins,inc);np.add.at(mol_rate,self.bouts,-out)
        return c+dt*mol_rate/v[:,None],dt*inc.sum(axis=0),dt*out.sum(axis=0)

    def weighted_outlet(self,c):
        names=self.grid.boundary_face[self.outflow]
        return {str(b):np.average(c[self.bouts[names==b]],axis=0,weights=self.qout[names==b]) for b in set(names)}

    def advance(self,c,at,until,max_dt=math.inf,*,observe_transport=None):
        return self._advance(c,at,until,max_dt,observe_transport,self.step)

    def _advance(self,c,at,until,max_dt,observe_transport,step):
        x=np.asarray(c,float).copy(); in_mol=np.zeros(self.size); out_mol=np.zeros(self.size)
        steps=0
        while at<until:
            e=min((t for t in self.events if t>at),default=until)
            dt=min(self.stable_dt,max_dt,until-at,e-at)
            nxt=at+dt
            if nxt<=at:raise ArithmeticError('floating-point schedule made no progress')
            if observe_transport is not None:
                observe_transport('before',at,nxt)
            x,a,b=step(x,at,dt)
            if observe_transport is not None:
                observe_transport('after',at,nxt)
            in_mol+=a;out_mol+=b;steps+=1
            at=nxt
        return x,in_mol,out_mol,steps
