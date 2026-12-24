"""Local mass-action corrector for intermediate BDF evaluations only.

Recover the two T,P-dependent Helgeson coefficients from a native GEMS3K
solution. Re-solve all balances and the water activity equation at changed
totals. Fall back to GEMS on unsupported activity conventions, loss of rank
or failure of a residual check. Outer endpoints always use the native node.
"""
import math
import numpy as np

LN10=2.302585093
NW=55.50837344


class Helgeson:
    def __init__(self,c,audit,out):
        self.audit=audit
        self.mw=audit.mass[-1]
        self.z2=audit.A[:-1,-1]**2
        self.T=np.eye(len(audit.names))
        # Replace the oxygen column with reducing equivalents. This avoids
        # subtracting the large water component in the redox Jacobian.
        self.T[:,audit.names.index('O')]=audit.reference
        self.M=audit.A@self.T
        self.H=self.M[-1]
        self.D=self.M[:-1]
        self.u=np.asarray(out['uIC'])
        self.base=audit.A@self.u-audit.g
        x=np.asarray(out['xDC'])
        I=out['IS']
        S=x[:-1].sum()/x[-1]
        xw=1/(1+S)
        self.start=np.r_[np.zeros(len(self.u)),math.log(x[-1]),I,S]
        gamma=np.log(np.array(out['gam'][:-1]))
        n=gamma[self.z2==0][0]
        ion=gamma[self.z2==1][0]
        den=c.table['denW'][0]*.001
        eps=c.table['epsW'][0]
        self.A=1.82483e6*math.sqrt(den)/(c.temperature*eps)**1.5
        self.B=(LN10*self.A*math.sqrt(I)/(n-ion)-1)/math.sqrt(I)
        self.b=(n-math.log(xw)-1+xw)/(LN10*I)
        aw,lg,*_=self.coefficients(I,S)
        if (not 0.<self.B<20. or max(abs(lg-gamma))>1.e-7 or
                abs(aw-self.base[-1])>1.e-7):
            raise ValueError('Unsupported aqueous activity convention')
        self.lp=math.log(NW)
        self.last=self.start
        self.charge=audit.names.index('Zz')

    def coefficients(self,I,S):
        return _coefficients(I,S,self.z2,self.mw,self.A,self.B,self.b)

    def correct(self,b):
        target=b@self.T
        target[self.audit.names.index('O')]=math.fsum(b*self.audit.reference)
        result=_compiled()(target,self.last,self.base,self.M,self.z2,self.mw,self.A,self.B,self.b)
        if result is None:
            return None
        y,amounts,gamma=result
        # Check the original elemental axes independently of the transformed
        # redox equations in the Newton step.
        error=amounts@self.audit.A-b
        if (np.max(abs(error)/(1.e-12+1.e-11*abs(b)))>1. or
                abs(error[self.charge])>=1.e-12 or (amounts<0.).any()):
            return None
        self.last=y
        return self.u+self.T@y[:-3],amounts,gamma,y[-2]

    @classmethod
    def verify_saved(cls,c,audit,b,u,x,gamma,I,B,bgam):
        from .gem_system import require
        model=cls.__new__(cls)
        model.z2=audit.A[:-1,-1]**2
        model.mw=audit.mass[-1]
        model.A=1.82483e6*math.sqrt(c.table['denW'][0]*.001)/(c.temperature*c.table['epsW'][0])**1.5
        model.B,model.b=B,bgam
        require(x.shape==audit.mass.shape and u.shape==b.shape and (x>=0).all()
                and x[-1]>0 and 0<B<20.,'Wrong internal speciation')
        aw,g,*_=model.coefficients(I,x[:-1].sum()/x[-1])
        dual=audit.A@u-audit.g
        require((abs(x@audit.A-b)<=1.e-12+1.e-11*abs(b)).all() and
                abs(I-.5*x[:-1]@model.z2/(x[-1]*model.mw))<3.e-12 and
                np.allclose(np.exp(g),gamma,atol=0.,rtol=1.e-10) and
                abs(dual[-1]-aw)<1.e-9 and
                np.allclose(x[:-1],np.exp(dual[:-1]-g)*(x[-1]/NW),rtol=1.e-9,atol=1.e-30),
                'Invalid corrected aqueous record')


def _coefficients(I,S,z2,mw,A,B,b):
    if not (0.<I<20 and 0.<S<2.):
        raise ValueError('Outside local aqueous model')
    root=math.sqrt(I)
    h=B*root
    L=1+h
    x=1/(1+S)
    logx=math.log(x)
    g=logx+1-x+LN10*(b*I-A*root/L*z2)
    dg=LN10*(b-.5*A*z2/(root*L*L))
    v=2*mw*A/(B**3)
    aw=logx+2-x-1/x+LN10*(v*(L-1/L-2*math.log(L))-.5*b*I*S)
    da=LN10*(v*(h/L)**2*B/(2*root)-.5*b*S)
    ds=-x+x*x-1-LN10*.5*b*I
    return aw,g,dg,x*x-x,da,ds


def _iterate(target,start,base,M,z2,mw,A,B,b):
    # Potential increments, log moles of solvent, ionic strength, and
    # solute/solvent mole ratio. Derivatives include water activity.
    y=start.copy()
    H=M[-1]
    D=M[:-1]
    size=len(y)
    J=np.empty((size,size))
    residual=np.empty(size)
    for it in range(10):
        w=math.exp(y[-3])
        I=y[-2]
        S=y[-1]
        aw,g,gi,gs,ai,as_=_coefficients(I,S,z2,mw,A,B,b)
        chem=base+M@y[:-3]
        if not np.isfinite(chem).all() or chem[:-1].max()>40.:
            return None
        mol=np.exp(chem[:-1]-math.log(NW)-g)
        x=mol*w
        calc=x@D+w*H
        residual[:-3]=calc-target
        v=mol*z2*(.5/mw)
        ionic=v.sum()
        total=mol.sum()
        residual[-3]=chem[-1]-aw
        residual[-2]=ionic-I
        residual[-1]=total-S
        if (np.max(np.abs(residual[-3:]))<2.e-12 and
                (np.abs(residual[:-3])<=3.e-14+3.e-13*np.abs(target)).all()):
            amounts=np.empty(len(x)+1)
            amounts[:-1]=x
            amounts[-1]=w
            return y,amounts,np.exp(g)
        weighted=x.reshape((-1,1))*D
        J[:-3,:-3]=D.T@weighted
        J[:-3,-3]=calc
        J[:-3,-2]=-gi@weighted
        J[:-3,-1]=-gs*(x@D)
        J[-3,:-3]=H
        J[-3,-3],J[-3,-2],J[-3,-1]=0.,-ai,-as_
        J[-2,:-3]=v@D
        J[-2,-3],J[-2,-2],J[-2,-1]=0.,-1.-v@gi,-gs*ionic
        J[-1,:-3]=mol@D
        J[-1,-3],J[-1,-2],J[-1,-1]=0.,-mol@gi,-1.-gs*total
        dy=np.linalg.solve(J,residual)
        if not np.isfinite(dy).all():
            return None
        y-=dy*min(1.,3./max(3.,np.max(np.abs(D@dy[:-3]))))
    return None


from functools import lru_cache


@lru_cache(maxsize=1)
def _compiled():
    try:
        from numba import njit
        from numba.extending import register_jitable
    except ImportError:
        return _iterate
    register_jitable(_coefficients)
    return njit(cache=False,fastmath=False,nogil=True)(_iterate)
