"""Single pure-phase equilibrium with an explicit physical scale and a hard pore limit."""
import math
from sys import float_info
from .gem_amounts import audit_dbr
from .gem_finite import check_pure_duals
from . import gem_numerics as controls
from .gem_system import fingerprint,parse,require,verified
from .gem_node import GemNode,domain_key


def _describe(binding):
    system,data=verified(binding)
    _,d=parse(data['dch'],'dch')
    require(system['solutions']==1 and d['ccPH']==['a','s'] and d['nDCinPH'][1]==1
            and binding['mode']=='AIA',"Require one aqueous and one pure solid phase in AIA mode")
    j=d['nDCs']
    coeff=d['A'][j*d['nIC']:(j+1)*d['nIC']]
    vm=d['V0'][j]
    require(len(coeff)==d['nIC'] and min(coeff)>=0 and max(coeff)>0 and
            math.isfinite(vm) and vm>0,"Invalid stoichiometry or volume")
    return system,j,coeff,vm


def solve_contact(binding,cell,domain,aqueous,*,dose_scale,previous_mol,capacity_m3):
    """Aqueous totals are mol per reference dose. Stock and capacity are physical.

    Test the unconstrained minimum first. An inactive DUL can create spurious
    bound solutions. When active use the finite solid amount as the unit, with
    identical physical feed, stock, volume and acceptance checks.
    """
    domain_key(cell,domain)
    system,j,coeff,vm=_describe(binding)
    require(all(math.isfinite(x) for x in (dose_scale,previous_mol,capacity_m3)) and
            dose_scale>0 and previous_mol>=0 and capacity_m3>=previous_mol*vm,
            "Invalid physical scale, parent stock or capacity")
    axes=system['components']
    require(set(aqueous)==set(axes) and all(math.isfinite(x) and x>=0 for x in aqueous.values())
            and aqueous.get('Zz')==0,"Missing component or non-neutral solution")
    phase=system['phases'][1]
    def evaluate(active):
        scale=capacity_m3/vm if active and capacity_m3>0 else dose_scale
        require(math.isfinite(scale) and scale>0,"Invalid volume scale")
        with GemNode(binding) as node:
            require(hasattr(node.lib,'fr_gem_values'),"Full precision DBR is required")
            q=node.dump()
            q['bIC']=[aqueous[k]*(dose_scale/scale)+a*previous_mol/scale
                      for k,a in zip(axes,coeff,strict=True)]
            if active:
                upper=capacity_m3/(vm*scale)
                if upper*scale*vm>capacity_m3:
                    upper=math.nextafter(upper,0.)
                q['dul'][j]=upper
            out,status=node.solve(q)
            dual=check_pure_duals(binding,q,out)[phase]
            require(dual['sign_residual']<controls.AFFINITY,"Inconsistent mineral constraint")
            if not active:
                require(out['xDC'][j]<q['dul'][j],"Unconstrained solve hit the native upper limit")
            stock=out['xDC'][j]*scale
            gap=capacity_m3-stock*vm
            if active:
                require(0<=gap<=96*float_info.epsilon*capacity_m3,"Unresolved active capacity")
            audit=audit_dbr(binding,out)
            for h,(k,a) in enumerate(zip(axes,coeff,strict=True)):
                expected=aqueous[k]*dose_scale+a*previous_mol
                require(math.isclose(expected,out['bIC'][h]*scale,rel_tol=1.e-14),
                        "Physical inventory changed in native solve")
                for error in (audit['bIC_minus_species_mol'][k],
                        audit['solution_minus_species_mol'][system['phases'][0]][k],
                        audit['bSP_minus_solid_species_mol'][k]):
                    require(abs(error)<=1.e-12+1.e-11*abs(out['bIC'][h]),"Inventory closure failed")
                require(abs(math.fsum([expected,-out['bPS'][h]*scale,-a*stock]))<=
                        1.e-12*scale+1.e-11*abs(expected),"Aqueous/solid split failed")
            return dict(snapshot=node.snapshot(cell,domain),scale=scale,dual=dual,status=status,
                        stock_mol=stock,remaining_m3=gap,active=active)
    free=evaluate(False)
    answer=evaluate(True) if free['remaining_m3']<0 else free
    payload=dict(schema='frreact.gem-ct-single/1',phase=phase,capacity_m3=capacity_m3,
                 dose_scale=dose_scale,feed=aqueous.copy(),previous_mol=previous_mol,
                 accepted=answer,overrun=free if answer['active'] else None)
    return dict(payload=payload,sha256=fingerprint(payload))


def read_contact(binding,record,cell,domain):
    """Read and verify a physical parent without re-running the equilibrium solver."""
    system,j,coeff,vm=_describe(binding)
    data=record['payload']
    require(record['sha256']==fingerprint(data) and data['schema']=='frreact.gem-ct-single/1'
            and data['phase']==system['phases'][1],"Inconsistent physical snapshot")
    accepted=data['accepted']
    scale=accepted['scale']
    with GemNode(binding) as node:
        node.restore(accepted['snapshot'],cell,domain)
        out=node.dump()
        require(out==accepted['snapshot']['payload']['dbr'],"Native DBR failed exact recovery")
    stock=out['xDC'][j]*scale
    require(scale>0 and stock==accepted['stock_mol'] and
            data['capacity_m3']-stock*vm==accepted['remaining_m3']>=0,
            "Physical stock or capacity mismatch")
    for k,a,x in zip(system['components'],coeff,out['bIC'],strict=True):
        require(math.isclose(x*scale,data['feed'][k]*data['dose_scale']+
                a*data['previous_mol'],rel_tol=1.e-14),"Recovered inventory mismatch")
    return stock,accepted['remaining_m3']
