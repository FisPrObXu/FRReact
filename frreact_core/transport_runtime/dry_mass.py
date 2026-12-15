"""Stock and dry-denominator contributions to weight percentages."""
from math import isclose, isfinite

def require(ok, message):
    if not ok:
        raise ValueError(message)

def close(a,b,scale=0.):
    require(isfinite(a) and isfinite(b) and isclose(a,b,rel_tol=2e-10,abs_tol=1e-22+2e-10*abs(scale)),
            f'Conflicting stock or mass reductions {a} and {b}')


def split(start,end,g_mol,dry_before,dry_end):
    """Use the same final dry denominator for both terms as the mineral table."""
    require(all(isfinite(x) and x>0 for x in (dry_before,dry_end,g_mol)) and
            all(isfinite(x) and x>=0 for x in (start,end)),'Invalid partition input')
    w0=.1*g_mol*start/dry_before
    w1=.1*g_mol*end/dry_end
    stock=.1*g_mol*(end-start)/dry_end
    dry=w0*(dry_before-dry_end)/dry_end
    close(w1-w0,stock+dry,max(w1,w0))
    return dict(start_wt_pct=w0,end_wt_pct=w1,change_pp=w1-w0,stock_pp=stock,dry_mass_pp=dry)



