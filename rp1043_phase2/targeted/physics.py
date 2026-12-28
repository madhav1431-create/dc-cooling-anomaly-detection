"""Load-matched thermodynamic features with explicit operating-change handling."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import PolynomialFeatures

from targeted.channels import FIELDS


def logmean(large, small):
    """Log mean for valid positive terminal differences. Undefined samples remain masked."""
    good=(large > 0.05)&(small > 0.05)
    out=np.full_like(large,np.nan)
    same=good & (np.abs(large-small)<1e-6)
    out[same]=(large[same]+small[same])/2
    ok=good & ~same
    out[ok]=(large[ok]-small[ok])/np.log(large[ok]/small[ok])
    return out


def summary(x):
    """Return robust per-window operating point, responses, and evidence reliability."""
    if x.shape[1:]!=(24,len(FIELDS)) or not np.isfinite(x).all():
        raise ValueError("Input must contain 24 complete rows in the recorded channel order")
    (ei,eo,ci,co,pe,pc,p,fc,fe,sc,ea,ca,te,tc,ss,sd,ts,td,wei,weo,wci,wco,amps)=x.astype(float).transpose(2,0,1)
    # The onboard thermometers sometimes contain out-of-range codes. Substitute their paired
    # laboratory measurements when the two disagree by more than 4 F, without dropping windows.
    wei,weo,wci,wco=[np.where(abs(v-r)>4,r,v) for v,r in zip((wei,weo,wci,wco),(ei,eo,ci,co))]
    qe=(ei-eo)*fe/24
    qc=(co-ci)*fc/24
    q2=qe+p/3.517
    lift=tc-te
    rise=td-ts
    lm=logmean(tc-ci,tc-co)
    le=logmean(ei-te,eo-te)
    inlet=np.maximum(tc-ci,2)
    eva=np.maximum(wei-te,2)
    charge=sc/np.maximum(tc-wci,2)
    heat=qc/np.maximum(lm,.2)
    u2=q2/np.maximum(lm,.2)
    obs={
        "FWC":fc,"FWE":fe,"PRC":pc,"PRE":pe,"TRC":tc,"TRE":te,"kW":p,
        "TEA":ea,"TCA":ca,"subcool":sc,"suction_sh":ss,"discharge_sh":sd,
        "T_suc":ts,"T_dis":td,"kW_per_ton":p/np.maximum(qe,10),
        "cond_rise":co-ci,"imbalance":q2-qc,"pressure_lift":pc-pe,
        "subcool_eff":charge,"LMTDc":lm,"LMTDe":le,
        "UA_water":np.log(np.maximum(heat,0.1)),"UA_balance":np.log(np.maximum(u2,0.1)),
        "cond_eff":(wco-wci)/np.maximum(tc-wci,2),"evap_eff":(wei-weo)/eva,
        "sh_eff":ss/eva,"discharge_eff":sd/np.maximum(td-wco,3),
        "conductance":fc*(co-ci)/inlet,"rise":rise,"tons_per_rise":qe/np.maximum(rise,10),
        "sub_minus_sh":sc-ss,"sub_plus_dis":sc+sd,"liquid_inlet":tc-sc-ci,
        "liquid_delta":tc-sc-ci-(ei-eo),"approach_minus_sc":ca-sc,
        "work_lift":p/np.maximum(lift,10),"relative_lift":lift/np.maximum(ci-eo,5),
        "suction_delta":ts-eo,"sub_minus_rise":sc-(co-ci),"hotgas":td-co,
        "amps_per_kw":amps/np.maximum(p,5),"evap_UA":qe/np.maximum(le,.2)}
    med=np.median
    context=np.column_stack([(med(eo,axis=1)-45)/5,(med(ci,axis=1)-75)/10,
                             (med(qe,axis=1)-60)/30])
    # Softly weight changes instead of conditioning on a future steady interval.
    delta=np.maximum.reduce([np.std(eo,axis=1)/.8,np.std(ci,axis=1)/.8,np.std(qe,axis=1)/3])
    stable=0.08+0.92/(1+delta**2)
    values=np.stack(list(obs.values()),axis=2)
    from warnings import catch_warnings, simplefilter
    with catch_warnings():
        simplefilter("ignore",RuntimeWarning)
        centers=np.nanmedian(values,axis=1)
    centers[np.sum(np.isfinite(values),axis=1)<12]=np.nan
    return dict(c=context,v=centers,w=stable,names=list(obs))


def subset(a, ix):
    return {k:v[ix] if isinstance(v,np.ndarray) else v for k,v in a.items()}


def robust(x):
    m=np.nanmedian(x,axis=0)
    mad=np.nanmedian(abs(x-m),axis=0)
    return m,np.maximum(1.4826*mad,1e-5)


class Healthy:
    """Cubic response surface plus local corrections conditional on matching healthy loads."""
    def fit(self, stats):
        c,y,w=stats["c"],stats["v"],stats["w"]
        if len(y)<100:
            raise ValueError("Insufficient healthy training data")
        self.poly=PolynomialFeatures(3,include_bias=False)
        u=self.poly.fit_transform(c)
        valid=np.isfinite(y).all(axis=1) & (w>.12)
        reg=Ridge(alpha=.05).fit(u[valid],y[valid],sample_weight=w[valid])
        # Two robust refits reduce the influence of startup and shutdown.
        for _ in range(2):
            err=y[valid]-reg.predict(u[valid])
            m,s=robust(err)
            mag=np.median(abs((err-m)/s),axis=1)
            reg.fit(u[valid],y[valid],sample_weight=w[valid]**1.5/np.maximum(1,mag)**2)
        self.reg=reg
        self.coords=c[valid]
        self.err=y[valid]-reg.predict(u[valid])
        self.near=NearestNeighbors(n_neighbors=32,algorithm="kd_tree").fit(self.coords)
        self.names=stats["names"]
        self.location,self.scale=robust(self.err)
        return self

    def transform(self,stats):
        c,y=stats["c"],stats["v"]
        if stats["names"]!=self.names:
            raise ValueError("Columns changed")
        e=y-self.reg.predict(self.poly.transform(c))
        dist,ix=self.near.kneighbors(c)
        # Robust local center and width with shrinkage to the global residual distribution.
        m,s=robust(self.err[ix].transpose(1,0,2))
        a=.8/(1+np.square(dist[:,[10]]/.60))
        loc=(1-a)*self.location+a*m
        width=np.clip((1-a)*self.scale+a*s, .55*self.scale, 2*self.scale)
        z=np.nan_to_num((e-loc)/width,nan=0).clip(-6,6)
        # Paired evidence for loss of charge and heat transfer changes.
        g=lambda k:z[:,self.names.index(k)]
        joint=np.column_stack([
            -g("LMTDc")-g("subcool_eff"),g("LMTDc")-g("subcool_eff"),
            -g("LMTDc")-g("rise")-g("kW_per_ton"),g("liquid_delta")-g("UA_balance"),
            -g("conductance")+g("approach_minus_sc"),g("subcool")-g("suction_sh"),
            g("PRC")-g("PRE"),g("sub_plus_dis")-g("suction_sh")])
        return np.column_stack([z,np.clip(joint/2,-6,6)])


def continuous(d):
    return ((d["run"][1:]==d["run"][:-1])&(np.diff(d["row"])==24)&(np.diff(d["segment"])==0))


def track(d,z,w,alpha):
    """One-sided state. Dampen transient evidence and initialize each segment from a neutral prior."""
    links=continuous(d)
    out=np.empty_like(z)
    for i in range(len(z)):
        if i==0 or not links[i-1]:
            out[i]=z[i]*w[i]
        else:
            gain=alpha*w[i]
            out[i]=out[i-1]+gain*(z[i]-out[i-1])
    return out
