"""Packed exact cost DP for hard list-normalized selectors.
Keys have finite Q automata. A packed word is only an encoding of their state.
"""
from collections import defaultdict,Counter
import math,random
import numpy as np
import memrl

def automata(panels,D,P,mandatory):
    # Cache only each per-key update schedule. Matrix columns may be inactive.
    now={};size=Counter();layers=[]
    for j,p in enumerate(panels):
        ops=defaultdict(list)
        for end,t,i,vi,f,z,h in sorted(D[j]):ops[f].append((z,h))
        step=[]
        for f,seq in ops.items():
            vals=now.get(f,[0.])
            labels={0.:0}
            source=[]
            for old in vals:
                states={old:0}
                for z,h in seq:
                    trial=dict(states) if h or not mandatory else {}
                    for x,w in states.items():
                        y=.7*x+.3*z
                        trial[y]=min(trial.get(y,10**9),w+int(h))
                    states=trial
                source.append([(labels.setdefault(y,len(labels)),w) for y,w in states.items()])
            size[f]=max(size[f],len(labels))
            now[f]=list(labels)
            step.append((f,source))
        layers.append((step,{f:np.array(a) for f,a in now.items()}))
    layout={};n=0
    for f,m in size.items():
        width=max(1,(m-1).bit_length())
        layout[f]=(n,(1<<width)-1);n+=width
    return layers,layout,n

def collapse(x,c):
    if len(x)<2:return x,c
    order=np.argsort(x,kind="stable")
    a=x[order];ix=np.r_[0,np.nonzero(a[1:]!=a[:-1])[0]+1]
    return a[ix],np.minimum.reduceat(c[order],ix)

def code(x,pos):
    offset,mask=pos
    return ((x>>np.uint64(offset))&np.uint64(mask)).astype(np.int32)

def mask(layout,key):
    i,m=layout[key];return np.uint64(m<<i)

def moves(x,c,f,tab,layout,ub):
    pos=layout[f];bits=mask(layout,f)
    codes=code(x,pos)
    slots=np.array([len(z) for z in tab])[codes]
    count=int(slots.sum())
    if count>15_000_000:raise OverflowError(("packing",count))
    dense=np.zeros((len(tab),max(map(len,tab))),dtype=np.uint64)
    cost=np.full(dense.shape,10**6,dtype=np.int32)
    for i,r in enumerate(tab):
        for j,(v,d) in enumerate(r):
            dense[i,j]=np.uint64(v<<pos[0]);cost[i,j]=d
    words=[];vals=[]
    for j in range(dense.shape[1]):
        newc=c+cost[codes,j];ok=newc<=ub
        if ok.any():
            words.append((x[ok]&~bits)|dense[codes[ok],j]);vals.append(newc[ok])
    assert words
    return collapse(np.concatenate(words),np.concatenate(vals))

def compare(p,P,x,layout,maps):
    keys,sims,t=p
    varied={i:maps[f][code(x,layout[f])] for i,f in enumerate(keys) if f in maps}
    m=len(keys)
    if not varied:
        assert memrl.decision(sims,[0.]*m,"hybrid",P.k,random.Random(1),0.,-2.,None,P.params)==t
        return np.ones(len(x),dtype=bool)
    center,width,floor=P.params
    ok=np.ones(len(x),dtype=bool)
    for i,a in varied.items():
        if i in t:ok&=a>=floor
        elif len(t)<P.k:ok&=a<floor
    if len(t)<P.k:
        if any(i not in varied and i not in t for i in range(m)):ok[:]=False
        return ok
    if len(t)==m:return ok
    avg=sum(varied.values())/m
    var=(sum((a-avg)**2 for a in varied.values())+(m-len(varied))*avg**2)/m
    scale=np.sqrt(var)
    small=scale<=1.e-9
    scale[small]=1.
    low=np.full(len(x),np.inf);high=np.full(len(x),-np.inf)
    zero=np.clip(-avg/scale,-3.,3.)
    base=[(v-center)/width for v in sims]
    for i in range(m):
        if i in varied:
            if i in t:y=base[i]+np.clip((varied[i]-avg)/scale,-3.,3.)
            else:y=np.where(varied[i]>=floor,base[i]+np.clip((varied[i]-avg)/scale,-3.,3.),-np.inf)
        else:y=base[i]+zero
        if i in t:low=np.minimum(low,y)
        else:high=np.maximum(high,y)
    # Use scalar semantics for near comparisons, including equal normalized scores.
    # These intervals are conservative for the observed 1..20 item panels. For
    # very small variance, likewise defer to statistics.pstdev's exact calculation.
    near=ok&((np.abs(low-high)<1.e-6)|((var<1.e-12)&(var>0.)))
    result=ok&(low>high)
    if near.any():
        rng=random.Random(0)
        for j in np.flatnonzero(near):
            q=[float(varied[i][j]) if i in varied else 0. for i in range(m)]
            result[j]=memrl.decision(sims,q,"hybrid",P.k,rng,0.,-2.,None,P.params)==t
    return result

def validate(p,P,x,layout,maps):
    keys,sims,t=p
    active=np.uint64(0)
    for f in keys:
        if f in maps:active|=mask(layout,f)
    if not active:
        return np.ones(len(x),dtype=bool)
    if len(x)>10000:
        proj,rev=np.unique(x&active,return_inverse=True)
        z=[compare(p,P,proj[a:a+50000],layout,maps) for a in range(0,len(proj),50000)]
        return np.concatenate(z)[rev]
    return compare(p,P,x,layout,maps)

def local_block(x,c,j,panels,layers,layout,last,bits,P,ub):
    """Project onto a small set of keys read together. Rejoin only the
    feasible minimum-cost transitions, after eliminating dead keys.
    """
    step,maps=layers[j]
    scope=set(panels[j][0])&set(maps)
    mi=np.uint64(0)
    for f in scope:mi|=mask(layout,f)
    end=j
    while end+1<len(panels) and not layers[end+1][0]:
        row=panels[end+1]
        if row is not None and not (set(row[0])&set(maps)).issubset(scope):break
        end+=1
    dead=np.uint64(0)
    for f in scope:
        if last[f]<=end:dead|=mask(layout,f)
    if dead==0:return None
    vals,rev=np.unique(x&mi,return_inverse=True)
    if len(vals)>2**(64-bits) or len(vals)>20000:return None
    tag=np.arange(len(vals),dtype=np.uint64)<<np.uint64(bits)
    a=vals|tag;w=np.zeros(len(a),dtype=np.int32)
    for f,tab in step:a,w=moves(a,w,f,tab,layout,ub)
    for q in range(j,end+1):
        if panels[q] is not None:
            sel=validate(panels[q],P,a,layout,maps)
            a=a[sel];w=w[sel]
    a,w=collapse(a&~dead,w)
    src=(a>>np.uint64(bits)).astype(np.int64)
    n=np.bincount(src,minlength=len(vals));nstart=np.cumsum(n)-n
    result=[];paid=[]
    for t in range(int(n.max())):
        idx=np.flatnonzero(n[rev]>t)
        out=nstart[rev[idx]]+t
        price=c[idx]+w[out]
        ok=price<=ub
        result.append((x[idx[ok]]&~mi)|(a[out[ok]]&mi))
        paid.append(price[ok])
    x,c=collapse(np.concatenate(result),np.concatenate(paid))
    return x,c,end

def solve(panels,D,last,P,mandatory,ub=99999,debug=False,block_threshold=50000):
    layers,layout,bits=automata(panels,D,P,mandatory)
    if bits>64:raise OverflowError(("packed bits",bits))
    x=np.array([0],dtype=np.uint64);c=np.array([0],dtype=np.int32)
    peak=1;seen=0;skip=-1
    for j,(p,(step,maps)) in enumerate(zip(panels,layers)):
        if j<=skip:continue
        if step and len(x)>block_threshold:
            block=local_block(x,c,j,panels,layers,layout,last,bits,P,ub)
            if block is not None:
                x,c,skip=block
                peak=max(peak,len(x));seen+=len(x)
                if debug:print('factor',j,skip,len(x),flush=True)
                continue
        for f,tab in step:
            x,c=moves(x,c,f,tab,layout,ub)
            peak=max(peak,len(x))
        if p is None:continue
        seen+=len(x)
        hit=validate(p,P,x,layout,maps)
        x=x[hit];c=c[hit]
        if debug and (len(x)>30000 or j%20==0):print('packed',P.label,j,len(x),peak,c.min(),flush=True)
        assert len(x)
        keep=np.uint64(0)
        for f in p[0]:
            if last[f]==j and f in layout:keep|=mask(layout,f)
        if keep:x,c=collapse(x&~keep,c)
    assert len(x)==1
    return int(c[0]),peak,seen
