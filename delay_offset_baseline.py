"""Two-parameter baseline per joint: state[t] = command[t - d] + offset.

d is chosen in 0..7 frames and offset is the mean residual, both fitted on episodes 0-34;
prints held-out RMS on episodes 35-49 as JSON. Usage: python delay_offset_baseline.py <data_dir>
"""
import sys, glob, json, numpy as np, pandas as pd
root=sys.argv[1]
df=pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(root+'/data/**/*.parquet', recursive=True))])
eps={e:(np.stack(g.sort_values('frame_index')['action'].values),np.stack(g.sort_values('frame_index')['observation.state'].values)) for e,g in df.groupby('episode_index')}
tr=[e for e in eps if e<35]; te=[e for e in eps if e>=35]
def resid(E,d,j,off=0.0):
    r=[]
    for e in E:
        a,s=eps[e]; n=len(s)
        # prediction: state[t] = action[t-d] + off; first d frames use state[0]
        p=np.concatenate([np.full(d,s[0,j]),a[:n-d,j]]) if d>0 else a[:,j].copy()
        r.append(s[d:,j]-p[d:]-off)
    return np.concatenate(r)
out={}
for j in range(6):
    best=None
    for d in range(0,8):
        off=float(np.mean(resid(tr,d,j)))
        rms=float(np.sqrt(np.mean(resid(tr,d,j,off)**2)))
        if best is None or rms<best[2]: best=(d,off,rms)
    d,off,_=best
    out[j]=dict(delay=d,offset=round(off,3),test_rms=round(float(np.sqrt(np.mean(resid(te,d,j,off)**2))),3))
print(json.dumps(out))
