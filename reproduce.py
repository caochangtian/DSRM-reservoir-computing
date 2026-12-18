"""Reproduce the six adopted models. No local absolute paths or historical modules."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
from pathlib import Path
import argparse,json,time,hashlib,sys
import numpy as np
from src import core as c
ROOT=Path(__file__).resolve().parent
MODELS={'RPS_RC':('RPS_RC',0),'RPS_SLP':('RPS_ANN',1),'HAR_RC':('HAR_RC',2),'HAR_SLP':('HAR_RAW_INPUT',4),'RPS_without_reservoir':('RPS_WITHOUT_DYNAMICS',7),'HAR_without_reservoir':('HAR_WITHOUT_RESERVOIR_72',5)}
SEEDS=[20261102,20261103,20261104];LAMS=[.0001,.01,.1,1.]

def load():
 d=ROOT/'data/prepared';lab=np.load(d/'LABELS.npz');bits=np.load(d/'aligned_aug_36x24.npy',mmap_mode='r');h=np.load(d/'har_development.npz');ht=np.load(d/'har_heldout_test.npz');return lab,bits,h,ht

def features(name,bits,hx,q):
 if name=='RPS_without_reservoir':return (c.rwords(bits)/15.).astype(float)
 if name.startswith('RPS'):return c.rfeatures(MODELS[name][0],bits)
 if name=='HAR_without_reservoir':
  z=c.hfeatures('HAR_WITHOUT_RESERVOIR',hx,q);return np.concatenate([z,z],axis=-1)
 return c.hfeatures(MODELS[name][0],hx,q)

def arrays(name,train,lab,bits,h,ht,q=None):
 rt=lab['training']
 if name.startswith('RPS'):return features(name,bits[:,rt] if train else bits[0:1,~rt],None,None),lab['y'][rt if train else ~rt]
 a=h if train else ht;return features(name,None,a['x'],q),a['y']

def evaluate(names,modeldir,out,mc=True):
 lab,bits,h,ht=load();reference=json.loads((ROOT/'reference/current_results.json').read_text(encoding='utf-8-sig'))['models'];report={}
 for name in names:
  t=time.time();models=[dict(np.load(modeldir/f'{name}_{s}.npz',allow_pickle=False)) for s in SEEDS];q=models[0].get('thresholds');z,y=arrays(name,False,lab,bits,h,ht,q);per=[]
  for seed,m in zip(SEEDS,models):per.append(dict(seed=seed,**c.metric(y,(c.normalized(z[0],m)@m['mapped_weights']).argmax(1))))
  a=[v['accuracy'] for v in per];result={'without_variability':{'mean':float(np.mean(a)),'sd':float(np.std(a,ddof=1)),'per_seed':per},'test_n':len(y)}
  ref=reference[MODELS[name][0]];assert abs(result['without_variability']['mean']-ref['baseline']['mean'])<1e-10,(name,result,ref)
  if mc:
   bank=np.empty((3,100,len(y)),np.uint8)
   words=c.rwords(bits[0:1,~lab['training']])[0] if name=='RPS_RC' else (c.hwords(ht['x'],q) if name=='HAR_RC' else None)
   for draw in range(100):
    rng=np.random.default_rng(np.random.SeedSequence([20261102,draw,0 if name.startswith('RPS') else 1]))
    if name=='RPS_RC':nz=c.PR[0,words,rng.integers(10,size=words.shape,dtype=np.int16)]
    elif name=='HAR_RC':nz=np.concatenate([c.PR[ti,words,rng.integers(10,size=words.shape,dtype=np.int16)].mean(-1).reshape(len(y),36) for ti in [0,1]],axis=1)
    else:nz=z[0]
    for si,m in enumerate(models):
     rg=np.random.default_rng(np.random.SeedSequence([20261103,MODELS[name][1],si,draw]));pi=m['positive_indices'];mi=m['negative_indices'];gp=c.CYCLES[pi,rg.integers(160,size=pi.shape)];gm=c.CYCLES[mi,rg.integers(160,size=mi.shape)];w=m['mapped_weights'].copy();w[:-1]=(gp-gm)*m['amplitude']/m['span'];bank[si,draw]=(c.normalized(nz,m)@w).argmax(1)
   vals=(bank==y).mean(-1).ravel()*100;result['with_variability']={'mean':float(vals.mean()),'sd':float(np.std(vals,ddof=1)),'q025':float(np.quantile(vals,.025)),'q975':float(np.quantile(vals,.975))};np.savez_compressed(out/f'{name}_predictions.npz',prediction=bank,y=y)
   for key in ['mean','q025','q975']:assert abs(result['with_variability'][key]-ref['variability'][key])<1e-10,(name,key,result['with_variability'],ref['variability'])
  result['seconds']=time.time()-t;report[name]=result;(out/'results.json').write_text(json.dumps(report,indent=2));print(name,json.dumps({k:v for k,v in result.items() if k!='without_variability'}),'accuracy',result['without_variability']['mean'],flush=True)
 return report

def train(names,out):
 lab,bits,h,ht=load();ref=json.loads((ROOT/'reference/current_results.json').read_text(encoding='utf-8-sig'))['models'];trained=out/'models';trained.mkdir(exist_ok=True);checks={}
 for name in names:
  q=np.quantile(h['x'].reshape(-1,6),[.3,.7],axis=0).T if name.startswith('HAR') and name!='HAR_SLP' else None;z,y=arrays(name,True,lab,bits,h,ht,q);lam=ref[MODELS[name][0]]['selected_lambda']
  for seed in SEEDS:
   start=time.time();m=c.train(z,y,np.arange(len(y)),lam,seed,MODELS[name][0]);
   if q is not None:m['thresholds']=q
   old=dict(np.load(ROOT/'models'/f'{name}_{seed}.npz'));delta=max(float(np.max(np.abs(m[k]-old[k]))) for k in ['weights','mapped_weights','mean','scale']);np.testing.assert_allclose(m['weights'],old['weights'],rtol=1e-6,atol=1e-7);np.savez_compressed(trained/f'{name}_{seed}.npz',**m);checks[f'{name}_{seed}']={'max_array_difference':delta,'seconds':time.time()-start};(out/'training_checks.json').write_text(json.dumps(checks,indent=2));print('retrained',name,seed,checks[f'{name}_{seed}'],flush=True)
 return trained

def cross_validate(names,out):
 lab,bits,h,ht=load();folds=json.loads((ROOT/'data/manifests/folds.json').read_text(encoding='utf-8-sig'));rows=[];selected={};ref=json.loads((ROOT/'reference/current_results.json').read_text(encoding='utf-8-sig'))['models']
 for name in names:
  folds0=np.asarray(folds['RPS_fold' if name.startswith('RPS') else 'HAR_fold']);y=lab['y'][lab['training']] if name.startswith('RPS') else h['y']
  for f in range(5):
   tr=np.flatnonzero(folds0!=f);va=np.flatnonzero(folds0==f)
   if name.startswith('HAR'):assert not set(h['subject'][tr])&set(h['subject'][va])
   q=np.quantile(h['x'][tr].reshape(-1,6),[.3,.7],axis=0).T if name.startswith('HAR') and name!='HAR_SLP' else None;z,_=arrays(name,True,lab,bits,h,ht,q)
   for lam in LAMS:
    m=c.train(z,y,tr,lam,20261102+f,MODELS[name][0]);row=dict(model=name,fold=f,lam=lam,**c.metric(y[va],(c.normalized(z[0,va],m)@m['mapped_weights']).argmax(1)));rows.append(row);(out/'cv_trials.json').write_text(json.dumps(rows,indent=2));print('CV',name,f,lam,row['accuracy'],flush=True)
  candidates=[dict(lam=lam,f1=float(np.mean([r['macro_f1'] for r in rows if r['model']==name and r['lam']==lam])),acc=float(np.mean([r['accuracy'] for r in rows if r['model']==name and r['lam']==lam]))) for lam in LAMS];winner=max(candidates,key=lambda a:(a['f1'],a['acc'],-a['lam']));assert winner['lam']==ref[MODELS[name][0]]['selected_lambda'];selected[name]=winner;(out/'cv_selection.json').write_text(json.dumps(selected,indent=2))
 return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['all', 'verify', 'train', 'cv'])
    parser.add_argument('--models', nargs='+', choices=list(MODELS), default=list(MODELS))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--no-variability', action='store_true')
    args = parser.parse_args()
    if args.command == 'all' and (args.no_variability or args.models != list(MODELS)):
        parser.error('all requires the six models and variability evaluation')
    out = args.output or ROOT / 'outputs' / args.command
    out.mkdir(parents=True, exist_ok=True)
    success = out / 'SUCCESS.json'
    if success.exists():
        success.unlink()
    if args.command == 'cv':
        cross_validate(args.models, out)
    else:
        models = train(args.models, out) if args.command == 'train' else ROOT / 'models'
        evaluate(args.models, models, out, not args.no_variability)
        if args.command == 'all':
            from make_figures import generate
            generate(out / 'results.json', out)
    success.write_text(json.dumps(dict(command=args.command, models=args.models,
                                      numpy=np.__version__, python=sys.version), indent=2))
    print('SUCCESS', out, flush=True)


if __name__ == '__main__':
    main()
