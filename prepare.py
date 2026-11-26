"""Rebuild prepared arrays from the official archives; verify against bundled inputs."""
from pathlib import Path
import argparse,json,zipfile,io,urllib.request,hashlib
import numpy as np
from PIL import Image
from src.preprocessing import aligned,transformed,crop_aspect
ROOT=Path(__file__).resolve().parent
URLS={'rps.zip':'https://storage.googleapis.com/download.tensorflow.org/data/rps.zip','rps-test-set.zip':'https://storage.googleapis.com/download.tensorflow.org/data/rps-test-set.zip','official_uci_har.zip':'https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip'}

def main():
 p=argparse.ArgumentParser();p.add_argument('--rps-dir',type=Path,default=ROOT/'data/raw');p.add_argument('--har-archive',type=Path,default=ROOT/'data/raw/official_uci_har.zip');p.add_argument('--output-dir',type=Path,default=ROOT/'verification/prepared_from_raw');p.add_argument('--download',action='store_true');a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
 for fn,url in URLS.items():
  target=a.har_archive if fn=='official_uci_har.zip' else a.rps_dir/fn
  if not target.exists():
   if not a.download:raise FileNotFoundError(f'{target}: supply official archive or pass --download')
   target.parent.mkdir(parents=True,exist_ok=True)
   with urllib.request.urlopen(url,timeout=90) as r,target.open('wb') as f:
    while chunk:=r.read(1024*1024):f.write(chunk)
 rows=json.loads((ROOT/'data/manifests/rps_images.json').read_text(encoding='utf8'))['images'];banks=np.empty((5,len(rows),36,24),np.uint8);zs={s:zipfile.ZipFile(a.rps_dir/fn) for s,fn in [('train','rps.zip'),('holdout','rps-test-set.zip')]}
 for i,row in enumerate(rows):
  image=Image.open(io.BytesIO(zs[row['partition']].read(row['source']))).convert('L');base=crop_aspect(aligned(image)[0],36,24)[0];rng=np.random.default_rng(730000+i);params=[(rng.uniform(-12,12),rng.uniform(.9,1.1),rng.uniform(-.05,.05),rng.uniform(-.05,.05)) for _ in range(4)];views=[base]+([transformed(base,p) for p in params] if row['partition']=='train' else [base]*4)
  for j,img in enumerate(views):banks[j,i]=(1-np.asarray(img.resize((24,36),Image.Resampling.LANCZOS),dtype=np.float32)/255>.15).astype(np.uint8)
  if i%500==0:print('RPS preprocessing',i,len(rows),flush=True)
 for z in zs.values():z.close()
 np.testing.assert_array_equal(banks,np.load(ROOT/'data/prepared/aligned_aug_36x24.npy',mmap_mode='r'));np.save(a.output_dir/'aligned_aug_36x24.npy',banks);lab={'training':np.array([r['partition']=='train' for r in rows]),'y':np.array([r['label'] for r in rows])};old=np.load(ROOT/'data/prepared/LABELS.npz')
 for k,v in lab.items():np.testing.assert_array_equal(v,old[k])
 np.savez(a.output_dir/'LABELS.npz',**lab)
 z=zipfile.ZipFile(a.har_archive);names=z.namelist()
 if not any(n.endswith('subject_train.txt') for n in names):
  zz=next(n for n in names if n.endswith('.zip'));z=zipfile.ZipFile(io.BytesIO(z.read(zz)));names=z.namelist()
 channels=['total_acc_x','total_acc_y','total_acc_z','body_gyro_x','body_gyro_y','body_gyro_z']
 for split,file in [('train','har_development.npz'),('test','har_heldout_test.npz')]:
  locate=lambda suffix:next(n for n in names if n.endswith(suffix));read=lambda suffix,dtype=float:np.loadtxt(io.BytesIO(z.read(locate(suffix))),dtype=dtype)
  x=np.stack([read(f'{split}/Inertial Signals/{c}_{split}.txt') for c in channels],axis=-1);y=read(f'{split}/y_{split}.txt',int)-1;subject=read(f'{split}/subject_{split}.txt',int);old=np.load(ROOT/'data/prepared'/file)
  for k,v in [('x',x),('y',y),('subject',subject)]:np.testing.assert_array_equal(v,old[k])
  np.savez_compressed(a.output_dir/file,x=x,y=y,subject=subject)
 report={'RPS_binary_inputs':'exact_match','RPS_labels_and_partitions':'exact_match','HAR_raw_signals_labels_subjects':'exact_match','archives':{str(p.name):hashlib.sha256(p.read_bytes()).hexdigest() for p in [a.rps_dir/'rps.zip',a.rps_dir/'rps-test-set.zip',a.har_archive]}}
 (a.output_dir/'SUCCESS.json').write_text(json.dumps(report,indent=2));print('Raw archive preprocessing reproduced exactly',flush=True)
if __name__=='__main__':main()
