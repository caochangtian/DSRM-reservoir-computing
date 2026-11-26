"""Regenerate numerical application panels as editable SVG and a metrics CSV."""
from pathlib import Path
import argparse,json,html,csv
import numpy as np
ROOT=Path(__file__).resolve().parent

def text(x,y,s,size=14,color='#222',anchor='middle'):
 return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="Arial" font-size="{size}" fill="{color}">{html.escape(str(s))}</text>'
def svg(body,w=640,h=400):return f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}"><rect width="100%" height="100%" fill="white"/>'+''.join(body)+'</svg>'
def main():
 p=argparse.ArgumentParser();p.add_argument('--results',type=Path,default=ROOT/'verification/checkpoints/results.json');p.add_argument('--output',type=Path,default=ROOT/'verification/figures');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);r=json.loads(a.results.read_text(encoding='utf8'));resources=json.loads((ROOT/'reference/resources.json').read_text());rows=[]
 for task in ['RPS','HAR']:
  names=[task+'_SLP',task+'_without_reservoir',task+'_RC'];labels=['SLP','without reservoir','RC'];b=[text(320,25,task+' accuracy (%)',18)];d=[text(320,25,task+' active-device count',18)];maxdev=max(resources[n]['total'] for n in names)*1.15
  for tick in range(0,101,20):
   y=330-2.8*tick;b.extend([f'<path d="M60 {y}H610" stroke="#ddd"/>',text(50,y+5,tick,12,anchor='end')])
  for i,(n,label) in enumerate(zip(names,labels)):
   z=r[n];base=z['without_variability'];v=z.get('with_variability');cx=150+180*i
   for offset,value,error,color in [(-25,base['mean'],base['sd'],'#68afd0'),(25,v['mean'] if v else base['mean'],0,'#eb6046')]:
    x=cx+offset;y=330-2.8*value;b.extend([f'<rect x="{x-20}" y="{y}" width="40" height="{330-y}" fill="{color}"/>',text(x,y-8,f'{value:.2f}%',11)])
    if error:b.append(f'<path d="M{x} {y-2.8*error}V{y+2.8*error}M{x-7} {y-2.8*error}H{x+7}M{x-7} {y+2.8*error}H{x+7}" stroke="#222" fill="none"/>')
   b.append(text(cx,355,label,13));res=resources[n];hp=280*res['PR']/maxdev;hn=280*res['NVM']/maxdev;d.extend([f'<rect x="{cx-35}" y="{330-hn}" width="70" height="{hn}" fill="#397db7"/><rect x="{cx-35}" y="{330-hn-hp}" width="70" height="{hp}" fill="#eb6046"/>',text(cx,320-hn-hp,res['total'],13),text(cx,355,label,13)]);rows.append({'model':n,'without_variability_mean':base['mean'],'training_seed_sd':base['sd'],'with_variability_mean':v['mean'] if v else '',**res})
  b += [text(145,387,'Blue: without variability',12),text(445,387,'Red: with variability',12)];d += [text(320,387,'Red: PR cells; blue: NVM cells',12)];(a.output/(task+'_accuracy.svg')).write_text(svg(b),encoding='utf8');(a.output/(task+'_devices.svg')).write_text(svg(d),encoding='utf8')
  n=task+'_RC';cms=np.asarray([x['confusion'] for x in r[n]['without_variability']['per_seed']],float);cm=(cms/cms.sum(-1,keepdims=True)).mean(0)*100;size=len(cm);cell=270/size;items=[text(220,25,task+' RC confusion matrix (%)',17)]
  for i in range(size):
   for j in range(size):
    val=cm[i,j];alpha=val/100*.83;col=tuple(round(255+(c-255)*alpha) for c in (235,96,70));color='#%02x%02x%02x'%col;items.extend([f'<rect x="{90+j*cell}" y="{50+i*cell}" width="{cell}" height="{cell}" fill="{color}" stroke="white"/>',text(90+(j+.5)*cell,50+(i+.5)*cell+5,f'{val:.1f}',12)])
  for i in range(size):items.extend([text(90+(i+.5)*cell,340,i,13),text(75,50+(i+.5)*cell+5,i,13)])
  items.append(text(225,370,'Predicted class',14));(a.output/(task+'_confusion.svg')).write_text(svg(items,440,400),encoding='utf8')
 with (a.output/'metrics.csv').open('w',newline='',encoding='utf8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print('Wrote six SVG panels and metrics.csv')
if __name__=='__main__':main()
