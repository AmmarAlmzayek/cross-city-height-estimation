"""DFC2023 Phase A targeted RGB, DSM, COCO mask review (CPU only).

Reads only 2 source+target training samples per city. Does not train a model,
read competition test images, or alter the original data ZIP.
"""
from pathlib import Path
from collections import defaultdict
from io import BytesIO
import json, math, shutil, zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import rasterio
from rasterio.io import MemoryFile
from rasterio.features import rasterize

ROOT = Path('/content/drive/MyDrive/Advanced CV - Building Height Estimation')
AUDIT = ROOT / 'experiments' / 'PhaseA_Dataset_Feasibility_v1'
SOURCE = AUDIT / 'phaseA_full_label_qc_v1' / 'per_image_quality.csv'
OUTER = ROOT / 'datasets' / 'DFC2023' / 'track2.zip'
OUTPUT = AUDIT / 'phaseA_visual_qc_v1'
LOCAL_NESTED = Path('/content/phaseA_dfc2023_train_for_qc.zip')
CITIES = ['Berlin', 'Copenhagen', 'NewYork', 'SanDiego', 'Brasilia', 'Sydney']


def footprint_mask(annotations, shape):
    shapes = []
    bad = 0
    for ann in annotations:
        seg = ann.get('segmentation')
        if not isinstance(seg, list):
            bad += 1
            continue
        for poly in seg:
            if not isinstance(poly, list) or len(poly) < 6 or len(poly)%2:
                bad += 1
                continue
            try:
                xy = [(float(a),float(b)) for a,b in zip(poly[::2],poly[1::2])]
                if not all(math.isfinite(a) and math.isfinite(b) for a,b in xy):
                    bad+=1;continue
                shapes.append(({'type':'Polygon','coordinates':[xy]},1))
            except Exception:bad+=1
    if not shapes:
        return np.zeros(shape,dtype=bool),bad
    return rasterize(shapes,out_shape=shape,fill=0,all_touched=False,dtype='uint8').astype(bool),bad


def select_samples(df):
    picks=[]
    for city in CITIES:
        q=df[(df.city==city)&(df.footprint_pixels>0)].copy()
        assert len(q)>1,'No valid samples for '+city
        q['zero_frac']=q.zero_height_in_footprint/q.footprint_pixels
        median=float(q.zero_frac.median())
        rep=q.iloc[(q.zero_frac-median).abs().argsort(kind='stable').iloc[0]]
        q=q[q.file_name!=rep.file_name]
        high=q.sort_values(['zero_frac','file_name'],ascending=[False,True]).iloc[0]
        picks.append((city,'representative',rep.file_name))
        picks.append((city,'high-zero-height',high.file_name))
    return picks


def draw_tile(rgb,h,mask,filename,category,city,outfile):
    rgb=np.moveaxis(rgb,0,-1).astype('uint8')
    hm=np.isfinite(h)&(h>0)&mask
    zero=mask & np.isfinite(h) & (h==0)
    fig,axs=plt.subplots(1,4,figsize=(15.5,4.4),constrained_layout=True)
    for ax in axs:ax.set_axis_off()
    axs[0].imshow(rgb);axs[0].set_title('Optical RGB')
    im=axs[1].imshow(np.clip(h,0,60),vmin=0,vmax=60,cmap='viridis')
    axs[1].set_title('nDSM height (0–60 m)')
    fig.colorbar(im,ax=axs[1],fraction=.038,pad=.01)
    axs[2].imshow(rgb)
    axs[2].contour(mask.astype(float),levels=[.5],colors=['#EAD744'],linewidths=.9)
    axs[2].set_title('COCO building footprint')
    axs[3].imshow(rgb)
    overlay=np.zeros((*mask.shape,4),dtype=float)
    overlay[zero]=[1.,0.05,0.05,0.75]
    axs[3].imshow(overlay)
    axs[3].set_title('Red = zero nDSM within footprint')
    valid=mask & np.isfinite(h)
    frac=float(zero.sum()/max(1,valid.sum()))
    fig.suptitle(f'{city} — {category}  |  {filename}  |  zero-in-footprint={frac:.1%}',fontsize=10)
    fig.savefig(outfile,dpi=115,bbox_inches='tight');plt.close(fig)
    return {'city':city,'category':category,'filename':filename,'zero_fraction':frac,
            'max_positive_building_m':float(h[hm].max()) if hm.any() else None,
            'preview':outfile.name}


def main():
    assert SOURCE.is_file() and OUTER.is_file(),'Cannot find original Drive input files'
    OUTPUT.mkdir(parents=True,exist_ok=True)
    image_stats=pd.read_csv(SOURCE)
    picks=select_samples(image_stats)
    print('=== PHASE A — RGB/nDSM/COCO VISUAL QC, CPU ONLY ===')
    print('Selected:',len(picks),'training samples from',len(CITIES),'cities')
    with zipfile.ZipFile(OUTER) as outer:
        coco=json.loads(outer.read('track2/buildings_only_train.json'))
        anns=defaultdict(list)
        for a in coco['annotations']:anns[a['image_id']].append(a)
        file_to_id={a['file_name']:a['id'] for a in coco['images']}
        nested=outer.getinfo('track2/train.zip')
        created=False
        if not LOCAL_NESTED.is_file() or LOCAL_NESTED.stat().st_size!=nested.file_size:
            free=shutil.disk_usage('/content').free
            assert free > nested.file_size+500_000_000,'Need more Colab local disk to stage nested train.zip'
            temp=LOCAL_NESTED.with_suffix('.partial')
            with outer.open(nested) as f, temp.open('wb') as target:
                shutil.copyfileobj(f,target,length=8*1024*1024)
            assert temp.stat().st_size==nested.file_size
            temp.replace(LOCAL_NESTED)
            created=True
        try:
            with zipfile.ZipFile(LOCAL_NESTED) as z:
                rows=[]
                for idx,(city,category,filename) in enumerate(picks,1):
                    with MemoryFile(z.read('rgb/'+filename)) as m1, MemoryFile(z.read('dsm/'+filename)) as m2:
                        with m1.open() as ds1, m2.open() as ds2:
                            rgb=ds1.read();h=ds2.read(1)
                            assert rgb.shape[1:]==h.shape
                    mask,bad=footprint_mask(anns[file_to_id[filename]],h.shape)
                    assert bad<1000
                    out=OUTPUT/f'{city}_{category}.png'
                    result=draw_tile(rgb,h,mask,filename,category,city,out)
                    result['skipped_polygon_components']=bad
                    rows.append(result)
                    print(f'[{idx}/{len(picks)}] {city:<12} {category:<18} zero={result["zero_fraction"]:.1%}')
                (OUTPUT/'visual_qc_index.json').write_text(json.dumps(rows,indent=2))
        finally:
            if created and LOCAL_NESTED.exists():LOCAL_NESTED.unlink()
    print('\nPREVIEWS SAVED:',OUTPUT)
    print('No source ZIP modified; no training, inference or competition test access.')

if __name__=='__main__':main()
