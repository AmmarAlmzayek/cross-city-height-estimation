"""CPU-only metadata audit: DFC2023 spatial split feasibility (no model labels read)."""
from pathlib import Path
import json, hashlib
import pandas as pd
import numpy as np
from shapely.geometry import box
from shapely.ops import unary_union

BASE=Path('/mnt/data')
CSV=BASE/'per_image_quality.csv'
OUT=BASE/'phaseA_spatial_feasibility_v1'
OUT.mkdir(exist_ok=True)
p=pd.read_csv(CSV)
BUFFER=512.0

plans=[
 dict(city='Berlin',case='source',axis='x',direction='high',cut=395132.0,adapt_role='source_train',test_role='source_val'),
 dict(city='Copenhagen',case='development',axis='y',direction='low',cut=6173339.5,adapt_role='dev_adapt',test_role='dev_eval'),
 dict(city='NewYork',case='final_target',axis='x',direction='low',cut=584808.0,adapt_role='final_adapt',test_role='final_test'),
 dict(city='SanDiego',case='final_target',axis='y',direction='low',cut=3620305.5,adapt_role='final_adapt',test_role='final_test'),
]

def area_coverage(g):
    if not len(g):return (0.,0.)
    tiles=[box(row.bounds_xmin,row.bounds_ymin,row.bounds_xmax,row.bounds_ymax) for row in g.itertuples()]
    area=unary_union(tiles).area/1e6
    nominal=sum(z.area for z in tiles)/1e6
    return (float(area),float(nominal/area) if area else 0.)

def greedy_max_disjoint(g,seed=154):
    """Heuristic only: lower bound on maximum disjoint image count."""
    d=g[['bounds_xmin','bounds_ymin','bounds_xmax','bounds_ymax']].to_numpy()
    rnd=np.random.default_rng(seed)
    best=0
    for j in range(200):
      order=rnd.permutation(len(d))
      kept=[]
      for i in order:
        r=d[i]
        if all((r[2] <= d[k,0] or r[0] >= d[k,2] or r[3] <= d[k,1] or r[1] >= d[k,3]) for k in kept):
            kept.append(i)
      best=max(best,len(kept))
    return best

records=[]; selected=[]
for spec in plans:
 g=p.loc[p.city.eq(spec['city'])].copy()
 mn=g[f'bounds_{spec["axis"]}min']
 mx=g[f'bounds_{spec["axis"]}max']
 low=mx<=spec['cut']-BUFFER/2
 high=mn>=spec['cut']+BUFFER/2
 aa,tt=(low,high) if spec['direction']=='low' else (high,low)
 assert not (aa&tt).any()
 roles=np.select([aa,tt],[spec['adapt_role'],spec['test_role']],default='buffer_excluded')
 g['provisional_role']=roles
 g['group_id']=spec['city']
 g['selection_buffer_m']=BUFFER
 g['cut_axis']=spec['axis']
 g['cut_coordinate']=spec['cut']
 for role,ss in g.groupby('provisional_role'):
   ar,dup=area_coverage(ss)
   rec=dict(city=spec['city'],case=spec['case'],role=role,n_images=len(ss),area_union_km2=round(ar,4),image_to_unique_area_ratio=round(dup,3),greedy_disjoint_lower_bound=greedy_max_disjoint(ss) if role!='buffer_excluded' else 0,
     positive_footprint_pixels=int(ss.positive_height_in_footprint.sum()),zero_footprint_pct=round(ss.zero_height_in_footprint.sum()/ss.footprint_pixels.sum()*100,2) if ss.footprint_pixels.sum()>0 else None, sensor_counts=ss.sensor.value_counts().to_dict())
   records.append(rec)
 keep_cols=['file_name','city','sensor','name_lat','name_lon','crs','bounds_xmin','bounds_ymin','bounds_xmax','bounds_ymax','provisional_role','selection_buffer_m','cut_axis','cut_coordinate']
 selected.append(g[keep_cols])
assert len(selected)==4
manifest=pd.concat(selected,ignore_index=True)
manifest.to_csv(OUT/'provisional_spatial_roles.csv',index=False)
with open(OUT/'spatial_groups_summary.json','w') as f: json.dump(dict(buffer_m=BUFFER,plans=plans,groups=records,method='projected rectangle edge separation along x or y; overlap within each group allowed; proposed geometry only, not official train/test split',source_inventory='per_image_quality.csv; full DFC2023 QC from 2026-11-23',source_csv_sha256=hashlib.sha256(CSV.read_bytes()).hexdigest()),f,indent=2)

q=pd.DataFrame(records)
q['sensor_counts']=q.sensor_counts.map(str)
q.to_csv(OUT/'spatial_groups_summary.csv',index=False)
print(q[['city','role','n_images','area_union_km2','image_to_unique_area_ratio','greedy_disjoint_lower_bound','zero_footprint_pct']].to_string(index=False))
