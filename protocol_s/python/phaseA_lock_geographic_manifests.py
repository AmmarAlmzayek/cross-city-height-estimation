"""Freeze DFC2023 Phase A geographic roles and label-budget selections.
Reads saved CPU quality-control metadata only. Does not read raw RGB/DSM or train/evaluate.
"""
from pathlib import Path
import pandas as pd
import numpy as np
from shapely.geometry import box
from shapely.ops import unary_union
import hashlib, json, csv, math

PROJECT = Path(__file__).resolve().parent
QC = PROJECT / 'per_image_quality.csv'
ROLES = PROJECT / 'phaseA_spatial_feasibility_v1' / 'provisional_spatial_roles.csv'
OUT = PROJECT / 'phaseA_locked_geo_v1'
OUT.mkdir(exist_ok=True)
(OUT/'shot_manifests').mkdir(exist_ok=True)
SEEDS = [154,271,389,523,701]
BUDGETS = [1,5,10,25]
CITY_ROLES = {'Berlin':('source_train','source_val'), 'Copenhagen':('dev_adapt','dev_eval'), 'NewYork':('final_adapt','final_test'), 'SanDiego':('final_adapt','final_test')}
ADAPT_CITIES = ['Copenhagen','NewYork','SanDiego']

sha=lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
q=pd.read_csv(QC)
g=pd.read_csv(ROLES)
assert len(g)==998 and len(set(g.file_name))==998
assert set(g.city)==set(CITY_ROLES)
assert set(g.file_name).issubset(set(q.file_name))
assert g.sensor.eq('SV').all()
assert g.selection_buffer_m.eq(512.0).all()

# Merge all QC fields necessary for role metadata, preserve source file names.
p=g.merge(q[['file_name','width','height','gsd_x','gsd_y','coco_instances','footprint_pixels','positive_height_in_footprint','zero_height_in_footprint','skipped_polygons','rgb_dsm_same_shape','rgb_dsm_same_crs','rgb_dsm_same_transform','error']],on='file_name',validate='one_to_one')
assert p['error'].isna().all() or p['error'].fillna('').eq('').all()
assert p[['rgb_dsm_same_shape','rgb_dsm_same_crs','rgb_dsm_same_transform']].all().all()
assert p[['positive_height_in_footprint','footprint_pixels']].gt(0).all().all()
assert p.width.eq(512).all() and p.height.eq(512).all()

# Exact geometry checking of retained subsets, not just cut-value arithmetic.
def min_distance_m(a,b):
    arr_a=a[['bounds_xmin','bounds_ymin','bounds_xmax','bounds_ymax']].to_numpy(float)
    arr_b=b[['bounds_xmin','bounds_ymin','bounds_xmax','bounds_ymax']].to_numpy(float)
    # For two axis-aligned rectangles A and B, max opposing edge gaps, clamped at 0.
    dx=np.maximum(0, np.maximum(arr_a[:,None,0]-arr_b[None,:,2], arr_b[None,:,0]-arr_a[:,None,2]))
    dy=np.maximum(0, np.maximum(arr_a[:,None,1]-arr_b[None,:,3], arr_b[None,:,1]-arr_a[:,None,3]))
    return float(np.hypot(dx,dy).min())

spatial_checks={}
for city,(a_name,b_name) in CITY_ROLES.items():
    a=p[(p.city==city)&(p.provisional_role==a_name)]
    b=p[(p.city==city)&(p.provisional_role==b_name)]
    assert len(a)>0 and len(b)>0
    d=min_distance_m(a,b)
    assert d>=512 - 1e-6, (city,d)
    spatial_checks[city]={"training_or_adaptation_role":a_name,"evaluation_role":b_name,"count_a":len(a),"count_b":len(b),"count_excluded":sum((p.city==city)&(p.provisional_role=='buffer_excluded')),"minimum_edge_separation_m":round(d,4),"crs":str(a.crs.unique()[0])}

# Coverage-driven nested selection with explicit seeded tie-breaks.
def rectangles(rows):
    return [box(r.bounds_xmin,r.bounds_ymin,r.bounds_xmax,r.bounds_ymax) for r in rows.itertuples()]

def coverage_order(rows,seed):
    rows=rows.sort_values('file_name').reset_index(drop=True)
    polys=rectangles(rows)
    rng=np.random.default_rng(seed)
    unseen=list(range(len(rows)))
    # First shot is random; subsequent shots greedily maximize new area.
    first=int(rng.choice(unseen))
    result=[first]
    unseen.remove(first)
    union=polys[first]
    while unseen:
        gains=np.array([polys[i].difference(union).area for i in unseen],float)
        mx=float(gains.max())
        tied=[i for i,a in zip(unseen,gains) if abs(a-mx)<=1e-6]
        pick=int(rng.choice(tied))
        result.append(pick)
        unseen.remove(pick)
        union=union.union(polys[pick])
    return rows,polys,result

selection_summary=[]
manifest_files=[]
for city in ADAPT_CITIES:
    rows=p[(p.city==city)&(p.provisional_role.isin(['dev_adapt','final_adapt']))]
    assert len(rows)>=max(BUDGETS)
    for seed in SEEDS:
        sorted_rows,polys,ordering=coverage_order(rows,seed)
        full_order=[sorted_rows.iloc[i].file_name for i in ordering]
        seen=set()
        assert len(set(full_order))==len(rows)
        for budget in BUDGETS:
            chosen=ordering[:budget]
            names=full_order[:budget]
            assert len(names)==budget and set(names).issubset(set(rows.file_name))
            unique_area=float(unary_union([polys[i] for i in chosen]).area/1e6)
            nominal_area=sum(polys[i].area for i in chosen)/1e6
            nonoverlap=0
            independent=[]
            for i in chosen:
                if all(not polys[i].intersects(polys[j]) or polys[i].intersection(polys[j]).area==0 for j in independent):
                    independent.append(i)
            nonoverlap=len(independent)
            d={
                'dataset':'DFC2023 Track2 labeled training collection',
                'selection_type':'spatial_coverage_greedy_nested',
                'source_file':'per_image_quality.csv',
                'city':city,'seed':seed,'budget_patches':budget,
                'filename_order':names,
                'coverage_unique_km2':round(unique_area,6),
                'coverage_nominal_km2':round(nominal_area,6),
                'coverage_redundancy_ratio':round(nominal_area/unique_area,5),
                'greedy_disjoint_selected_count':nonoverlap,
                'selected_footprint_positive_pixels':int(sorted_rows.iloc[chosen].positive_height_in_footprint.sum()),
                'label_use':'Only these training/adaptation patch labels may be used in a few-shot run; never holdout eval labels',
            }
            file=(OUT/'shot_manifests'/f'{city}_seed{seed}_tiles{budget:02d}.json')
            file.write_text(json.dumps(d,indent=2)+'\n')
            manifest_files.append((str(file.relative_to(OUT)),sha(file)))
            selection_summary.append(dict(city=city,seed=seed,budget_patches=budget,unique_coverage_km2=d['coverage_unique_km2'],nominal_coverage_km2=d['coverage_nominal_km2'],area_redundancy_ratio=d['coverage_redundancy_ratio'],disjoint_selected=nonoverlap))

# exact role table selected before training (no data files extracted)
role_out=OUT/'all_city_roles.csv'
p=p.sort_values(['city','provisional_role','file_name']).reset_index(drop=True)
p.to_csv(role_out,index=False)
pd.DataFrame(selection_summary).to_csv(OUT/'shot_coverage_summary.csv',index=False)
manifest_files.sort()
protocol={
 'status':'FROZEN_GEOGRAPHIC_MANIFESTS_v1',
 'audit_scope':'DFC2023 Track2 labeled training collection; labels accessed for quality audit only; no models trained on final target labels',
 'dataset_file':'datasets/DFC2023/track2.zip','outer_archive_bytes':4161902788,
 'source_city':'Berlin', 'adaptation_development_city':'Copenhagen','final_target_cities':['NewYork','SanDiego'],
 'rgb_only_at_inference':True,
 'read_restriction':'Do not inspect final test prediction errors or use final test labels for training, calibration, hyperparameter tuning, checkpoint selection, or architecture choices',
 'geo_buffer_m':512,'geo_roles':spatial_checks,
 'fewshot_seeds':SEEDS,'fewshot_budgets_in_labeled_512px_patches':BUDGETS,
 'shot_selection':'Nested greedy maximum additional geospatial area. Start is seeded-random among adaptation patches; ties broken by seeded RNG. No evaluation labels used.',
 'patch_size_pixels':[512,512],'ground_resolution_m_per_pixel':0.5,
 'height_supervision_primary_mask':'rasterized_COCO_building & isfinite(nDSM) & (nDSM>0)',
 'segmentation_supervision_mask':'rasterized_COCO_building independent of height validity',
 'height_evaluation_primary_mask':'same COCO&positive finite nDSM condition applied to every model; report valid coverage and excluded zeros',
 'avoid_height_clamping':'Do not clamp height at 60m; this is visual-only colorbar; tall buildings substantially exceed 60m',
 'cross_dataset_caveat':'DFC2023 stereo nDSM differs from DFC2019 LiDAR; report results separately and avoid naive absolute MAE ranking across datasets',
 'related_images':'Overlaps within evaluation groups allowed; use unique-geography-area primary evaluation and geographic block bootstrap where possible',
 'final_metric_notes':'raw height MAE/RMSE/bias/height-band; segmentation IoU/F1; RGB-only end-to-end MAE; zero-shot vs few-shot delta; simple source-statistic constant',
 'checksums':{'per_image_quality_csv':sha(QC),'provisional_spatial_roles_csv':sha(ROLES),'all_city_roles_csv':sha(role_out)},
 'shot_manifest_hashes_sha256':hashlib.sha256(json.dumps(manifest_files,sort_keys=True).encode()).hexdigest(),
 'manifest_count':len(manifest_files),
 'limits':'Visual QC only 12 samples/6 cities; labels show missing height inside plausible footprint roofs. Further label sensitivity evaluation required. Sensor held SV across four cities.'
}
(OUT/'geo_protocol_frozen_v1.json').write_text(json.dumps(protocol,indent=2)+'\n')
# run verification from saved metadata including nested and cross-role containment
for file,_ in manifest_files:
    d=json.loads((OUT/file).read_text())
    rowset=set(p[(p.city==d['city']) & (p.provisional_role.isin(['dev_adapt','final_adapt']))].file_name)
    assert set(d['filename_order']).issubset(rowset)
for city in ADAPT_CITIES:
 for seed in SEEDS:
  prev=set()
  for budget in BUDGETS:
   d=json.loads((OUT/'shot_manifests'/f'{city}_seed{seed}_tiles{budget:02d}.json').read_text())
   curr=set(d['filename_order'])
   assert prev.issubset(curr)
   prev=curr

print('GEOGRAPHIC ROLES FROZEN:',len(role_out.read_text().splitlines())-1,'images')
print('SHOTS LOCKED:',len(manifest_files),'nested seeds/budgets/cities')
print('SOURCE/DEVELOPMENT/FINAL: Berlin / Copenhagen / NewYork, SanDiego')
print(json.dumps(spatial_checks,indent=2))
print(pd.DataFrame(selection_summary).groupby(['city','budget_patches']).agg(mean_area_km2=('unique_coverage_km2','mean'),mean_redundancy=('area_redundancy_ratio','mean')).round(3).to_string())
print('PROTOCOL SHA256',sha(OUT/'geo_protocol_frozen_v1.json'))
