"""Phase A / Step 1: read-only DFC2023 file, archive and geo-metadata inventory.
Designed for Colab CPU. No training, pixel predictions, or test-label access.
Set PHASEA_DATA_DIR in Colab before running if needed.
"""
from pathlib import Path
from collections import Counter
import json
import zipfile
import tarfile
import re
from datetime import datetime, timezone

project = Path(globals().get('project_dir', '/content/drive/MyDrive/Advanced CV - Building Height Estimation'))
data_dir = Path(globals().get('PHASEA_DATA_DIR', project / 'datasets' / 'DFC2023'))
out_dir = project / 'experiments' / 'PhaseA_Dataset_Feasibility_v1'
assert project.is_dir(), f'Project folder not found: {project}'
out_dir.mkdir(parents=True, exist_ok=True)

print('=== PHASE A — DFC2023 DATA ACCESS / METADATA AUDIT ===')
print('Project:', project)
print('Dataset directory:', data_dir)
print('GPU required: NO | Training: NO | Inference: NO')

inventory = {'project':str(project), 'dataset_directory':str(data_dir),
             'checked_at_utc':datetime.now(timezone.utc).isoformat(),
             'files':{},'archives':[], 'coco_annotations':[], 'tif_metadata':[],
             'assessment':'DATA NOT YET INSPECTED'}
if not data_dir.is_dir():
    print('\nDATASET_DIRECTORY_NOT_FOUND — place DFC2023 archives here after downloading from IEEE DataPort.')
    print('No city-level split or label quality has been verified.')
else:
    files = [p for p in data_dir.rglob('*') if p.is_file()]
    inventory['files'] = dict(Counter(p.suffix.lower() for p in files))
    print('\nFiles:',len(files),'| Extensions:',inventory['files'])

    for p in files:
        suffix = p.name.lower()
        if suffix.endswith('.zip'):
            try:
                with zipfile.ZipFile(p) as z:
                    names = [n for n in z.namelist() if not n.endswith('/')]
                    entry = {'archive':str(p.relative_to(data_dir)), 'members':len(names),
                             'example_members':names[:20],
                             'member_extensions':dict(Counter(Path(n).suffix.lower() for n in names)),
                             'nested_archives':[n for n in names if n.lower().endswith(('.zip','.tgz','.tar.gz'))][:20]}
                    inventory['archives'].append(entry)
                    print('ZIP',p.name,':',len(names),'entries')
                    print('  Examples:',names[:6])
                    if entry['nested_archives']:
                        print('  Nested archives found:',entry['nested_archives'][:3])
            except Exception as e:
                inventory['archives'].append({'archive':str(p),'error':str(e)})
                print('Cannot inspect ZIP',p.name,':',str(e))
        elif suffix.endswith(('.tar','.tar.gz','.tgz')):
            # Avoid reading huge compressed archives just to enumerate their members.
            inventory['archives'].append({'archive':str(p.relative_to(data_dir)),
                                          'bytes':p.stat().st_size,
                                          'note':'TAR detected; enumeration deferred until access and sizing approved'})
            print('TAR found:',p.name,'(member enumeration deferred)')

    # COCO annotation headers: inspect only locally extracted files, not zip members.
    jsons = [p for p in files if p.suffix.lower()=='.json' and ('annotation' in str(p).lower() or 'building' in p.name.lower())]
    for p in jsons[:8]:
        entry={'file':str(p.relative_to(data_dir)), 'bytes':p.stat().st_size}
        if p.stat().st_size > 120_000_000:
            entry['note']='Large annotation; JSON parse postponed until we have approved the dataset'
        else:
            try:
                obj=json.loads(p.read_text())
                if isinstance(obj, dict) and isinstance(obj.get('images'),list):
                    ims=obj['images']
                    entry.update({'images':len(ims), 'annotations':len(obj.get('annotations',[])),
                                  'image_keys':sorted({k for im in ims[:20] for k in im}),
                                  'examples':ims[:2]})
                    possible=['city','city_name','location','region','longitude','latitude','lat','lon','crs','bbox']
                    entry['city_related_fields_present']=[k for k in possible if any(k in im for im in ims[:20])]
                else:entry['note']='No COCO images[] list'
            except Exception as e: entry['error']=str(e)
        inventory['coco_annotations'].append(entry)
        print('Annotation:',p.name,'| city/geo keys:',entry.get('city_related_fields_present','unverified'))

    tifs=[p for p in files if p.suffix.lower() in ('.tif','.tiff')]
    rgb=[p for p in tifs if 'rgb' in [x.lower() for x in p.parts]]
    height=[p for p in tifs if any(x.lower() in ('height','dsm','ndsm') for x in p.parts)]
    print('\nExtracted TIFFs: RGB =',len(rgb),', height/DSM =',len(height))
    if rgb and height:
        rgb_keys={p.stem for p in rgb}
        ht_keys={p.stem for p in height}
        print('Matching RGB/height basenames:',len(rgb_keys & ht_keys))
        inventory['rgb_height_basename_matches']=len(rgb_keys & ht_keys)
    try:
        import rasterio
        sample=(rgb[:3] or tifs[:3])+(height[:3] or [])
        for p in sample:
            with rasterio.open(p) as ds:
                entry={'file':str(p.relative_to(data_dir)), 'crs':str(ds.crs) if ds.crs else None,
                       'bounds':tuple(ds.bounds) if ds.crs else None,
                       'shape':[ds.height,ds.width], 'bands':ds.count,
                       'dtype':ds.dtypes[0], 'nodata':ds.nodata,
                       'transform':str(ds.transform), 'scale':list(ds.scales)}
                inventory['tif_metadata'].append(entry)
                print('TIFF:',p.name, '| bands:',ds.count,'| CRS:',ds.crs,'| dtype:',ds.dtypes[0])
    except ImportError:
        if tifs: print('Optional: rasterio not installed; TIFF header scan skipped.')
    except Exception as e:
        print('TIFF metadata scan issue:',str(e))

    if not files: inventory['assessment']='EMPTY DATASET DIRECTORY'
    elif not rgb or not height:inventory['assessment']='ARCHIVES/FILES FOUND, BUT RGB-HEIGHT PAIRING NOT YET VERIFIED'
    else:inventory['assessment']='EXTRACTED RGB AND HEIGHT PRESENT; CITY IDENTITY, HEIGHT UNITS AND QUALITY NOT YET VERIFIED'

out=out_dir/'phaseA_dfc2023_inventory.json'
out.write_text(json.dumps(inventory,indent=2,default=str))
print('\nAssessment:',inventory['assessment'])
print('Saved:',out)
print('No data extracted or changed. Do not freeze city splits until city/geo and label audit passes.')
