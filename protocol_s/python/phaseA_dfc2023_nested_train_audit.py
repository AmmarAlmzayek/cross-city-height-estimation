"""DFC2023 Track2: second CPU-only audit of the NESTED train.zip and COCO annotation.
Read-only with respect to source archives; outputs small audit files to Drive.
No GPU, training, model inference, or held-out test access.
"""
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone
from io import BytesIO
import csv, gzip, json, re, shutil, zipfile, os

import numpy as np

PROJECT = Path('/content/drive/MyDrive/Advanced CV - Building Height Estimation')
OUTER = PROJECT / 'datasets' / 'DFC2023' / 'track2.zip'
REPORT_DIR = PROJECT / 'experiments' / 'PhaseA_Dataset_Feasibility_v1' / 'phaseA_nested_train_audit_v1'
INNER_LOCAL = Path('/content/phaseA_dfc2023_train_temp.zip')
ANNOTATION = 'track2/buildings_only_train.json'
NESTED = 'track2/train.zip'
MAX_IMAGE_BYTES = 24 * 1024 * 1024
IMG_EXT = {'.tif', '.tiff', '.png', '.jpg', '.jpeg', '.jp2'}


def atomic_json(obj, file):
    temp = file.with_suffix(file.suffix + '.partial')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    temp.replace(file)


def parse_city(filename):
    """Return (city, latitude, longitude, sensor) if filename encodes coords."""
    p = Path(filename).stem
    parts = p.split('_')
    if len(parts) < 4:
        return ('UNKNOWN', None, None, None)
    try:
        lat, lon = float(parts[-2]), float(parts[-1])
    except (TypeError, ValueError):
        return ('UNKNOWN', None, None, None)
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return ('UNKNOWN', None, None, None)
    city = '_'.join(parts[1:-2]).strip() or 'UNKNOWN'
    return city, lat, lon, parts[0]


def main():
    assert OUTER.is_file(), 'DFC2023 track2.zip not found: ' + str(OUTER)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    print('=== PHASE A — DFC2023 NESTED TRAINING ARCHIVE AUDIT ===')
    print('CPU only. Original archive is read-only. No model training or evaluation.')
    print('Outer ZIP:', OUTER)
    print('Size:', OUTER.stat().st_size)
    report = {'run_utc':datetime.now(timezone.utc).isoformat(),
              'outer_zip':str(OUTER), 'outer_size':OUTER.stat().st_size,
              'method':'Outer COCO JSON + one locally staged inner ZIP + sampled TIFFs'}

    # Stage 1: metadata available immediately without extracting the large inner ZIP.
    with zipfile.ZipFile(OUTER) as z:
        name_set = set(z.namelist())
        assert ANNOTATION in name_set, 'COCO train annotation missing'
        assert NESTED in name_set, 'Nested training archive missing'
        info = z.getinfo(NESTED)
        report['nested_archive'] = {'member':NESTED, 'uncompressed_bytes':info.file_size,
                                    'compressed_bytes':info.compress_size,
                                    'outer_compression_method':int(info.compress_type)}
        print('Nested train.zip:', info.file_size, 'bytes')
        ann = json.loads(z.read(ANNOTATION))

        images = ann.get('images', [])
        annotations = ann.get('annotations', [])
        cat = ann.get('categories', [])
        city_to_imageids = defaultdict(set)
        image_id_to_city = {}
        city_to_coords = defaultdict(set)
        city_to_sensor = defaultdict(Counter)
        examples_by_city = defaultdict(list)
        unknowns = []
        for it in images:
            filename = str(it.get('file_name', ''))
            city, lat, lon, sensor = parse_city(filename)
            city_to_imageids[city].add(it.get('id'))
            image_id_to_city[it.get('id')] = city
            if lat is not None:
                city_to_coords[city].add((round(lat,6),round(lon,6)))
            if sensor:
                city_to_sensor[city][sensor] += 1
            if len(examples_by_city[city]) < 4:
                examples_by_city[city].append(filename)
            if city=='UNKNOWN' and len(unknowns) < 8:
                unknowns.append(filename)
        city_annotation_counts = Counter(image_id_to_city.get(a.get('image_id'), 'UNMAPPED') for a in annotations)
        cities = []
        for city in sorted(city_to_imageids):
            coords=sorted(city_to_coords[city])
            cities.append({'city_name_from_filename':city, 'labeled_rgb_images':len(city_to_imageids[city]),
                           'coco_building_annotations':city_annotation_counts.get(city,0),
                           'unique_lat_lon_pairs':len(coords),
                           'coordinate_bbox_latlon':([min(c[0] for c in coords), min(c[1] for c in coords),
                                                      max(c[0] for c in coords),max(c[1] for c in coords)] if coords else None),
                           'sensors':dict(city_to_sensor[city]),
                           'filenames':examples_by_city[city]})
        report['coco']={'images_count':len(images),'annotations_count':len(annotations),
                        'categories':cat,'cities':cities,
                        'unknown_filename_examples':unknowns,
                        'image_metadata_keys':sorted({k for v in images[:100] for k in v}),
                        'annotation_metadata_keys':sorted({k for v in annotations[:100] for k in v})}
        atomic_json(report,REPORT_DIR/'phaseA_training_city_annotation_summary.json')
        print('\nCITY COUNTS FROM LABELED COCO ANNOTATIONS:')
        for r in cities:
            print(f"  {r['city_name_from_filename']:<22s} {r['labeled_rgb_images']:5d} images, "
                  f"{r['coco_building_annotations']:6d} footprints, "
                  f"{r['unique_lat_lon_pairs']:5d} distinct coordinate pairs")
        print('Unrecognized image names:',len([i for i in images if image_id_to_city.get(i.get('id'))=='UNKNOWN']))

        # Stage 2: stage the nested ZIP on LOCAL ephemeral CPU disk, not Drive.
        free_bytes = shutil.disk_usage(INNER_LOCAL.parent).free
        if not (INNER_LOCAL.is_file() and INNER_LOCAL.stat().st_size == info.file_size):
            if free_bytes < info.file_size + 1 * 1024**3:
                raise OSError('Insufficient /content disk for local nested ZIP copy. '
                              f'Need at least ~{(info.file_size+1024**3)/1e9:.2f} GB free; '
                              f'available {free_bytes/1e9:.2f} GB. City report was saved.')
            partial = INNER_LOCAL.with_suffix('.zip.partial')
            print('\nCopying ONLY train.zip into temporary /content/ disk (CPU, no Drive write).')
            print('The original 4.16 GB ZIP remains untouched.')
            try:
                with z.open(info, 'r') as src, partial.open('wb') as dst:
                    shutil.copyfileobj(src, dst, 8*1024*1024)
                assert partial.stat().st_size == info.file_size
                partial.replace(INNER_LOCAL)
            finally:
                if partial.exists():
                    partial.unlink()
        print('Nested ZIP available on local CPU disk:', INNER_LOCAL.stat().st_size, 'bytes')

    # Stage 3: inspect central directory of training ZIP.
    with zipfile.ZipFile(INNER_LOCAL) as trainzip:
        infos=[x for x in trainzip.infolist() if not x.is_dir()]
        print('\nNested member count:', len(infos))
        def detect_role(fn):
            parts=set(re.split(r'[/\\._-]+',fn.lower()))
            if 'sar' in parts:return 'sar'
            if parts & {'height','dsm','ndsm','agl','elevation'}:return 'height'
            if parts & {'rgb','optical','image','images'}:return 'rgb'
            if parts & {'mask','masks','cls','label','labels'}:return 'mask'
            return 'other'
        counts=Counter(detect_role(i.filename) for i in infos)
        ext_counts=Counter(Path(i.filename).suffix.lower() for i in infos)
        dirs=Counter(str(Path(i.filename).parent) for i in infos)
        records=[]
        with gzip.open(REPORT_DIR/'phaseA_nested_train_members.csv.gz','wt',newline='',encoding='utf-8') as fp:
            w=csv.DictWriter(fp,fieldnames=['name','role','bytes','compressed_bytes'])
            w.writeheader()
            for i in infos:
                r={'name':i.filename,'role':detect_role(i.filename),'bytes':i.file_size,
                   'compressed_bytes':i.compress_size}
                w.writerow(r)
                records.append(r)
        print('Roles:',dict(counts))
        print('Extensions:',dict(ext_counts))
        print('Directory counts:',dirs.most_common(12))
        examples={role:[r['name'] for r in records if r['role']==role][:6] for role in counts}
        report['nested_members']={'count':len(infos),'role_counts':dict(counts),'ext_counts':dict(ext_counts),
                                  'top_dirs':dirs.most_common(30), 'role_name_examples':examples}

        # Compare image stems: exact basename match is more reliable than heuristic tokens.
        role_members = defaultdict(list)
        for i in infos:
            if Path(i.filename).suffix.lower() in IMG_EXT:
                role_members[detect_role(i.filename)].append(i)
        names_by_role={k:set(Path(i.filename).stem for i in v) for k,v in role_members.items()}
        ref_names={Path(str(x.get('file_name',''))).stem for x in images}
        rgb_names=names_by_role.get('rgb',set()); height_names=names_by_role.get('height',set())
        report['pairing']={'coco_image_stems':len(ref_names),'train_rgb_stems':len(rgb_names),
                           'train_height_stems':len(height_names),'rgb_height_exact_intersection':len(rgb_names&height_names),
                           'coco_rgb_exact_intersection':len(ref_names&rgb_names),
                           'coco_height_exact_intersection':len(ref_names&height_names),
                           'rgb_unpaired_examples':sorted(rgb_names-height_names)[:10],
                           'height_unpaired_examples':sorted(height_names-rgb_names)[:10],
                           'coco_unmatched_examples':sorted(ref_names-rgb_names)[:10]}
        print('COCO to RGB exact-stem matches:',report['pairing']['coco_rgb_exact_intersection'],'/',len(ref_names))
        print('RGB to height exact-stem matches:',report['pairing']['rgb_height_exact_intersection'],'/',len(rgb_names))

        # Stage 4: sample image-level stats and georeferencing without full extraction.
        samples=[]
        def sample_even(items, n):
            it=sorted(items,key=lambda x:x.filename)
            if len(it)<=n:return it
            return [it[round(i*(len(it)-1)/(n-1))] for i in range(n)]
        for role in ['rgb','height','mask']:
            arr=role_members.get(role,[])
            for i in sample_even(arr, 6 if role=='height' else 4):
                entry={'member':i.filename,'role':role,'bytes':i.file_size}
                if i.file_size>MAX_IMAGE_BYTES:
                    entry['error']='Skipped large individual image'
                    samples.append(entry);continue
                try:
                    import rasterio
                    from rasterio.io import MemoryFile
                    with MemoryFile(trainzip.read(i)) as mf:
                        with mf.open() as ds:
                            entry.update({'shape':[ds.height,ds.width], 'count':ds.count,
                                          'dtypes':list(ds.dtypes), 'crs':str(ds.crs) if ds.crs else None,
                                          'nodata':ds.nodata, 'transform':list(ds.transform)[:6],
                                          'scales':list(ds.scales), 'offsets':list(ds.offsets)})
                            if role=='height':
                                a=ds.read(1,masked=False).astype('float64')
                                valid=np.isfinite(a)
                                if ds.nodata is not None:valid &= (a!=ds.nodata)
                                vals=a[valid]
                                entry['valid_fraction']=float(valid.mean())
                                entry['zero_fraction_all']=float((a==0).mean())
                                entry['nonpositive_fraction_all']=float((a<=0).mean())
                                if vals.size:
                                    entry['min']=float(vals.min());entry['max']=float(vals.max())
                                    entry['percentiles']={str(q):float(np.percentile(vals,q)) for q in (1,25,50,75,95,99)}
                except Exception as e:
                    entry['error']=str(e)[:400]
                samples.append(entry)
                print(role,'sample:',Path(i.filename).name,'shape:',entry.get('shape'),
                      'dtype:',entry.get('dtypes'),'max:',entry.get('max'), 'error:',entry.get('error'))
        report['tiff_samples']=samples
        report['assessment']={
            'height_labels_present_in_training_zip':bool(counts.get('height',0)),
            'train_rgb_present_in_training_zip':bool(counts.get('rgb',0)),
            'city_names_in_coco_are_filename_derived_not_footprint_verified':True,
            'train_and_test_not_finalized':True,
            'need_followup':'Inspect image-level RGB/height registration, quality by city, and spatial overlap before split selection.'}
        atomic_json(report,REPORT_DIR/'phaseA_nested_train_audit.json')
        print('\n=== PHASE A NESTED TRAIN AUDIT SAVED ===')
        print('City/annotation summary:',REPORT_DIR/'phaseA_training_city_annotation_summary.json')
        print('Nested ZIP summary:',REPORT_DIR/'phaseA_nested_train_audit.json')
        print('Member index:',REPORT_DIR/'phaseA_nested_train_members.csv.gz')
        print('No GPU, training, evaluation, or original ZIP changes.')
    # Remove only the temporary local copy; keep all Drive original files untouched.
    INNER_LOCAL.unlink(missing_ok=True)
    print('Temporary /content/ train.zip copy cleaned up.')

if __name__ == '__main__':
    main()
