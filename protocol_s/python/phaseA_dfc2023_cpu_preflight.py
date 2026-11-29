"""DFC2023 Phase A read-only archive audit; Google Colab CPU. No model code/GPU.
Inspect ZIP central directory, read a bounded sample of image/label/JSON members,
and write only small reports/previews to the Phase A audit folder.
"""
from pathlib import Path
from collections import Counter, defaultdict
from io import BytesIO
from datetime import datetime, timezone
import csv
import gzip
import hashlib
import json
import re
import traceback
import zipfile

import numpy as np
from PIL import Image

PROJECT = Path('/content/drive/MyDrive/Advanced CV - Building Height Estimation')
DATA_DIR = PROJECT / 'datasets' / 'DFC2023'
AUDIT_DIR = PROJECT / 'experiments' / 'PhaseA_Dataset_Feasibility_v1'
ARCHIVE = DATA_DIR / 'track2.zip'

# Bounded exploratory sample; do NOT decompress full dataset or run test inference.
MAX_SAMPLES_PER_ROLE = 8
MAX_IMAGE_MEMBER_BYTES = 48 * 1024**2
MAX_JSON_MEMBER_BYTES = 80 * 1024**2
MAX_PREVIEW_PER_ROLE = 3
PIXEL_SAMPLE_EDGE = 160
IMG_EXT = {'.tif', '.tiff', '.jpg', '.jpeg', '.png', '.bmp', '.jp2'}


def role(name):
    n = name.lower().replace('\\', '/')
    parts = re.split(r'[/_.\\-]+', n)
    p = set(parts)
    if p & {'sar', 'radar'}:
        return 'sar'
    if p & {'height', 'dsm', 'ndsm', 'agl', 'elevation'}:
        return 'height'
    if p & {'rgb', 'optical', 'ortho', 'orthoimage'}:
        return 'rgb'
    if p & {'mask', 'cls', 'semantic', 'segmentation', 'labels', 'label'}:
        return 'mask'
    return 'other_image'


def even_sample(xs, n):
    xs = sorted(xs, key=lambda x: x.filename)
    if len(xs) <= n:
        return xs
    if n == 1:
        return [xs[len(xs)//2]]
    return [xs[round(i*(len(xs)-1)/(n-1))] for i in range(n)]


def pairing_key(s):
    stem = Path(s).stem.lower()
    # Tentative only; never use these automatically as verified pairing identifiers.
    stem = re.sub(r'(?i)(rgb|optical|height|ndsm|dsm|agl|mask|cls|image|label)', '', stem)
    return re.sub('[^a-z0-9]+','',stem)


def finite_stats(a, nodata=None):
    a = np.asarray(a)
    if a.ndim == 3:
        a = a[0]
    a = a.ravel()
    if a.size > 500000:
        a = a[::max(1, a.size//500000)]
    if not np.issubdtype(a.dtype, np.number):
        return {'note':'non-numeric array'}
    a = a.astype('float64', copy=False)
    valid = np.isfinite(a)
    if nodata is not None and np.isfinite(float(nodata)):
        valid &= a != float(nodata)
    v = a[valid]
    if not v.size:
        return {'sample_pixels':int(a.size),'valid_pixels':0}
    out = {'sample_pixels':int(a.size), 'valid_pixels':int(v.size),
           'min':float(v.min()),'max':float(v.max()),
           'p05':float(np.percentile(v,5)),'p50':float(np.percentile(v,50)),
           'p95':float(np.percentile(v,95)), 'p99':float(np.percentile(v,99)),
           'zero_fraction':float(np.mean(v==0)), 'positive_fraction':float(np.mean(v>0)),
           'negative_fraction':float(np.mean(v<0))}
    if np.all(v == v.astype(np.int64)):
        uniques,counts=np.unique(v,return_counts=True)
        if len(uniques)<=25:
            out['value_counts']={str(float(k)):int(c) for k,c in zip(uniques,counts)}
    return out


def sample_image(zipf, info, role_name, idx, outdir):
    item={'member':info.filename,'role_guess':role_name,'compressed_bytes':int(info.compress_size),
          'uncompressed_bytes':int(info.file_size)}
    if info.file_size > MAX_IMAGE_MEMBER_BYTES:
        item['skipped']='individual image exceeds 48 MiB sample limit'
        return item
    try:
        b=zipf.read(info)
    except Exception as e:
        item['read_error']=str(e)
        return item
    item['sha256_of_sample_member']=hashlib.sha256(b).hexdigest()
    # Rasterio gives spatial metadata where available without extracting the TIFF.
    try:
        import rasterio
        from rasterio.io import MemoryFile
        from rasterio.enums import Resampling
        with MemoryFile(b) as mem:
            with mem.open() as ds:
                item.update({'decoder':'rasterio','shape':[ds.height, ds.width],
                             'bands':int(ds.count),'dtype':list(ds.dtypes),
                             'crs':str(ds.crs) if ds.crs else None,
                             'bounds':list(ds.bounds) if ds.crs else None,
                             'nodata':ds.nodata,
                             'transform_6':list(ds.transform)[:6],
                             'scales':list(ds.scales),'offsets':list(ds.offsets)})
                if ds.count >= 3 and role_name=='rgb':
                    arr=ds.read([1,2,3],out_shape=(3,PIXEL_SAMPLE_EDGE,PIXEL_SAMPLE_EDGE),resampling=Resampling.nearest)
                else:
                    arr=ds.read(1,out_shape=(PIXEL_SAMPLE_EDGE,PIXEL_SAMPLE_EDGE),resampling=Resampling.nearest)
                if role_name in {'height','mask'}:
                    item['pixel_stats_sampled']=finite_stats(arr,ds.nodata)
                if idx < MAX_PREVIEW_PER_ROLE:
                    preview=(np.moveaxis(arr,0,-1) if arr.ndim==3 else arr)
                    if preview.ndim==2:
                        preview=np.asarray(preview,dtype=float)
                        valid=np.isfinite(preview)
                        if valid.any():
                            lo,hi=np.percentile(preview[valid],[2,98])
                            preview=np.clip((preview-lo)/max(hi-lo,1e-7)*255,0,255)
                        preview=np.nan_to_num(preview).astype('uint8')
                    elif preview.dtype!=np.uint8:
                        p=np.asarray(preview,dtype=float)
                        if p.max()<=1.5:
                            p*=255
                        elif p.max()>255:
                            p=p/max(p.max(),1)*255
                        preview=np.clip(p,0,255).astype('uint8')
                    im=Image.fromarray(preview)
                    fn=f'sample_{role_name}_{idx+1}.png'
                    im.save(outdir/fn)
                    item['preview_file']=fn
        return item
    except Exception as e:
        item['rasterio_issue']=str(e)[:350]
    try:
        with Image.open(BytesIO(b)) as im:
            item.update({'decoder':'PIL','shape':[im.height, im.width], 'mode':im.mode})
            im.thumbnail((PIXEL_SAMPLE_EDGE, PIXEL_SAMPLE_EDGE))
            a=np.array(im)
            if role_name in {'height','mask'}:
                item['pixel_stats_sampled']=finite_stats(a)
            if idx<MAX_PREVIEW_PER_ROLE:
                if a.ndim ==2:
                    vv=a.astype('float64')
                    vv=(vv-vv.min())/max(vv.max()-vv.min(),1e-7)*255
                    a=vv.astype('uint8')
                elif a.dtype!=np.uint8:
                    a=(a.astype('float64')/max(float(a.max()),1)*255).astype('uint8')
                fn=f'sample_{role_name}_{idx+1}.png'
                Image.fromarray(a).save(outdir/fn)
                item['preview_file']=fn
    except Exception as e:
        item['PIL_issue']=str(e)[:350]
    return item


def sample_json(zipf, info):
    item={'member':info.filename,'bytes':int(info.file_size)}
    if info.file_size > MAX_JSON_MEMBER_BYTES:
        item['skipped']='JSON exceeds 80 MiB sample limit'
        return item
    try:
        ob=json.loads(zipf.read(info))
        if isinstance(ob,dict):
            item['top_level_keys']=list(ob.keys())[:30]
            for k in ['images','annotations','categories','features','cities','scenes']:
                if isinstance(ob.get(k),list):
                    item[f'{k}_count']=len(ob[k])
                    item[f'{k}_examples']=ob[k][:2]
        else:
            item['top_level_type']=type(ob).__name__
            item['top_level_length']=len(ob) if hasattr(ob,'__len__') else None
    except Exception as e:
        item['parse_error']=str(e)[:350]
    return item


def main():
    assert DATA_DIR.is_dir(), f'DFC2023 dataset folder missing: {DATA_DIR}'
    assert ARCHIVE.is_file(), f'DFC2023 archive missing: {ARCHIVE}'
    AUDIT_DIR.mkdir(parents=True,exist_ok=True)
    outdir=AUDIT_DIR/'phaseA_cpu_preflight_v2'
    outdir.mkdir(exist_ok=True)
    print('=== DFC2023 TRACK 2 — CPU ARCHIVE PREFLIGHT ===')
    print('Archive:',ARCHIVE)
    print('Archive bytes:',ARCHIVE.stat().st_size)
    print('CPU ONLY | No torch, GPU, training, inference or test evaluation.')
    report={'archive':str(ARCHIVE),'archive_bytes':ARCHIVE.stat().st_size,
            'run_utc':datetime.now(timezone.utc).isoformat(),
            'method':'ZIP central directory + bounded sample members; NO full archive integrity scan',
            'sample_limit_per_role':MAX_SAMPLES_PER_ROLE,'images':[],'jsons':[]}
    with zipfile.ZipFile(ARCHIVE,'r',allowZip64=True) as z:
        info=[m for m in z.infolist() if not m.is_dir()]
        extensions=Counter(Path(m.filename).suffix.lower() for m in info)
        top=Counter(m.filename.strip('/').split('/')[0] for m in info)
        prefixes2=Counter('/'.join(m.filename.strip('/').split('/')[:2]) for m in info)
        directories=Counter(str(Path(m.filename).parent) for m in info)
        roles=Counter(role(m.filename) for m in info if Path(m.filename).suffix.lower() in IMG_EXT)
        report.update({'member_count':len(info),'total_member_uncompressed_bytes':sum(m.file_size for m in info),
                       'total_member_compressed_bytes':sum(m.compress_size for m in info),
                       'extension_counts':dict(extensions),'top_folders':top.most_common(50),
                       'two_level_groups':prefixes2.most_common(100),
                       'largest_member_directories':directories.most_common(100),
                       'image_role_guesses':dict(roles),
                       'nested_archives':[m.filename for m in info if m.filename.lower().endswith(('.zip','.tar','.tar.gz'))][:50]})
        # Listing lets us inspect thousands of members through the connected Drive account
        # without transferring 4 GB of imagery.
        listing=outdir/'archive_members.csv.gz'
        with gzip.open(listing,'wt',encoding='utf-8',newline='') as g:
            w=csv.writer(g)
            w.writerow(['member','uncompressed_bytes','compressed_bytes','crc32','extension','role_guess'])
            for m in info:
                w.writerow([m.filename,m.file_size,m.compress_size,f'{m.CRC:08x}',Path(m.filename).suffix.lower(),role(m.filename)])
        print(f'ZIP member list: {len(info)} files')
        print('Extensions:',dict(extensions))
        print('Top path groups:',prefixes2.most_common(15))
        print('Image-role guesses:',dict(roles))
        # A tentative basename overlap only; NOT proof images have the same geographic footprint.
        rgb={pairing_key(m.filename) for m in info if role(m.filename)=='rgb' and Path(m.filename).suffix.lower() in IMG_EXT}
        height={pairing_key(m.filename) for m in info if role(m.filename)=='height' and Path(m.filename).suffix.lower() in IMG_EXT}
        report['tentative_rgb_height_stem_overlap']={'rgb_unique_stems':len(rgb),'height_unique_stems':len(height),
                                                     'shared_stems':len(rgb & height),'shared_examples':sorted(rgb&height)[:30],
                                                     'warning':'Token stripping is heuristic; geospatial alignment not confirmed'}
        for typ in ['rgb','height','mask','other_image']:
            c=[m for m in info if role(m.filename)==typ and Path(m.filename).suffix.lower() in IMG_EXT]
            print(f'Sampling {min(len(c),MAX_SAMPLES_PER_ROLE)} candidate {typ} images')
            for i,m in enumerate(even_sample(c,MAX_SAMPLES_PER_ROLE)):
                entry=sample_image(z,m,typ,i,outdir)
                report['images'].append(entry)
                print(' ',typ,m.filename,'shape=',entry.get('shape'),'crs=',entry.get('crs'),'issue=',entry.get('read_error',entry.get('PIL_issue',''))[:70])
        jsons=[m for m in info if m.filename.lower().endswith('.json')]
        # Prioritize metadata/annotation docs where available.
        jsons.sort(key=lambda m:(0 if re.search('annot|meta|train|geo|image|map|building|height',m.filename,re.I) else 1,m.file_size))
        for m in jsons[:5]:
            report['jsons'].append(sample_json(z,m))
        # Also sample small geospatial/tabular mapping metadata.
        textmeta=[m for m in info if Path(m.filename).suffix.lower() in {'.csv','.txt','.geojson','.xml'} and m.file_size<=2*1024**2]
        report['small_metadata_samples']=[]
        for m in even_sample(textmeta,5):
            try:
                raw=z.read(m)
                report['small_metadata_samples'].append({'member':m.filename,'bytes':m.file_size,'text_head':raw[:4000].decode('utf-8','replace')})
            except Exception as e:
                report['small_metadata_samples'].append({'member':m.filename,'error':str(e)})
    report['assessment']='ARCHIVE INVENTORY COMPLETE; city mapping and label quality remain provisional until verified'
    out=outdir/'archive_preflight_summary.json'
    out.write_text(json.dumps(report,indent=2,ensure_ascii=False,default=str))
    print('\nSaved summary:',out)
    print('Saved member index:',listing)
    print('Sample previews:',sorted(p.name for p in outdir.glob('sample_*.png')))
    print('No source ZIP or trained models modified.')
    return report

if __name__=='__main__':
    main()
