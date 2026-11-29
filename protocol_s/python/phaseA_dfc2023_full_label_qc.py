"""DFC2023 Track 2: CPU-only full RGB/height/COCO/georeference quality audit.

Reads the already-uploaded track2.zip, stages only the nested train.zip to /content,
checks each of 1773 paired samples, and saves small summary files to the existing
Phase A Drive folder. No GPU, training, inference, split selection or test access.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
import csv
import json
import math
import os
import shutil
import zipfile

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.io import MemoryFile

ROOT = Path('/content/drive/MyDrive/Advanced CV - Building Height Estimation')
OUTER = ROOT / 'datasets' / 'DFC2023' / 'track2.zip'
OUTDIR = ROOT / 'experiments' / 'PhaseA_Dataset_Feasibility_v1' / 'phaseA_full_label_qc_v1'
LOCAL_ZIP = Path('/content/phaseA_dfc2023_train_for_qc.zip')
TRAIN_ZIP_MEMBER = 'track2/train.zip'
COCO_MEMBER = 'track2/buildings_only_train.json'
PER_IMAGE = OUTDIR / 'per_image_quality.csv'
PROGRESS = OUTDIR / 'progress.csv'


def file_info(file_name):
    stem = Path(file_name).stem
    pieces = stem.split('_')
    if len(pieces) < 4:
        return 'UNKNOWN', 'UNKNOWN', None, None
    try:
        lat, lon = float(pieces[-2]), float(pieces[-1])
    except ValueError:
        return 'UNKNOWN', 'UNKNOWN', None, None
    return '_'.join(pieces[1:-2]), pieces[0], lat, lon


def atomic_json(obj, path):
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def atomic_csv(records, path):
    if not records:
        return
    tmp = path.with_suffix(path.suffix + '.partial')
    cols = list(records[0].keys())
    with tmp.open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, cols)
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)


def get_mask(annotations, shape):
    """Rasterize COCO polygons at the same pixel grid as the nDSM."""
    shapes = []
    skipped = 0
    for a in annotations:
        seg = a.get('segmentation')
        if not isinstance(seg, list):
            skipped += 1  # e.g. RLE, unsupported by this specific QC
            continue
        for poly in seg:
            if not isinstance(poly, (list, tuple)) or len(poly) < 6 or len(poly) % 2:
                skipped += 1
                continue
            xy = list(zip(poly[0::2], poly[1::2]))
            try:
                xy = [(float(x), float(y)) for x, y in xy]
                if not all(math.isfinite(x) and math.isfinite(y) for x, y in xy):
                    skipped += 1
                    continue
                shapes.append(({'type': 'Polygon', 'coordinates': [xy]}, 1))
            except Exception:
                skipped += 1
    if not shapes:
        return np.zeros(shape, dtype=bool), skipped, 0
    mask = rasterize(shapes, out_shape=shape, fill=0, dtype='uint8', all_touched=False)
    return mask.astype(bool), skipped, len(shapes)


def overlap_counts(records):
    """Count image rectangles with real positive-area overlap within each city/CRS."""
    per_city = defaultdict(list)
    for r in records:
        if r.get('crs') and r.get('bounds_xmin') not in ('', None):
            per_city[(r['city'], r['crs'])].append(r)
    counts = Counter()
    for (city, crs), rows in per_city.items():
        # Pairwise rectangles for <= 566 images/city; reports overlap but not full buffer safety.
        for i, a in enumerate(rows):
            ax0, ay0, ax1, ay1 = [float(a[k]) for k in ('bounds_xmin', 'bounds_ymin', 'bounds_xmax', 'bounds_ymax')]
            for b in rows[i + 1:]:
                bx0, by0, bx1, by1 = [float(b[k]) for k in ('bounds_xmin', 'bounds_ymin', 'bounds_xmax', 'bounds_ymax')]
                if max(ax0, bx0) < min(ax1, bx1) - 1e-6 and max(ay0, by0) < min(ay1, by1) - 1e-6:
                    counts[city] += 1
    return counts


def read_pair(zin, file_name, annos):
    city, sensor, lat, lon = file_info(file_name)
    record = dict(file_name=file_name, city=city, sensor=sensor,
                  name_lat=lat, name_lon=lon, coco_instances=len(annos),
                  error='', width='', height='', crs='', gsd_x='', gsd_y='',
                  rgb_dsm_same_shape=False, rgb_dsm_same_crs=False,
                  rgb_dsm_same_transform=False,
                  bounds_xmin='', bounds_ymin='', bounds_xmax='', bounds_ymax='',
                  total_pixels=0, footprint_pixels=0, valid_height_in_footprint=0,
                  positive_height_in_footprint=0, zero_height_in_footprint=0,
                  invalid_height_in_footprint=0, negative_height_in_footprint=0,
                  positive_height_outside_footprint=0, height_gt10_in_footprint=0,
                  height_gt20_in_footprint=0, height_gt40_in_footprint=0,
                  max_height_in_footprint='', mean_positive_height='',
                  skipped_polygons=0, rasterized_polygons=0)
    try:
        rgb_bytes = zin.read('rgb/' + file_name)
        dsm_bytes = zin.read('dsm/' + file_name)
        with MemoryFile(rgb_bytes) as a, MemoryFile(dsm_bytes) as b:
            with a.open() as rgb, b.open() as dsm:
                record['width'] = rgb.width
                record['height'] = rgb.height
                record['total_pixels'] = rgb.width * rgb.height
                record['crs'] = str(rgb.crs) if rgb.crs else ''
                record['gsd_x'] = float(abs(rgb.transform.a))
                record['gsd_y'] = float(abs(rgb.transform.e))
                record['rgb_dsm_same_shape'] = bool((rgb.width, rgb.height) == (dsm.width, dsm.height) and rgb.count == 3 and dsm.count == 1)
                record['rgb_dsm_same_crs'] = bool(rgb.crs == dsm.crs and rgb.crs is not None)
                record['rgb_dsm_same_transform'] = bool(np.allclose(tuple(rgb.transform)[:6], tuple(dsm.transform)[:6], rtol=0, atol=0.01))
                bounds = rgb.bounds
                record.update(bounds_xmin=float(bounds.left), bounds_ymin=float(bounds.bottom),
                              bounds_xmax=float(bounds.right), bounds_ymax=float(bounds.top))
                if rgb.width != dsm.width or rgb.height != dsm.height:
                    record['error'] = 'Mismatched RGB/DSM sizes; masked stats not computed'
                    return record
                v = dsm.read(1)
                valid = np.isfinite(v)
                if dsm.nodata is not None and math.isfinite(float(dsm.nodata)):
                    valid &= v != dsm.nodata
                mask, skipped, polycount = get_mask(annos, (dsm.height, dsm.width))
                record['skipped_polygons'] = skipped
                record['rasterized_polygons'] = polycount
                inside = valid & mask
                positive = inside & (v > 0)
                record['footprint_pixels'] = int(mask.sum())
                record['valid_height_in_footprint'] = int(inside.sum())
                record['positive_height_in_footprint'] = int(positive.sum())
                record['zero_height_in_footprint'] = int(np.count_nonzero(inside & (v == 0)))
                record['invalid_height_in_footprint'] = int(np.count_nonzero(mask & ~valid))
                record['negative_height_in_footprint'] = int(np.count_nonzero(inside & (v < 0)))
                record['positive_height_outside_footprint'] = int(np.count_nonzero(valid & ~mask & (v > 0)))
                record['height_gt10_in_footprint'] = int(np.count_nonzero(positive & (v >= 10)))
                record['height_gt20_in_footprint'] = int(np.count_nonzero(positive & (v >= 20)))
                record['height_gt40_in_footprint'] = int(np.count_nonzero(positive & (v >= 40)))
                if np.any(positive):
                    record['max_height_in_footprint'] = float(v[positive].max())
                    record['mean_positive_height'] = float(v[positive].mean())
    except Exception as e:
        record['error'] = type(e).__name__ + ': ' + str(e)[:200]
    return record


def aggregate(records, city_counts, annotation_count, unmatched):
    numeric = ['total_pixels', 'footprint_pixels', 'valid_height_in_footprint',
               'positive_height_in_footprint', 'zero_height_in_footprint',
               'invalid_height_in_footprint', 'negative_height_in_footprint',
               'positive_height_outside_footprint', 'height_gt10_in_footprint',
               'height_gt20_in_footprint', 'height_gt40_in_footprint',
               'skipped_polygons', 'rasterized_polygons']
    bycity = defaultdict(list)
    for r in records:
        bycity[r['city']].append(r)
    overlaps = overlap_counts(records)
    summ = []
    for city, items in sorted(bycity.items()):
        totals = {k: sum(int(r[k] or 0) for r in items) for k in numeric}
        fp = totals['footprint_pixels']
        positive = totals['positive_height_in_footprint']
        maxhs = [float(r['max_height_in_footprint']) for r in items if r['max_height_in_footprint'] != '']
        stats = dict(city=city, images=len(items), sensors=dict(Counter(r['sensor'] for r in items)),
                     annotation_instances=city_counts.get(city, 0),
                     rgb_dsm_shape_mismatches=sum(not r['rgb_dsm_same_shape'] for r in items),
                     rgb_dsm_crs_mismatches=sum(not r['rgb_dsm_same_crs'] for r in items),
                     rgb_dsm_transform_mismatches=sum(not r['rgb_dsm_same_transform'] for r in items),
                     images_with_errors=sum(bool(r['error']) for r in items),
                     crs_counts=dict(Counter(r['crs'] for r in items)),
                     positive_area_overlapping_image_pairs=overlaps.get(city,0),
                     footprint_zero_height_fraction=(totals['zero_height_in_footprint']/fp if fp else None),
                     footprint_positive_height_fraction=(positive/fp if fp else None),
                     footprint_invalid_height_fraction=(totals['invalid_height_in_footprint']/fp if fp else None),
                     positive_building_height_ge10_fraction=(totals['height_gt10_in_footprint']/positive if positive else None),
                     positive_building_height_ge20_fraction=(totals['height_gt20_in_footprint']/positive if positive else None),
                     positive_building_height_ge40_fraction=(totals['height_gt40_in_footprint']/positive if positive else None),
                     max_observed_positive_height_m=max(maxhs, default=None),
                     **totals)
        summ.append(stats)
    return dict(run_utc=datetime.now(timezone.utc).isoformat(),
                method='All paired RGB/DSM TIFFs, pixel-exact transforms and rasterized COCO footprint polygon QC',
                source_archive=str(OUTER), source_archive_size=OUTER.stat().st_size,
                n_image_records=len(records), coco_annotations=annotation_count,
                missing_training_members=unmatched, cities=summ,
                sum_images_with_error=sum(c['images_with_errors'] for c in summ),
                sum_shape_mismatches=sum(c['rgb_dsm_shape_mismatches'] for c in summ),
                sum_crs_mismatches=sum(c['rgb_dsm_crs_mismatches'] for c in summ),
                sum_transform_mismatches=sum(c['rgb_dsm_transform_mismatches'] for c in summ),
                notes=[
                    'COCO masks rasterized with all_touched=False; polygon pixels need not match reference roofs exactly.',
                    'Zero height inside annotated footprints is a quality flag, not automatically a mislabeled building.',
                    'Positive DSM values outside footprints may include trees, bridges and other non-building objects.',
                    'Georeferencing alignment checks matching grids; they do not prove visual RGB-to-height alignment.',
                    'Overlapping image pairs use same-city projected rectangles; a spatial buffer has not been applied.',
                    'This is a data-quality study, not training, validation, model selection or test evaluation.'
                ])


def main():
    assert OUTER.is_file(), 'DFC2023 archive missing: ' + str(OUTER)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    print('=== PHASE A — DFC2023 FULL LABEL AND GEOREFERENCING QC ===')
    print('CPU only. Will read 1773 paired training samples; no model code and no test access.')
    print('Outer ZIP:', OUTER)
    with zipfile.ZipFile(OUTER, 'r') as outer:
        coco = json.loads(outer.read(COCO_MEMBER))
        annotations_by_id = defaultdict(list)
        for a in coco['annotations']:
            annotations_by_id[a['image_id']].append(a)
        city_annotation_count = Counter()
        for i in coco['images']:
            city, _, _, _ = file_info(i['file_name'])
            city_annotation_count[city] += len(annotations_by_id[i['id']])
        inner_info = outer.getinfo(TRAIN_ZIP_MEMBER)
        if not (LOCAL_ZIP.is_file() and LOCAL_ZIP.stat().st_size == inner_info.file_size):
            free = shutil.disk_usage(LOCAL_ZIP.parent).free
            assert free > inner_info.file_size + 800_000_000, 'Not enough free /content disk for temporary nested ZIP'
            partial = LOCAL_ZIP.with_suffix('.zip.partial')
            if partial.exists():
                partial.unlink()
            print('Staging nested train.zip to temporary Colab CPU disk...')
            with outer.open(inner_info) as src, partial.open('wb') as dst:
                shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
            assert partial.stat().st_size == inner_info.file_size
            partial.replace(LOCAL_ZIP)

    try:
        with zipfile.ZipFile(LOCAL_ZIP, 'r') as zin:
            entries = set(zin.namelist())
            imgs = sorted(coco['images'], key=lambda x: x['file_name'])
            missing = [i['file_name'] for i in imgs if 'rgb/'+i['file_name'] not in entries or 'dsm/'+i['file_name'] not in entries]
            if missing:
                print('WARNING missing matched image pairs:', len(missing))
            previous = {}
            if PROGRESS.is_file():
                try:
                    with PROGRESS.open(newline='', encoding='utf8') as fp:
                        previous = {r['file_name']:r for r in csv.DictReader(fp)}
                    print('Existing progress recovered:', len(previous))
                except Exception:
                    previous = {}
            records = []
            for j, item in enumerate(imgs, start=1):
                filename = item['file_name']
                if filename in previous:
                    rec = previous[filename]
                else:
                    rec = read_pair(zin, filename, annotations_by_id[item['id']])
                records.append(rec)
                if j % 100 == 0 or j == len(imgs):
                    atomic_csv(records, PROGRESS)
                    print(f'Processed/recovered {j}/{len(imgs)} image pairs')
            result = aggregate(records, city_annotation_count, len(coco['annotations']), missing)
            atomic_csv(records, PER_IMAGE)
            atomic_json(result, OUTDIR/'per_city_quality.json')
            # Flat city CSV for easy spreadsheet inspection.
            flat = []
            for c in result['cities']:
                row = {k:(json.dumps(v) if isinstance(v, dict) else v)
                       for k,v in c.items() if k not in ['sensors', 'crs_counts']}
                row['sensors'] = json.dumps(c['sensors'])
                row['crs_counts'] = json.dumps(c['crs_counts'])
                flat.append(row)
            atomic_csv(flat, OUTDIR/'per_city_quality.csv')
            print('\n--- CITY QUALITY SUMMARY ---')
            for c in result['cities']:
                z = c['footprint_zero_height_fraction']
                z_text = f'{100*z:.1f}%' if z is not None else 'N/A'
                print(f"{c['city']:<16} images={c['images']:3d} zero-in-footprint={z_text:>6} "
                      f"grid-mismatches={c['rgb_dsm_transform_mismatches']} "
                      f"decode-errors={c['images_with_errors']} overlaps={c['positive_area_overlapping_image_pairs']}")
            print('--- ALL IMAGES AUDITED ---')
            print('Saved to', OUTDIR)
            print('No GPU, model inference, training, fixed-test evaluation or existing model changes.')
    finally:
        LOCAL_ZIP.unlink(missing_ok=True)
        print('Temporary nested ZIP removed from /content.')


if __name__ == '__main__':
    main()
