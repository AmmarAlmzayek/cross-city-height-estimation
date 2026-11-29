"""DFC2023 B1 Berlin-only ResNet34 U-Net strict GPU smoke / no full training.

Run in Colab after mounting original shared Drive. Source: 395 Berlin patches;
validation: 118 Berlin patches; 53 geography-buffer-excluded.
The frozen final-city test images/labels are neither opened nor evaluated here.
"""
from __future__ import annotations

import csv
import hashlib
import gc
import json
import os
import random
import shutil
import sys
import tempfile
import traceback
import zipfile
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
import tifffile
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet34_Weights, resnet34
from rasterio.features import rasterize
from torch.utils.data import DataLoader, Dataset

ROOT = Path('/content/drive/MyDrive/Advanced CV - Building Height Estimation')
LOCKED = ROOT / 'experiments/PhaseA_Dataset_Feasibility_v1/phaseA_locked_geo_v1'
ARCHIVE = ROOT / 'datasets/DFC2023/track2.zip'
LOCAL_TRAIN = Path('/content/phaseB1_dfc2023_train.zip')
OUT = ROOT / 'experiments/DFC2023_Berlin_ResNet34UNet_v1'
SEED = 154
EXPECTED_COUNTS = {'source_train':395, 'source_val':118, 'buffer_excluded':53}
EXPECTED_SHA = '1072833dcedaa8e4d6102f868923b5dfd467ba8fdb219c3793a318bc56f9e628'
EXPECTED_BYTES = 4161902788


def atomic_json(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name('.'+path.name+'.partial')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(tmp,path)


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def stage_inner_zip():
    assert ARCHIVE.is_file(), f'Missing archive: {ARCHIVE}'
    assert ARCHIVE.stat().st_size == EXPECTED_BYTES, 'Unexpected DFC2023 archive size; stop.'
    with zipfile.ZipFile(ARCHIVE) as outer:
        inner=outer.getinfo('track2/train.zip')
        if LOCAL_TRAIN.is_file() and LOCAL_TRAIN.stat().st_size==inner.file_size:
            with zipfile.ZipFile(LOCAL_TRAIN) as z:
                assert z.getinfo('rgb/SV_Berlin_52.4963_13.4294.tif')
            print('Using verified local nested train ZIP',flush=True)
            return
        free=shutil.disk_usage('/content').free
        assert free > inner.file_size + 2_000_000_000, f'Insufficient disk space to stage nested archive: free {free}'
        tmp=LOCAL_TRAIN.with_suffix('.zip.partial')
        tmp.unlink(missing_ok=True)
        print(f'Staging nested train.zip ({inner.file_size/1e9:.2f} GB) locally; no GPU computation...',flush=True)
        with outer.open(inner) as inp, open(tmp,'wb') as out:
            shutil.copyfileobj(inp,out,length=8*1024*1024)
        assert tmp.stat().st_size==inner.file_size
        os.replace(tmp,LOCAL_TRAIN)
        with zipfile.ZipFile(LOCAL_TRAIN) as z:
            assert 'rgb/SV_Berlin_52.4963_13.4294.tif' in z.namelist()
    print('Nested train ZIP staged and indexed.',flush=True)


def load_locked():
    assert ROOT.is_dir(), 'Shared Drive project folder not found. Check account/shortcut.'
    manifest=LOCKED/'all_city_roles.csv'
    frozen=LOCKED/'geo_protocol_frozen_v1.json'
    assert manifest.is_file() and frozen.is_file(), 'Frozen phase A files missing'
    digest=sha256(manifest)
    assert digest==EXPECTED_SHA, f'Geographic manifest altered! {digest}'
    proto=json.loads(frozen.read_text())
    assert proto['status']=='FROZEN_GEOGRAPHIC_MANIFESTS_v1'
    assert proto['source_city']=='Berlin'
    assert set(proto['final_target_cities'])=={'NewYork','SanDiego'}
    with manifest.open(newline='') as f:
        records=list(csv.DictReader(f))
    rows=[r for r in records if r['city']=='Berlin']
    counts={role:sum(r['provisional_role']==role for r in rows) for role in EXPECTED_COUNTS}
    assert counts==EXPECTED_COUNTS, f'Frozen splits unexpected {counts}'
    for row in rows:
        assert row['sensor']=='SV' and row['crs']=='EPSG:32633'
        assert row['rgb_dsm_same_shape']=='True' and row['rgb_dsm_same_crs']=='True' and row['rgb_dsm_same_transform']=='True'
        assert row['width']=='512' and row['height']=='512'
        assert not row['error']
    sets={k:sorted([r for r in rows if r['provisional_role']==k],key=lambda r:r['file_name']) for k in EXPECTED_COUNTS}
    assert not set(r['file_name'] for r in sets['source_train']) & set(r['file_name'] for r in sets['source_val'])
    # Verify geospatial distance based on actual projected TIFF bounding boxes (metres).
    def box_distance(a,b):
        ax0,ay0,ax1,ay1=[float(a[x]) for x in ('bounds_xmin','bounds_ymin','bounds_xmax','bounds_ymax')]
        bx0,by0,bx1,by1=[float(b[x]) for x in ('bounds_xmin','bounds_ymin','bounds_xmax','bounds_ymax')]
        dx=max(bx0-ax1,ax0-bx1,0)
        dy=max(by0-ay1,ay0-by1,0)
        return (dx*dx+dy*dy)**.5
    minsep=min(box_distance(a,b) for a in sets['source_train'] for b in sets['source_val'])
    assert minsep>=512-1e-6, f'Train/val spatial buffer violated: {minsep}'
    print('Verified 395 source-train + 118 source-val, no final test accessed; min separation',round(minsep,2),'m',flush=True)
    return sets, digest, minsep


class DFC2023OneCity(Dataset):
    def __init__(self,rows,anns_by_name,seed=SEED):
        self.rows=list(rows)
        self.anns_by_name=anns_by_name
        self._zip=None
        self.seed=seed
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        if self._zip is None:
            self._zip=zipfile.ZipFile(LOCAL_TRAIN)
        filename=self.rows[i]['file_name']
        rgb=tifffile.imread(BytesIO(self._zip.read('rgb/'+filename)))
        height=tifffile.imread(BytesIO(self._zip.read('dsm/'+filename)))
        if rgb.shape==(3,*height.shape):rgb=np.moveaxis(rgb,0,-1)
        assert rgb.shape==(512,512,3) and height.shape==(512,512)
        assert rgb.dtype==np.uint8 and height.dtype==np.float32
        shapes=[]
        for ann in self.anns_by_name[filename]:
            seg=ann.get('segmentation')
            if not isinstance(seg,list):continue
            for p in seg:
                if not isinstance(p,list) or len(p)<6 or len(p)%2:continue
                coords=np.array(p,dtype=np.float64).reshape(-1,2)
                if not np.isfinite(coords).all():continue
                shapes.append(({'type':'Polygon','coordinates':[coords.tolist()]},1))
        building=rasterize(shapes,out_shape=(512,512),all_touched=False,fill=0,dtype='uint8') if shapes else np.zeros((512,512),np.uint8)
        valid=(building>0)&np.isfinite(height)&(height>0)
        # DO NOT replace invalid nDSM by a valid training target; use mask in the loss.
        height_safe=np.where(np.isfinite(height),height,0).astype(np.float32)
        img=torch.from_numpy(rgb.copy()).permute(2,0,1).float().div_(255.)
        img=(img-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
        return {'image':img,'height':torch.from_numpy(height_safe.copy())[None],
                'building':torch.from_numpy(building.copy().astype(np.float32))[None],
                'valid':torch.from_numpy(valid.copy())[None], 'name':filename}


class DecoderBlock(nn.Module):
    def __init__(self,cur,skip,out):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv2d(cur+skip,out,3,padding=1,bias=False),nn.BatchNorm2d(out),nn.ReLU(inplace=True),
                                nn.Conv2d(out,out,3,padding=1,bias=False),nn.BatchNorm2d(out),nn.ReLU(inplace=True))
    def forward(self,x,skip):
        x=F.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False)
        return self.conv(torch.cat([x,skip],dim=1))


class ResNet34UNet(nn.Module):
    # Same verified architecture used in DFC2019; input and target masks are DFC2023-specific.
    def __init__(self,pretrained=True):
        super().__init__()
        encoder=resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)
        self.stem=nn.Sequential(encoder.conv1,encoder.bn1,encoder.relu)
        self.pool=encoder.maxpool
        self.layers=nn.ModuleList([encoder.layer1,encoder.layer2,encoder.layer3,encoder.layer4])
        self.decoder=nn.ModuleList([DecoderBlock(512,256,128),DecoderBlock(128,128,64),DecoderBlock(64,64,32),DecoderBlock(32,64,16)])
        self.height=nn.Conv2d(16,1,1)
        self.building=nn.Conv2d(16,1,1)
    def forward(self,x):
        size=x.shape[-2:]
        skip=[self.stem(x)]
        h=self.pool(skip[0])
        for layer in self.layers:
            h=layer(h);skip.append(h)
        for block,s in zip(self.decoder,reversed(skip[:-1])):
            h=block(h,s)
        h=F.interpolate(h,size=size,mode='bilinear',align_corners=False)
        return 10*F.softplus(self.height(h)),self.building(h)


def objectives(height,logits,reference,building,valid):
    assert bool(valid.any()), 'No valid height supervised pixels'
    # Work in FP32 even under autocast, keeping height units in metres.
    h=F.huber_loss(height.float()[valid],reference.float()[valid],delta=2.0)/4
    seg=F.binary_cross_entropy_with_logits(logits.float(),building.float())
    return h,seg,h+.5*seg


def gradient_diagnostics(model):
    """Inspect unscaled gradients BEFORE gradient clipping changes them."""
    present = 0
    bad = []
    head_norms = {}
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        present += 1
        g = param.grad.detach()
        finite = torch.isfinite(g)
        if not bool(finite.all()):
            bad.append({'parameter':name, 'nan':int(torch.isnan(g).sum()),
                        'inf':int(torch.isinf(g).sum())})
        if name in ('height.weight','building.weight'):
            head_norms[name] = (float(torch.linalg.vector_norm(g.float()))
                                if bool(finite.all()) else None)
    return {'parameters_with_grad':present, 'nonfinite_parameters':bad[:15],
            'nonfinite_parameter_count':len(bad), 'head_grad_norms':head_norms}


def verify_masking(pred, logits, reference, building, valid):
    """Check loss derivatives using independent FP32 leaf tensors (low GPU memory)."""
    hp=pred.detach().float().requires_grad_(True)
    sp=logits.detach().float().requires_grad_(True)
    h_loss,s_loss,_=objectives(hp,sp,reference,building,valid)
    dh,=torch.autograd.grad(h_loss,hp)
    ds,=torch.autograd.grad(s_loss,sp)
    assert int(torch.count_nonzero(dh[~valid]))==0, 'Height loss leaks to masked pixels'
    assert bool(dh[valid].abs().sum()>0), 'Height loss has no supervised gradient'
    assert bool(ds[(building==0)].abs().sum()>0), 'Segmentation loss misses background'
    del hp,sp,dh,ds


def main():
    assert torch.cuda.is_available(), 'CUDA GPU unavailable. Do not train on CPU.'
    print('=== PHASE B1 — DFC2023 BERLIN GPU SMOKE ===',flush=True)
    print('GPU:',torch.cuda.get_device_name(0),'CUDA:',torch.version.cuda,'PyTorch:',torch.__version__,flush=True)
    torch.manual_seed(SEED);np.random.seed(SEED);random.seed(SEED);torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    roles,digest,minsep=load_locked()
    # Pretrained initialization will fail loudly rather than silently substitute random weights.
    model=ResNet34UNet(pretrained=True).cuda()
    print('Model initialized from ImageNet ResNet34 weights,',sum(p.numel() for p in model.parameters()),'parameters',flush=True)
    stage_inner_zip()
    with zipfile.ZipFile(ARCHIVE) as outer:
        coco=json.loads(outer.read('track2/buildings_only_train.json'))
    name_by_id={x['id']:x['file_name'] for x in coco['images']}
    chosen=set(r['file_name'] for r in roles['source_train']+roles['source_val'])
    by_name=defaultdict(list)
    for ann in coco['annotations']:
        n=name_by_id.get(ann['image_id'])
        if n in chosen:by_name[n].append(ann)
    assert len(by_name)>400
    with zipfile.ZipFile(LOCAL_TRAIN) as z:
        needed={p+'/' + r['file_name'] for r in roles['source_train']+roles['source_val'] for p in ('rgb','dsm')}
        assert needed <= set(z.namelist()),'Missing Berlin source/validation files in nested ZIP'
    # All train/val candidates verified. Pick TWO from Berlin train with different sampled positions.
    train_rows=[r for r in roles['source_train'] if int(r['positive_height_in_footprint'])>10000]
    val_rows=[r for r in roles['source_val'] if int(r['positive_height_in_footprint'])>10000]
    assert len(train_rows)>300 and len(val_rows)>60
    train_ds=DFC2023OneCity([train_rows[0],train_rows[-1]],by_name)
    val_ds=DFC2023OneCity([val_rows[0],val_rows[-1]],by_name)
    batch=next(iter(DataLoader(train_ds,batch_size=2,num_workers=0)))
    checkval=next(iter(DataLoader(val_ds,batch_size=2,num_workers=0)))
    x=batch['image'].cuda(); h=batch['height'].cuda(); m=batch['building'].cuda(); v=batch['valid'].cuda().bool()
    assert x.shape==(2,3,512,512) and h.shape==m.shape==v.shape==(2,1,512,512)
    assert torch.isfinite(x).all() and v.any() and (~v).any() and (m==0).any()
    assert (m[v]==1).all() and (h[v]>0).all()
    # Compare against quality counts from full Phase-A audit, detect rasterizer/split changes.
    for i,r in enumerate([train_rows[0],train_rows[-1]]):
        assert int(m[i].sum())==int(r['footprint_pixels']),f'COCO mask mismatch for {r["file_name"]}'
        assert int(v[i].sum())==int(r['positive_height_in_footprint']),f'Height validity mismatch for {r["file_name"]}'
    model.train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=1.5e-4,weight_decay=1e-4)
    before=model.height.weight.detach().clone()
    OUT.mkdir(parents=True,exist_ok=True)
    diagnostic_path=OUT/'smoke_gradient_diagnostics.json'
    smoke_diag={'stage':'B1_SMOKE_GRADIENT_DIAGNOSTICS',
                'original_failure':'Combined gradient-count/finite assertion with FP16 scale=65536; cause not directly measured',
                'attempts':[], 'selected_mode':None, 'passed':False}
    # Large default FP16 loss scaling can overflow ResNet decoder backward on T4.
    # Check unscaled gradients BEFORE clipping. Retry numerically safer settings
    # in this ONE smoke run; do not silently skip optimizer steps.
    attempts=[('amp_fp16',128.0,2),('amp_fp16',8.0,2),('fp32',None,1)]
    succeeded=False
    for mode,init_scale,batch_n in attempts:
        optimizer.zero_grad(set_to_none=True)
        xx,hh,mm,vv=x[:batch_n],h[:batch_n],m[:batch_n],v[:batch_n]
        print(f'Gradient safety test: mode={mode}, loss_scale={init_scale}, batch={batch_n}',flush=True)
        scaler=(torch.amp.GradScaler('cuda',init_scale=init_scale,growth_interval=2000)
                if mode=='amp_fp16' else None)
        with torch.autocast('cuda',dtype=torch.float16,enabled=(mode=='amp_fp16')):
            pred,logits=model(xx)
            assert pred.shape==logits.shape==hh.shape
            h_loss,seg_loss,loss=objectives(pred,logits,hh,mm,vv)
        output_ok=all(bool(torch.isfinite(z).all()) for z in (pred,logits,h_loss,seg_loss,loss))
        record={'mode':mode,'loss_scale':init_scale,'batch_size':batch_n,
                'forward_finite':output_ok}
        if output_ok:
            verify_masking(pred,logits,hh,mm,vv)
            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                loss.backward()
            status=gradient_diagnostics(model)
            record.update(status)
            good=(status['parameters_with_grad']>50 and
                  status['nonfinite_parameter_count']==0 and
                  all(a is not None and a>0 for a in status['head_grad_norms'].values()) and
                  len(status['head_grad_norms'])==2)
        else:
            good=False
        record['safe_to_step']=bool(good)
        smoke_diag['attempts'].append(record)
        atomic_json(diagnostic_path,smoke_diag)
        if good:
            # Non-finite norm raises instead of corrupting all gradients.
            grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=5.0,error_if_nonfinite=True)
            record['unclipped_gradient_global_norm']=float(grad_norm)
            if scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            assert not torch.equal(before,model.height.weight),'No optimizer update occurred'
            training_mode=mode
            used_batch_n=batch_n
            selected_loss_scale=init_scale
            smoke_diag['selected_mode']=mode
            smoke_diag['passed']=True
            smoke_diag['optimizer_step_performed']=True
            atomic_json(diagnostic_path,smoke_diag)
            succeeded=True
            print(f'Safe optimizer step verified: {mode}, batch={batch_n}',flush=True)
            break
        print(f'  Gradient safety test failed for {mode}; see {diagnostic_path.name}.',flush=True)
        optimizer.zero_grad(set_to_none=True)
        del pred,logits,h_loss,seg_loss,loss
        gc.collect()
        torch.cuda.empty_cache()
    if not succeeded:
        atomic_json(diagnostic_path,smoke_diag)
        raise RuntimeError(f'Neither AMP nor FP32 produced safe gradients. Review {diagnostic_path}.')

    # Evaluate in the same precision mode that produced the safe optimizer step.
    model.eval()
    with torch.no_grad(), torch.autocast('cuda',dtype=torch.float16,enabled=(training_mode=='amp_fp16')):
        p1,s1=model(x[:used_batch_n])
        pv,sv=model(checkval['image'].cuda())
    assert pv.shape==(2,1,512,512) and torch.isfinite(pv).all() and torch.isfinite(sv).all()
    # Validate checkpoint atomically on original Drive; reload from disk into independent model.
    OUT.mkdir(parents=True,exist_ok=True)
    config={'stage':'B1_GPU_SMOKE','source_city':'Berlin','source_train_images':395,'source_val_images':118,
            'spatial_buffer_m':512,'observed_min_edge_separation_m':minsep,
            'manifest_sha256':digest,'input':'RGB only','source_target_mask':'COCO & finite nDSM & nDSM > 0',
            'architecture':'ResNet34-U-Net dual-head; ImageNet1K_V1 encoder','height_head':'10*softplus',
            'loss':'masked Huber(delta=2m)/4 + 0.5 * BCEWithLogits',
            'full_training_plan':'512x512 original resolution; all 395 source training images every epoch; full 118-image validation; no final target data',
            'verified_training_precision':training_mode,'verified_training_batch_size':used_batch_n,
            'verified_amp_init_loss_scale':selected_loss_scale}
    ck=OUT/'smoke_checkpoint.pth'
    payload={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'config':config,'step':1}
    tmp=ck.with_name('.smoke_checkpoint.tmp.pth')
    torch.save(payload,tmp)
    probe=torch.load(tmp,map_location='cpu',weights_only=True)
    assert probe['step']==1 and probe['config']==config
    os.replace(tmp,ck)
    recovered=torch.load(ck,map_location='cpu',weights_only=True)
    clone=ResNet34UNet(pretrained=False).cuda()
    clone.load_state_dict(recovered['model'],strict=True)
    clone.eval()
    with torch.no_grad(), torch.autocast('cuda',dtype=torch.float16,enabled=(training_mode=='amp_fp16')):
        p2,s2=clone(x[:used_batch_n])
    torch.testing.assert_close(p1,p2,rtol=0,atol=0)
    torch.testing.assert_close(s1,s2,rtol=0,atol=0)
    assert len(recovered['optimizer']['state'])>0
    assert torch.isfinite(p2).all() and torch.isfinite(s2).all()
    report={'passed':True,'gpu':torch.cuda.get_device_name(0),'cuda':torch.version.cuda,
            'pytorch':str(torch.__version__),'torchvision':str(__import__('torchvision').__version__),
            'manifest_sha256':digest,'train_count':395,'validation_count':118,
            'train_sample_names':batch['name'],'val_sample_names':checkval['name'],
            'valid_training_pixels':int(v.sum().item()),'building_training_pixels':int(m.sum().item()),
            'height_loss':float(h_loss.detach()),'segmentation_loss':float(seg_loss.detach()),
            'total_loss':float(loss.detach()),'checkpoint_bytes':ck.stat().st_size,
            'checkpoint_replay_exact':True,'masked_height_gradient_background_zero':True,
            'segmentation_background_gradient_nonzero':True,
            'peak_cuda_allocated_gib':round(torch.cuda.max_memory_allocated()/1024**3,2),
            'peak_cuda_reserved_gib':round(torch.cuda.max_memory_reserved()/1024**3,2),
            'train_full_resolution_shape':[used_batch_n,3,512,512],
            'gradient_diagnostics_file':diagnostic_path.name,
            'gradient_precision':training_mode,'gradient_amp_init_scale':selected_loss_scale,
            'end_to_end_val_full_resolution_shape':list(pv.shape),
            'next_step':'If all checks passed, review GPU peak and launch full Berlin source training.'}
    atomic_json(OUT/'smoke_report.json',report)
    assert json.loads((OUT/'smoke_report.json').read_text())==report
    print('=== B1 FULL-RESOLUTION GPU SMOKE PASS ===',flush=True)
    print(json.dumps(report,indent=2),flush=True)
    print('Saved to:',OUT,flush=True)

if __name__=='__main__':
    main()
