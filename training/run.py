#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Run main training in a separate workspace, leaving supplied weights intact."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[1]
if str(_RELEASE_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_RELEASE_ROOT))
import argparse,json,hashlib,shutil,subprocess,sys,os
from pathlib import Path
RELEASE=Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('pipeline',choices=('2d','raw3d','translated3d','spatial','arm'))
    ap.add_argument('--work-dir',type=Path,required=True)
    ap.add_argument('--dry-run',action='store_true')
    args=ap.parse_args();work=args.work_dir.expanduser().resolve()
    if work==RELEASE or work in RELEASE.parents or RELEASE in work.parents and work.relative_to(RELEASE).parts[0] in ('model_weights','utils','configs','training','features','evaluation','inference','arm','simulations'):
        ap.error('Use a separate training workspace')
    jobs=[]
    def add(*x):jobs.append(list(x))
    if args.pipeline=='2d':
        add('features.generate_2d_round1');add('training.train_2d_stage1','--seed','0')
        add('features.generate_training_round2','--pipeline','2d')
        add('training.train_2d_stage2','--seed','0')
    elif args.pipeline=='raw3d':
        add('features.generate_3d_round1');add('training.train_3d_stage1','--regime','transfer','--seed','0')
        add('features.generate_training_round2','--pipeline','raw3d')
        add('training.train_3d_stage2','--regime','transfer','--seed','0')
    elif args.pipeline=='translated3d':
        add('features.generate_3d_round1');add('features.build_translator_cache')
        add('training.train_3d2d_translator');add('features.generate_translated_3d_round1')
        add('training.train_3d_augmented_stage1','--seed','0')
        add('features.generate_training_round2','--pipeline','translated3d')
        add('training.train_3d_augmented_stage2','--seed','0')
    elif args.pipeline=='spatial':
        add('features.generate_3d_round1');add('features.build_translator_cache')
        add('training.train_translator_spatial_full','--run-name','spatial_public','--epochs','16')
    else:
        if not os.environ.get('USCT_ARM_FEATURES'):
            add('arm.generate_round1')
        add('arm.train_stage1','--epochs','250')
        for domain in ('breast','arm'):
            add('arm.generate_round2','--domain',domain,
                '--s1','stage1_best.pt','--out',f'r2_joint_{domain}')
        add('arm.train_stage2','--epochs','200')
    if args.dry_run:
        print('Training workspace:',work)
        for job in jobs:print('python -m',' '.join(job))
        return
    marker=work/'.usct-training-workspace.json'
    if work.exists() and any(work.iterdir()) and not marker.exists():
        raise FileExistsError(f'Refusing to write into an unrelated nonempty directory: {work}')
    work.mkdir(parents=True,exist_ok=True)
    marker.write_text(json.dumps({'purpose':'USCT public training workspace',
                                   'source':str(RELEASE)})+'\n')
    code_dirs=('utils','configs','training','features','evaluation','inference','arm')
    for folder in code_dirs:
        for source in (RELEASE/folder).rglob('*'):
            if not source.is_file() or source.suffix not in ('.py','.json'):continue
            if any(part in ('__pycache__','model_weights','inputs','train','logs','features') or part.startswith('r2_')
                   for part in source.relative_to(RELEASE/folder).parts[:-1]):continue
            target=work/source.relative_to(RELEASE)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,target)
    shutil.copyfile(RELEASE/'paper_split_seed20260909.json',work/'paper_split_seed20260909.json')
    (work/'logs').mkdir(exist_ok=True)
    # Bind initialization to own completed 2D run when present, otherwise supplied 2D weights.
    initializers={}
    for stage,path in [('stage1','model_weights/2d/main/target_blur0p8/seed0/best.pt'),
                       ('stage2','model_weights/2d/main/target_blur0p8/stage2_drift/seed0/best.pt')]:
        source=work/path if (work/path).exists() else RELEASE/'model_weights/2d'/f'{stage}.pt'
        initializers[stage]={'path':str(source),'sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
    for name in ('final_3d_transfer','final_3d_translation'):
        p=work/'configs'/f'{name}.json';d=json.loads(p.read_text())
        if name=='final_3d_transfer':d['initialization_artifacts']=initializers
        else:
            for stage in initializers:
                key='stage1' if stage=='stage1' else 'stage2_hybrid_drift'
                d[key]['initialization_artifact']=initializers[stage]
        p.write_text(json.dumps(d,indent=2)+'\n')
    if args.pipeline=='spatial':
        sources={
            'model_weights/translator/seed0/best.pt':'model_weights/translator/rf.pt',
            'model_weights/3d/raw_plus_translated/stage1/seed0/best.pt':'model_weights/translated_3d/stage1.pt',
            'model_weights/3d/raw_plus_translated/stage2/seed0/best.pt':'model_weights/translated_3d/stage2.pt',
        }
        for path in ('model_weights/translator/seed0/best.pt',
                     'model_weights/3d/raw_plus_translated/stage1/seed0/best.pt',
                     'model_weights/3d/raw_plus_translated/stage2/seed0/best.pt'):
            dst=work/path
            if not dst.exists():
                dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(RELEASE/sources[path],dst)
    for job in jobs:
        print('python -m',' '.join(job),flush=True)
        subprocess.run([sys.executable,'-B','-m',*job],cwd=work,check=True)
if __name__=='__main__':main()
