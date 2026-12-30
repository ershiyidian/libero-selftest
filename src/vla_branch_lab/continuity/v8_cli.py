"""Experiment interfaces for common-data attribution and closed-loop correction spans."""
from pathlib import Path
import json


def register(commands):
    p=commands.add_parser('recovery-cache')
    p.add_argument('--root',required=True);p.add_argument('--output',required=True)
    p=commands.add_parser('recovery-subset-cache')
    p.add_argument('--root',required=True);p.add_argument('--output',required=True)
    p.add_argument('--count',type=int,default=5);p.add_argument('--condition',default='delay_two')
    p.add_argument('--subset-seed',type=int,default=0)
    p=commands.add_parser('recovery-evidence')
    p.add_argument('--cache',required=True);p.add_argument('--project-root',default='.')
    p.add_argument('--checkpoint');p.add_argument('--output',required=True)
    p=commands.add_parser('prior-mix')
    p.add_argument('--base',required=True);p.add_argument('--adapted',required=True)
    p.add_argument('--output',required=True);p.add_argument('--coefficient',type=float,default=.5)
    p=commands.add_parser('prior-export')
    p.add_argument('--base',required=True);p.add_argument('--adapted',required=True);p.add_argument('--output',required=True)
    p=commands.add_parser('prior-restore')
    p.add_argument('--prior',required=True);p.add_argument('--base');p.add_argument('--output',required=True)
    p=commands.add_parser('switch-reuse')
    p.add_argument('--source',required=True);p.add_argument('--spec',required=True)
    p=commands.add_parser('objective-report')
    p.add_argument('--spec',required=True);p.add_argument('--bootstrap',type=int,default=4000)
    for name in ('burst-prepare','burst-run','burst-worker'):
        p=commands.add_parser(name);p.add_argument('--spec',required=True)
        if name=='burst-run':p.add_argument('--gpus',type=int,nargs='+',default=[0,1,2,3])
        if name=='burst-worker':
            for flag in ('rank','world-size','gpu'):p.add_argument('--'+flag,type=int,required=True)
    p=commands.add_parser('burst-report')
    p.add_argument('--root',required=True);p.add_argument('--bootstrap',type=int,default=4000)
    p=commands.add_parser('burst-reuse')
    p.add_argument('--source',required=True);p.add_argument('--target',required=True)
    p=commands.add_parser('burst-self-check')
    p.add_argument('--root',required=True)
    p=commands.add_parser('burst-cache')
    p.add_argument('--root',required=True);p.add_argument('--method',required=True);p.add_argument('--output',required=True)


def dispatch(args):
    c=args.command
    if c=='recovery-cache':
        from .cache import prepare_cache
        result=prepare_cache(args.root,args.output)
        print(json.dumps({'teacher_demonstrations':len(result['teacher']),'anchors':len(result['anchors'])}))
    elif c=='recovery-subset-cache':
        from .cache import subset_cache
        subset_cache(args.root,args.output,args.count,args.condition,args.subset_seed)
    elif c=='recovery-evidence':
        from .cache import evidence_files
        from ..io import atomic_json
        atomic_json(Path(args.output),evidence_files(args.cache,args.project_root,args.checkpoint))
    elif c=='prior-mix':
        from .weights import interpolate
        interpolate(args.base,args.adapted,args.output,args.coefficient)
    elif c=='prior-export':
        from .weights import export_prior
        export_prior(args.base,args.adapted,args.output)
    elif c=='prior-restore':
        from .weights import restore_prior
        restore_prior(args.prior,args.output,args.base)
    elif c=='switch-reuse':
        from .comparisons import reuse_switch_controls
        print(json.dumps({'reused':reuse_switch_controls(args.source,args.spec)}))
    elif c=='objective-report':
        from .comparisons import report
        report(args.spec,args.bootstrap)
    elif c.startswith('burst-'):
        from . import bursts
        if c=='burst-prepare':
            root,jobs=bursts.prepare(args.spec);print(json.dumps({'root':str(root),'suffixes':len(jobs)}))
        elif c=='burst-run':bursts.launch(args.spec,args.gpus)
        elif c=='burst-worker':bursts.worker(args.spec,args.rank,args.world_size,args.gpu)
        elif c=='burst-report':bursts.report(args.root,args.bootstrap)
        elif c=='burst-reuse':bursts.reuse_controls(args.source,args.target)
        elif c=='burst-self-check':print(json.dumps(bursts.compare_self(args.root)))
        elif c=='burst-cache':bursts.cache_method(args.root,args.method,args.output)
        else:return False
    else:return False
    return True
