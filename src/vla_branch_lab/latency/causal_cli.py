from pathlib import Path
import argparse
import json
from ..io import atomic_json
from .causal_plan import load_causal, build_causal, index_checkpoints, STAGES
from .resources import prepare_runtime


def main():
    p=argparse.ArgumentParser(description='Training causality, rotation confirmation, and XYZ reference/index experiments')
    p.add_argument('--config',default='configs/latency_causal/quest.yaml')
    p.add_argument('--output-root')
    sub=p.add_subparsers(dest='command',required=True)
    for name in ('plan','run','report'):
        q=sub.add_parser(name)
        q.add_argument('--stages',nargs='+',choices=STAGES,required=True)
        if name=='run':
            q.add_argument('--gpus',type=int,nargs='+',default=[0,1])
            q.add_argument('--workers-per-gpu',type=int,default=4)
    q=sub.add_parser('states');q.add_argument('--gpus',type=int,nargs='+',default=[0,1])
    q=sub.add_parser('index');q.add_argument('--training-roots',nargs='+',required=True)
    sub.add_parser('interpolate')
    q=sub.add_parser('smoke');q.add_argument('--gpu',type=int,default=0)
    q.add_argument('--steps',type=int,default=48)
    args=p.parse_args()
    prepare_runtime()
    cfg=load_causal(args.config)
    if args.output_root:
        cfg['output_root']=args.output_root
        for fraction in (25,50,75):
            cfg['models'][f'mix{fraction:03d}']['checkpoint']=str(Path(args.output_root)/'models'/f'libero_spatial_mix{fraction:03d}.pth')
    if args.command=='index':
        print(json.dumps(index_checkpoints(cfg,args.training_roots),indent=2));return
    if args.command=='interpolate':
        from .causal_analysis import make_interpolations
        print(json.dumps(make_interpolations(cfg),indent=2));return
    if args.command=='smoke':
        from .causal_smoke import smoke
        print(json.dumps(smoke(cfg,args.gpu,args.steps),indent=2));return
    if args.command=='states':
        from .study_runtime import launch_study
        jobs=[dict(operation='initial_states',task=t) for t in cfg['tasks']]
        print(json.dumps(launch_study(cfg,jobs,args.gpus,'states',workers_per_gpu=1),indent=2));return
    if args.command=='report':
        from .causal_report import report
        print(json.dumps(report(cfg,args.stages),indent=2));return
    jobs={}
    phases={}
    for stage in args.stages:
        selected=build_causal(cfg,stage,require_states=args.command=='run')
        phases[stage]=len(selected)
        for job in selected:
            jobs[job['case_id']]=job
    result={'stages':phases,'unique_jobs':len(jobs),'gpus_default':cfg['gpus'],
            'checkpoint_training_excluded':True,'horizon':cfg['horizon']}
    atomic_json(Path(cfg['output_root'])/'plans'/('_'.join(args.stages)+'.json'),
                {**result,'config':cfg,'jobs':list(jobs.values())})
    if args.command=='run':
        from .study_runtime import launch_study
        result['execution']=launch_study(cfg,list(jobs.values()),args.gpus,
            '_'.join(args.stages),workers_per_gpu=args.workers_per_gpu)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
