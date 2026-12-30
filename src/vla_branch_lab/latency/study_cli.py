from pathlib import Path
import argparse
import json
from .study_config import load_study, build_grid, manifest_path


def parser():
    p=argparse.ArgumentParser(description="P1-P4 latency study: fresh initial states, execution comparisons, selection, and confirmation")
    p.add_argument('--config',default='configs/latency_next/quest.yaml')
    commands=p.add_subparsers(dest='command',required=True)
    commands.add_parser('assets')
    q=commands.add_parser('states')
    q.add_argument('--gpus',type=int,nargs='+',default=[0])
    for command in ('plan','run'):
        q=commands.add_parser(command)
        q.add_argument('--stage',choices=['P1','P2','P3','P4','async'],required=True)
        if command=='run':
            q.add_argument('--gpus',type=int,nargs='+',default=[0])
    commands.add_parser('select')
    q=commands.add_parser('report')
    q.add_argument('--stages',nargs='+',choices=['P1','P2','P3','P4','async'],required=True)
    q.add_argument('--bootstrap',type=int,default=10000)
    q=commands.add_parser('smoke')
    q.add_argument('--gpu',type=int,default=0)
    q.add_argument('--output-root',required=True)
    q.add_argument('--task-index',type=int,default=0)
    q=commands.add_parser('pipeline-smoke')
    q.add_argument('--gpu',type=int,default=0)
    q.add_argument('--output-root',required=True)
    q.add_argument('--task-index',type=int,default=0)
    q=commands.add_parser('oft-smoke')
    q.add_argument('--gpu',type=int,default=0)
    q.add_argument('--policy',choices=['ript','sft'],required=True)
    q.add_argument('--output-root',required=True)
    q=commands.add_parser('_worker')
    q.add_argument('--jobs',required=True)
    q.add_argument('--gpu',type=int,required=True)
    q.add_argument('--rank',type=int,required=True)
    q.add_argument('--world-size',type=int,required=True)
    return p


def read_selection(cfg):
    path=Path(cfg['output_root'])/'selection.json'
    if not path.exists():
        return None
    result=json.loads(path.read_text())
    if result['study_definition'] != cfg:
        raise ValueError("The selected amplitude belongs to another study configuration")
    return result


def smoke(cfg,gpu,output,task_index=0):
    import numpy as np
    from .study_runtime import launch_study
    from ..runtime import select_gpu
    select_gpu(gpu)
    cfg={**cfg,'name':cfg['name']+'_smoke','output_root':output,
         'state_root':str(Path(output)/'states'),'screen_count':1,'confirm_count':1,
         'horizon':48,'tasks':[{**cfg['tasks'][task_index],'role':'primary'}]}
    if cfg['family']!='quest':
        raise ValueError("Use oft-smoke after downloading actual OFT weights")
    launch_study(cfg,[{'operation':'initial_states','task':cfg['tasks'][0]}],[gpu],'smoke_states')
    grid=build_grid(cfg,'P1')
    jobs=[j for j in grid if j['policy']=='ript' and j['gain']==1. and j['delay']==0]
    extra=build_grid(cfg,'P2')
    jobs+=[j for j in extra if j['policy']=='ript' and j['delay']==2 and j['interface']=='relative']
    launch_study(cfg,jobs,[gpu],'smoke_execution')
    output=Path(output)
    zero=[j for j in jobs if j['delay']==0]
    traces=[]
    for job in zero:
        with np.load(output/job['stage']/'trajectories'/(job['case_id']+'.npz'),allow_pickle=False) as z:
            traces.append({k:z[k].copy() for k in
                           ('state_history','controller_goal_pos_history','controller_goal_ori_history',
                            'gripper_target_history','chunk_tokens','success_flags')})
    if len(traces)!=2:
        raise ValueError("Smoke requires two zero-delay interfaces")
    for key in traces[0]:
        np.testing.assert_allclose(traces[0][key],traces[1][key],rtol=0,atol=1e-7)
    indexed=next(j for j in jobs if j['delay']==2)
    with np.load(output/'P2/trajectories'/(indexed['case_id']+'.npz'),allow_pickle=False) as z:
        for i,start in enumerate(z['chunk_steps']):
            length=min(8,len(z['proposed_actions'])-start)
            np.testing.assert_allclose(z['proposed_actions'][start:start+length],
                z['chunk_action_predictions'][i,2:2+length],rtol=0,atol=0)
    from ..io import atomic_json
    result={'status':'passed','real_model':True,'real_environment':True,
            'horizon':48,'comparisons':'fresh state, zero-delay target equality, actual index2 actions',
            'research_effect_tested':False}
    atomic_json(output/'smoke_result.json',result)
    return result


def pipeline_smoke(cfg,gpu,output,task_index=0):
    from .study_runtime import launch_study
    from .study_report import report, selection, read_stage
    from ..io import atomic_json
    if cfg['family']!='quest':
        raise ValueError('The short full-grid check uses the existing QueST checkpoints')
    task={**cfg['tasks'][task_index], 'role':'primary'}
    cfg={**cfg,'name':cfg['name']+'_pipeline_smoke','output_root':output,
         'state_root':str(Path(output)/'states'),'screen_count':1,'confirm_count':1,
         'horizon':16,'tasks':[task]}
    launch_study(cfg,[{'operation':'initial_states','task':task}],[gpu],'smoke_states')
    launch_study(cfg,build_grid(cfg,'P1'),[gpu],'P1')
    selected=selection(cfg)
    launch_study(cfg,build_grid(cfg,'P2'),[gpu],'P2')
    launch_study(cfg,build_grid(cfg,'P4',selected),[gpu],'P4')
    summary=report(cfg,['P1','P2','P4'],draws=100)
    for coverage in summary['coverage']:
        if coverage['missing'] or coverage['extra']:
            raise AssertionError(coverage)
    for stage in ('P1','P2','P4'):
        for row in read_stage(cfg,stage):
            if row['environment_seed']!=row['specification']['job']['state']['seed']:
                raise AssertionError('The recorded reset seed differs from the real fresh state')
    # Small real-async validation verifying compute and lead independence; not used for method comparisons.
    async_jobs=[j for j in build_grid(cfg,'async',selected)
                if j['policy']=='ript' and j['gain']==1.]
    launch_study(cfg,async_jobs,[gpu],'async_smoke')
    report(cfg,['async'],draws=100)
    result={'status':'passed','real_model':True,'real_environment':True,
            'horizon':16,'completed_grid_records':summary['records'],
            'async_records':len(async_jobs),'selection':selected['alpha'],
            'scope':'P1/P2/P4 scheduling, true resets, report and shared selection; short horizon',
            'research_effect_tested':False}
    atomic_json(Path(output)/'pipeline_smoke_result.json',result)
    return result


def oft_smoke(cfg,gpu,policy_name,output):
    import numpy as np
    from .study_runtime import launch_study, asset_check
    from ..io import atomic_json
    if cfg['family']!='oft':
        raise ValueError("oft-smoke requires an OFT model configuration")
    cfg={**cfg,'name':cfg['name']+'_smoke','output_root':output,'horizon':32,
         'tasks':[cfg['tasks'][0]],'benchmark_states':[cfg['benchmark_states'][0]]}
    assets=asset_check(cfg)
    chosen=[r for r in assets['assets'] if r['policy']==policy_name]
    if any(r['missing'] for r in chosen):
        raise FileNotFoundError(json.dumps(chosen,ensure_ascii=False))
    jobs=[j for j in build_grid(cfg,'P3') if j['policy']==policy_name and j['delay']==0]
    launch_study(cfg,jobs,[gpu],'oft_native_smoke')
    data=[]
    for job in jobs:
        with np.load(Path(output)/'P3/trajectories'/(job['case_id']+'.npz'),
                     allow_pickle=False) as trace:
            data.append({k:trace[k].copy() for k in
                         ('state_history','controller_goal_pos_history','controller_goal_ori_history',
                          'gripper_target_history','applied_actions','success_flags')})
    if len(data)!=2:
        raise ValueError("Expected the relative/issued zero-delay pair")
    for key in data[0]:
        np.testing.assert_allclose(data[0][key],data[1][key],atol=1e-7,rtol=0)
    result={'status':'passed','family':'oft','policy':policy_name,'real_model':True,
            'real_environment':True,'horizon':32,'research_effect_tested':False}
    atomic_json(Path(output)/'smoke_result.json',result)
    return result


def main():
    args=parser().parse_args()
    if args.command=='_worker':
        from .study_runtime import worker
        worker(args.jobs,args.gpu,args.rank,args.world_size)
        return
    cfg=load_study(args.config)
    from .study_runtime import launch_study, asset_check
    from ..io import atomic_json
    if args.command=='assets':
        result=asset_check(cfg)
    elif args.command=='states':
        if cfg['family']!='quest':
            raise ValueError("P3 uses explicit benchmark initial states")
        jobs=[{'operation':'initial_states','task':t} for t in cfg['tasks']]
        result=launch_study(cfg,jobs,args.gpus,'initial_states')
    elif args.command in ('plan','run'):
        chosen=read_selection(cfg)
        jobs=build_grid(cfg,args.stage,chosen,require_states=args.command=='run')
        if args.command=='plan':
            result={'stage':args.stage,'jobs':len(jobs),'config':cfg,
                    'states_materialized':all(manifest_path(cfg,t).exists() for t in cfg['tasks'])
                        if args.stage!='P3' else True,
                    'research_results':False}
            atomic_json(Path(cfg['output_root'])/'plans'/(args.stage+'.json'),
                        {**result,'job_definitions':jobs})
        else:
            if args.stage=='async' and chosen is None:
                raise ValueError("Record the P1 amplitude selection before the asynchronous comparison")
            result=launch_study(cfg,jobs,args.gpus,args.stage)
    elif args.command=='select':
        from .study_report import selection
        result=selection(cfg)
    elif args.command=='report':
        from .study_report import report
        result=report(cfg,args.stages,args.bootstrap)
    elif args.command=='smoke':
        result=smoke(cfg,args.gpu,args.output_root,args.task_index)
    elif args.command=='pipeline-smoke':
        result=pipeline_smoke(cfg,args.gpu,args.output_root,args.task_index)
    elif args.command=='oft-smoke':
        result=oft_smoke(cfg,args.gpu,args.policy,args.output_root)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
