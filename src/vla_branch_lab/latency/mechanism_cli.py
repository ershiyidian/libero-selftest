from argparse import ArgumentParser
from pathlib import Path
import json
from ..io import atomic_json
from .mechanism_config import STAGES, load_mechanism, unique_jobs, build_mechanism


def parser():
    p=ArgumentParser(description='Contact-response and action-event experiments')
    p.add_argument('--config',default='configs/latency_mechanism/quest.yaml')
    sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('states');q.add_argument('--gpus',type=int,nargs='+',default=[0,1])
    q=sub.add_parser('calibrate');q.add_argument('--root',default='outputs/latency_next/quest/P4')
    sub.add_parser('prepare-models')
    for name in ('plan','run','report'):
        q=sub.add_parser(name);q.add_argument('--stages',nargs='+',choices=STAGES,required=True)
        if name=='run':q.add_argument('--gpus',nargs='+',type=int,default=[0,1])
    q=sub.add_parser('select-conditions')
    q.add_argument('--screen-root', default='outputs/latency_mechanism/study_m1')
    q.add_argument('--output', default='outputs/latency_mechanism/goal_extension/selected_conditions.json')
    q=sub.add_parser('smoke')
    q.add_argument('--gpu',type=int,default=0);q.add_argument('--output',required=True)
    q.add_argument('--task-index',type=int,default=0)
    q.add_argument('--horizon',type=int,default=64)
    return p


def smoke(cfg,args):
    import numpy as np
    from .study_runtime import launch_study
    from .mechanism_config import control_definition
    from .study_config import study_states,task_key
    task={**cfg['tasks'][args.task_index],'role':'primary'}
    cfg={**cfg,'name':cfg['name']+'_smoke','output_root':args.output,
         'state_root':str(Path(args.output)/'states'),'screen_count':1,'confirm_count':1,
         'horizon':args.horizon,'tasks':[task]}
    launch_study(cfg,[{'operation':'initial_states','task':task}],[args.gpu],'smoke_states')
    state=study_states(cfg,task,'screen')[0]
    calibration=json.loads(Path(cfg['calibration_file']).read_text())
    conditions=[('R0',0,0,0),('C2',0,0,0),('R0',4,4,0),('C2',4,0,4)]
    conditions += [(f'C{i}',4,0,0) for i in range(1,11)]
    jobs=[]
    for name,delay,arm,grip in conditions:
        c=control_definition(name,task,calibration)
        c.update(arm_prediction_start=arm,gripper_prediction_start=grip)
        job=dict(stage='runs',task=task,state=state,policy='ript',delay=delay,
                 prediction_start=0,protocol='fifo',lead_steps=0,repeat=0,split='screen',**c)
        job['case_id']=f"smoke_{task_key(task)}_{name}_d{delay}_a{arm}_g{grip}"
        jobs.append(job)
    launch_study(cfg,jobs,[args.gpu],'smoke_execution')
    traces=[]
    for j in jobs:
        with np.load(Path(args.output)/'runs/trajectories'/(j['case_id']+'.npz'),allow_pickle=False) as z:
            if j['delay']==0:traces.append({k:z[k].copy() for k in ('state_history','chunk_tokens','controller_goal_pos_history','controller_goal_ori_history')})
            for i,start in enumerate(z['chunk_steps']):
                length=min(8,len(z['proposed_actions'])-int(start))
                expected=z['chunk_action_predictions'][i,j['arm_prediction_start']:j['arm_prediction_start']+length].copy()
                expected[:,6]=z['chunk_action_predictions'][i,j['gripper_prediction_start']:j['gripper_prediction_start']+length,6]
                expected[:,:6]*=j['gain']
                np.testing.assert_array_equal(expected,z['proposed_actions'][start:start+length])
    for key in traces[0]:np.testing.assert_allclose(traces[0][key],traces[1][key],atol=1e-7,rtol=0)
    result={'real_model':True,'real_environment':True,'records':len(jobs),'horizon':args.horizon,
            'zero_delay_interfaces_equal':True,'actual_component_windows_verified':True,
            'research_effect_tested':False}
    atomic_json(Path(args.output)/'smoke_result.json',result)
    return result


def main():
    args=parser().parse_args()
    cfg=load_mechanism(args.config)
    if args.command=='calibrate':
        from .mechanism_prepare import calibrate
        result=calibrate(cfg,args.root)
    elif args.command=='prepare-models':
        from .mechanism_prepare import prepare_models
        result=prepare_models(cfg)
    elif args.command=='states':
        from .study_runtime import launch_study
        result=launch_study(cfg,[{'operation':'initial_states','task':t} for t in cfg['tasks']],args.gpus,'states')
    elif args.command=='smoke':
        result=smoke(cfg,args)
    elif args.command=='report':
        from .mechanism_report import report
        result=report(cfg,args.stages)
    elif args.command=='select-conditions':
        from .mechanism_selection import select_conditions
        result = select_conditions(cfg, args.screen_root, args.output)
    else:
        jobs=unique_jobs(cfg,args.stages,require_states=args.command=='run')
        if args.command=='plan':
            counts={s:len(build_mechanism(cfg,s,require_states=False)) for s in args.stages}
            existing=sum((Path(cfg['output_root'])/'runs/raw'/(j['case_id']+'.json')).exists() for j in jobs)
            cal_file = Path(cfg.get('calibration_file', ''))
            cal_required = any(j['condition_name'] in ('C4','C5') for j in jobs)
            cal_ready = not cal_required or cal_file.is_file()
            notice = ('This plan has no calibrated controls' if not cal_required else
                      'Calibration file present' if cal_ready else
                      f'Calibration file missing ({cal_file}); execute calibrate before execution.')
            result={'logical_counts':counts,'logical_total':sum(counts.values()),'unique_jobs':len(jobs),
                    'existing_files':existing,'remaining_file_count':len(jobs)-existing,
                    'calibration_required':cal_required,'calibration_ready':cal_ready,'calibration_notice':notice,
                    'default_gpus':[0,1],'research_results':False}
            atomic_json(Path(cfg['output_root'])/'plans'/('_'.join(args.stages)+'.json'),
                        {**result,'config':cfg,'jobs':jobs})
        else:
            from .study_runtime import launch_study
            result=launch_study(cfg,jobs,args.gpus,'_'.join(args.stages))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
