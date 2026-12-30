"""Explicit specifications for matched continuations."""
from dataclasses import asdict,dataclass
from pathlib import Path
import json
import yaml
from ..config import load_config

@dataclass(frozen=True)
class ForkSpec:
    config:str
    output_dir:str
    checkpoint:str='ript'
    trigger:str='fixed'
    event_object:str|None=None
    cuts:tuple[int,...]=(20,)
    offset:int=0
    repeats:int=2
    proposals:int=2
    candidates:tuple[str,...]=('continue','replan','consistent')
    conditions:tuple[str,...]=('nominal','delay_two')
    waits:tuple[int,...]=(0,)
    prefix_limit:int=40
    seed:int=917
    split:str='development'
    followup_steps:int|None=None
    deduplicate:bool=False
    record_objects:bool=False
    phase_gap:int=8
    phase_common_randomness:bool=True
    dwell_steps:int=5
    command_semantics:str='raw'
    record_control:bool=False

    def serializable(self):return json.loads(json.dumps(asdict(self)))


def load_spec(path):
    path=Path(path).expanduser().resolve();raw=yaml.safe_load(path.read_text())
    if not isinstance(raw,dict):raise ValueError('Expected a fork YAML mapping')
    for key in ('config','output_dir'):raw[key]=str((path.parent/Path(raw[key]).expanduser()).resolve())
    for key in ('cuts','candidates','conditions','waits'):
        if key in raw:raw[key]=tuple(raw[key])
    spec=ForkSpec(**raw);cfg=load_config(spec.config);cfg.checkpoint(spec.checkpoint)
    if spec.trigger not in {'fixed','first_contact','paired_contact','paired_phase','first_lift','success'}:raise ValueError('Invalid trigger')
    for key in ('repeats','proposals','prefix_limit'):
        if type(getattr(spec,key)) is not int or getattr(spec,key)<1:raise ValueError(f'{key} must be positive')
    for key,minimum in (('cuts',1),('waits',0)):
        values=getattr(spec,key)
        if not values or len(set(values))!=len(values) or any(type(x) is not int or x<minimum for x in values):
            raise ValueError(f'{key} must contain distinct supported integers')
    if max(spec.waits)>16:raise ValueError('Initial study permits at most 16 decision-delay cycles')
    if spec.trigger=='success' and (spec.followup_steps is None or spec.followup_steps<1):
        raise ValueError('Post-success experiments need explicit follow-up duration')
    if spec.trigger!='success' and spec.followup_steps is not None:raise ValueError('Separate task success from post-success follow-up')
    if spec.trigger=='success' and set(spec.candidates)-{'continue','hold','release','dwell_hold','hold_target','dwell_hold_target'}:raise ValueError('Persistence experiment compares natural continuation, hold and release')
    if spec.trigger=='success' and spec.waits!=(0,):raise ValueError('Persistence follow-up uses no extra decision delay')
    allowed={'continue','replan','replan_aligned','arrival','consistent','hold','release','dwell_hold','backtrack','arm_only','gripper_only','arm_quarter','arm_half','proposal_sft','proposal_ript','hold_target','dwell_hold_target'}
    if not spec.candidates or len(set(spec.candidates))!=len(spec.candidates) or set(spec.candidates)-allowed:raise ValueError('Invalid candidate set')
    if spec.trigger=='success' and spec.deduplicate:raise ValueError('Persistence strategies differ after the first eight commands; keep all strategies')
    if any(type(x) is not bool for x in (spec.deduplicate,spec.record_objects,spec.phase_common_randomness)):raise ValueError('Recording and deduplication switches must be booleans')
    if type(spec.phase_gap) is not int or spec.phase_gap < 1 or spec.phase_gap % cfg.executed_actions_per_chunk:
        raise ValueError('phase_gap must be a positive multiple of the execution window')
    if type(spec.dwell_steps) is not int or spec.dwell_steps < 1:raise ValueError('dwell_steps must be positive')
    if {'dwell_hold','dwell_hold_target'} & set(spec.candidates) and spec.trigger != 'success':raise ValueError('Online dwell is a post-success control')
    if spec.command_semantics not in {'raw','panda_sign'} or type(spec.record_control) is not bool:raise ValueError('Invalid command interpretation or control recording switch')
    if spec.command_semantics=='panda_sign' and not spec.record_control:raise ValueError('Effective-command studies record runtime actuator state')
    if not spec.conditions or len(set(spec.conditions))!=len(spec.conditions):raise ValueError('Distinct conditions required')
    if spec.trigger=='success' and type(spec.followup_steps) is not int:raise ValueError('Follow-up duration is an integer control-step count')
    if set(spec.conditions)-{c.name for c in cfg.conditions}:raise ValueError('Source conditions unavailable')
    if spec.split not in {'development','train','validation','test'}:raise ValueError('Specify the dataset split')
    if cfg.executed_actions_per_chunk!=8 or max(c.delay_steps for c in cfg.conditions)>8:raise ValueError('Fork prototype uses H8 and at most eight pending commands')
    if spec.record_objects and not cfg.recording.objects:
        raise ValueError('Suffix object recording requires an object-enabled source environment configuration')
    if not cfg.recording.full_plans or not cfg.recording.state_history:raise ValueError('Source must record full_plans and state_history')
    if any(i.mode!='none' for i in cfg.interventions):raise ValueError('Fork sources must use free sampling')
    if type(spec.offset) is not int or spec.offset<0:raise ValueError('offset must be nonnegative')
    return spec


def normalized_spec(value):
    result = dict(value)
    for key, default in (('deduplicate', False), ('record_objects', False), ('phase_gap', 8), ('dwell_steps', 5), ('phase_common_randomness', True), ('command_semantics', 'raw'), ('record_control', False)):
        result.setdefault(key, default)
    return result
