"""Command-time attribution for finite teacher hand-backs.

Labels describe whose commands are active, not who causally deserves success.
Step indices in stored command arrays are zero-based; completion steps are
one-based. A two-step FIFO after return at index 64 delays the first receiver
command until completion boundary 67, not 66.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from ..io import atomic_json, write_csv

SOURCE, TEACHER, STUDENT = 0, 1, 2
ROLE_NAMES = {SOURCE:'rollin_pending', TEACHER:'teacher', STUDENT:'student_or_trained_receiver'}


def command_roles(steps, initial_role, return_step=None, delay_steps=0, delay_scope='all'):
    if type(steps) is not int or steps < 1 or type(delay_steps) is not int or delay_steps < 0:
        raise ValueError('Positive recorded steps and a nonnegative FIFO length are required')
    if initial_role not in (TEACHER, STUDENT):
        raise ValueError('Initial suffix role must be teacher or student/receiver')
    if return_step is not None and (type(return_step) is not int or not 0 <= return_step < steps):
        raise ValueError('Actual return must be an observed command boundary')
    scopes = {'all':np.ones(7,bool), 'arm':np.array([1]*6+[0],bool),
              'gripper':np.array([0]*6+[1],bool)}
    if delay_scope not in scopes:
        raise ValueError('Unknown FIFO scope')
    issued = np.full(steps, initial_role, dtype=np.uint8)
    if return_step is not None:
        issued[return_step:] = STUDENT
    applied = np.repeat(issued[:,None], 7, axis=1)
    if delay_steps:
        lagged = np.full(steps, SOURCE, dtype=np.uint8)
        if delay_steps < steps:
            lagged[delay_steps:] = issued[:-delay_steps]
        applied[:,scopes[delay_scope]] = lagged[:,None]
    return issued, applied


def describe(row, method, spec):
    n = int(row['steps'])
    finite = 'teacher_chunks' in method
    initial_name = spec['teacher'] if finite else method['initial']
    # Teacher==student self-control still has two roles but one identical actor.
    initial_role = TEACHER if finite or (initial_name == spec['teacher'] and method['name'] != 'student') else STUDENT
    returned = row.get('actual_return_step') if finite else None
    if returned is not None: returned = int(returned)
    issued, applied = command_roles(n, initial_role, returned,
                                   int(row.get('delay_steps',0)),row.get('delay_scope','all'))
    any_student = np.flatnonzero(np.any(applied == STUDENT, axis=1))
    all_student = np.flatnonzero(np.all(applied == STUDENT, axis=1))
    success = row.get('first_success_local_step')
    if bool(row['success']) != (success is not None):
        raise ValueError('Success and first-success boundary disagree')
    if success is not None and not 1 <= int(success) <= n:
        raise ValueError('Success is outside the observed suffix')
    active = sorted(set(map(int,applied[int(success)-1]))) if success is not None else []
    if success is None:
        group = 'not_successful'
    elif active == [TEACHER]:
        group = 'teacher_before_return' if returned is None or int(success) <= returned else 'committed_teacher_tail'
    elif STUDENT in active:
        group = 'receiver_commands_active' if active == [STUDENT] else 'mixed_receiver_and_committed_commands'
    else:
        group = 'rollin_or_mixed_teacher_pending'
    fields = {'success_timing_group':group, 'success_command_roles':[ROLE_NAMES[i] for i in active],
              'first_student_applied_step':int(any_student[0])+1 if len(any_student) else None,
              'first_all_student_applied_step':int(all_student[0])+1 if len(all_student) else None,
              'teacher_completed_before_return':bool(success is not None and initial_role==TEACHER and
                  (returned is None or int(success)<=returned)),
              'student_command_executed_before_success':bool(success is not None and len(any_student) and
                  int(any_student[0])+1 <= int(success)),
              'initial_suffix_policy':initial_name,
              'handback_receiver_policy':method.get('return_to',spec['student']) if finite else None,
              'attribution_basis':'command timing, not causal credit', 'completion_step_indexing':'one_based'}
    arrays = {'proposed_policy_roles':issued, 'applied_policy_roles':applied}
    return fields, arrays


def report(root, output):
    from .bursts import read_results
    root, output = Path(root).resolve(), Path(output).resolve()
    saved, rows = read_results(root)
    methods = {m['name']:m for m in saved['spec']['methods']}
    result=[]
    for row in rows:
        # Older records carry delay metadata already; no raw needed to derive schedule.
        fields, _ = describe(row, methods[row['method']], saved['spec'])
        result.append({**{k:row[k] for k in ('job_id','prefix_id','method','task_id','state_id',
                                            'condition','repeat','suffix_seed','success','steps')}, **fields})
    df=pd.DataFrame(result)
    counts=[]
    for (method,condition),part in df.groupby(['method','condition']):
        denominator=len(part)
        for name,number in part.success_timing_group.value_counts().items():
            counts.append({'method':method,'condition':condition,'timing_group':name,'count':int(number),
                           'all_attempts':denominator,'fraction_of_all_attempts':float(number/denominator)})
    write_csv(output/'episodes.csv',result);write_csv(output/'timing_counts.csv',counts)
    atomic_json(output/'definition.json',{'steps':'Completion boundaries are one-based; return_step is a zero-based command index.',
                'roles':ROLE_NAMES,'denominator':'All planned attempts in each method/condition, including failures.',
                'meaning':'Timing only. New commands active does not establish exclusive causal credit.',
                'source_run':str(root)})
    return counts


def recipient_effects(root, output, draws=10000):
    """Two predeclared comparisons on the SAME physical prefixes and suffix seeds."""
    from .bursts import read_results
    from .deadlines import cluster_estimate
    _, rows = read_results(Path(root).resolve())
    pairs = [('crop_direct', 'student'), ('teacher4_crop', 'teacher_4')]
    keyed = {}
    for row in rows:
        key = (row['prefix_id'], row['repeat'])
        method = keyed.setdefault(row['method'], {})
        if key in method:
            raise ValueError('Duplicate recipient/prefix/repeat')
        method[key] = row
    results, cases = [], []
    for treated, control in pairs:
        if treated not in keyed or control not in keyed:
            raise ValueError(f'Recipient comparison requires {treated} and {control}')
        a, b = keyed[treated], keyed[control]
        if not a or a.keys() != b.keys():
            raise ValueError('Recipient comparisons require the same prefixes and repeats')
        paired = []
        for key in sorted(a):
            x, y = a[key], b[key]
            for field in ('suite', 'task_id', 'state_id', 'condition', 'suffix_seed'):
                if x[field] != y[field]:
                    raise ValueError(f'Recipient pair differs in {field}')
            paired.append({'comparison':f'{treated}-vs-{control}', 'prefix_id':key[0],
                'repeat':key[1], 'suffix_seed':x['suffix_seed'],
                'task_key':f"{x['suite']}:{x['task_id']}", 'state_id':x['state_id'],
                'condition':x['condition'], 'gain':float(x['success'])-float(y['success']),
                'treated_success':float(x['success']), 'control_success':float(y['success'])})
        cases.extend(paired)
        frame = pd.DataFrame(paired)
        for condition, group in frame.groupby('condition', sort=True):
            stat = cluster_estimate(group, 'gain', draws)
            results.append({'comparison':f'{treated}-vs-{control}', 'condition':condition,
                **stat, 'wins':int((group.gain>0).sum()), 'losses':int((group.gain<0).sum()),
                'ties':int((group.gain==0).sum()),
                'scope':'one fixed trained seed; task-fixed initial-state clusters; no causal credit attribution'})
    output = Path(output).resolve()
    write_csv(output/'recipient_effects.csv',results)
    write_csv(output/'recipient_case_effects.csv',cases)
    return results
