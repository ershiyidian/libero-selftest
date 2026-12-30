from collections import defaultdict
import numpy as np
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests
from .mechanism_prepare import write_csv, native_deadline


def difference_of_differences(native, delayed, confidence=.95):
    from .mechanism_report import interval
    native=np.asarray(native,dtype=float)
    delayed=np.asarray(delayed,dtype=float)
    if native.shape!=delayed.shape or native.ndim!=1 or not len(native):
        raise ValueError('Use matching nonempty initial-state differences')
    # Joint confidence bound for two paired differences; avoids spurious zero-width intervals on identical samples.
    level=1-(1-confidence)/2
    a,b=interval(native,level),interval(delayed,level)
    return [max(-2.,a[0]-b[1]),min(2.,a[1]-b[0])]


def success_at(row, deadline):
    return int(row['first_success_step'] is not None and row['first_success_step']<=deadline)


def model_tables(rows, destination, horizon):
    from .mechanism_report import interval
    cells=defaultdict(dict)
    for row in rows:
        key=(row['suite'],row['task_id'],row['condition'],row['arm_index'],row['gripper_index'])
        slot=cells[key].setdefault((row['policy_name'],row['delay_steps']),{})
        state=row['initial_state_id']
        if state in slot:
            raise ValueError('Aggregate continuation repeats before model-level initial-state inference')
        slot[state]=row
    comparisons=[];penalties=[];unavailable=[]
    for key,conditions in sorted(cells.items()):
        info=dict(zip(['suite','task_id','condition','arm_index','gripper_index'],key))
        present={m for m,d in conditions}
        pairs=[(m,'sft') for m in sorted(present-{'sft'})]
        if {'offset0','offset2'}<=present:
            pairs.append(('offset2','offset0'))
        if {'ript','sft_trajall'}<=present:
            pairs.append(('ript','sft_trajall'))
        delays=sorted({d for m,d in conditions})
        for model,reference in pairs:
            for delay in delays:
                if (model,delay) not in conditions or (reference,delay) not in conditions:
                    unavailable.append({**info,'model':model,'reference':reference,'delay':delay,'kind':'model_pair'})
                    continue
                a,b=conditions[(model,delay)],conditions[(reference,delay)]
                common=sorted(a.keys()&b.keys())
                if not common:
                    unavailable.append({**info,'model':model,'delay':delay,'kind':'no_common_states'})
                    continue
                for deadline in sorted({horizon,native_deadline(key[0],horizon)}):
                    diff=np.array([success_at(a[s],deadline)-success_at(b[s],deadline) for s in common])
                    wins,losses=int((diff==1).sum()),int((diff==-1).sum())
                    ci=interval(diff)
                    comparisons.append({**info,'model':model,'reference':reference,'delay':delay,
                        'deadline':deadline,'paired_initial_states':len(common),
                        'missing_model':len(b.keys()-a.keys()),'missing_reference':len(a.keys()-b.keys()),
                        'difference':float(diff.mean()),'ci95_low':ci[0],'ci95_high':ci[1],
                        'left_only':wins,'right_only':losses,
                        'paired_exact_p':float(binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.})
                if delay==0:
                    continue
                if (model,0) not in conditions or (reference,0) not in conditions:
                    unavailable.append({**info,'model':model,'delay':delay,'kind':'no_same_interface_native'})
                    continue
                na,nb=conditions[(model,0)],conditions[(reference,0)]
                four=sorted(set(common)&na.keys()&nb.keys())
                if not four:
                    unavailable.append({**info,'model':model,'delay':delay,'kind':'no_four_cell_support'})
                    continue
                for deadline in sorted({horizon,native_deadline(key[0],horizon)}):
                    native=np.array([success_at(na[s],deadline)-success_at(nb[s],deadline) for s in four])
                    late=np.array([success_at(a[s],deadline)-success_at(b[s],deadline) for s in four])
                    ci=difference_of_differences(native,late)
                    penalties.append({**info,'model':model,'reference':reference,'delay':delay,
                        'deadline':deadline,'paired_initial_states':len(four),
                        'difference_of_differences':float((native-late).mean()),
                        'ci95_low':ci[0],'ci95_high':ci[1],
                        'interval_method':'joint_exact_bounds_of_paired_differences',
                        'training_path_identified':False})
    if comparisons:
        adjusted=multipletests([r['paired_exact_p'] for r in comparisons],method='holm')[1]
        for row,value in zip(comparisons,adjusted):
            row['holm_p_for_model_report_family']=float(value)
    write_csv(destination/'model_pairs.csv',comparisons)
    write_csv(destination/'delay_penalties.csv',penalties)
    write_csv(destination/'unavailable_model_contrasts.csv',unavailable)
    return {'model_comparisons':len(comparisons),'delay_penalties':len(penalties),
            'unavailable_model_contrasts':len(unavailable)}
