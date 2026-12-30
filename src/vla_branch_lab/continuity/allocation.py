"""Matched supervision budgets without changing labels or collecting new rollouts."""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import itertools
import numpy as np
from .cache import read_cache
from .fragments import _take, _publish, _indices, demo_key
from .sampling import stratum, state_key, sampling_probabilities, teacher_schedule, exposure_rows
from ..io import atomic_json, write_csv


def pool_units(rows):
    pools = defaultdict(list); seen = set()
    for i,r in enumerate(rows):
        for j,original in enumerate(_indices(r)):
            identity = (*demo_key(r), original)
            if identity in seen: raise ValueError('Repeated original teacher chunk identity')
            seen.add(identity); pools[stratum(r)].append((i,j))
    if not pools: raise ValueError('No successful teacher supervision exists in this pool')
    return dict(sorted(pools.items()))


def select_units(rows, quotas, strategy, data_seed=0):
    if strategy not in ('breadth','depth','random'):
        raise ValueError('strategy must be breadth, depth, or random')
    pools = pool_units(rows)
    if set(quotas) != set(pools):
        raise ValueError('Quotas must explicitly cover each observed task/condition stratum')
    for d,n in quotas.items():
        if type(n) is not int or not 0 < n <= len(pools[d]):
            raise ValueError(f'Invalid quota for {d}: {n}, available {len(pools[d])}')
    rng = np.random.default_rng(data_seed); result=[]
    for d,pool in pools.items():
        if strategy == 'random':
            result.extend(pool[int(i)] for i in rng.choice(len(pool),quotas[d],replace=False))
            continue
        by_state=defaultdict(list)
        for i,j in pool: by_state[state_key(rows[i])].append((i,j))
        names=sorted(by_state)
        names=[names[int(i)] for i in rng.permutation(len(names))]
        buckets=[]
        for name in names:
            units=by_state[name]
            buckets.append([units[int(i)] for i in rng.permutation(len(units))])
        if strategy=='depth':
            ordered=list(itertools.chain.from_iterable(buckets))
        else:
            ordered=[u for layer in itertools.zip_longest(*buckets) for u in layer if u is not None]
        result.extend(ordered[:quotas[d]])
    return sorted(result)


def prepare_allocations(source, output, cap_per_stratum=8, data_seed=0):
    """Use one quota rule for all three views: min(cap, available in each stratum).

    No replacement or transfer of a scarce stratum's quota to another task. This
    matches supervised data volume, not the cost of collecting the common pool.
    """
    if type(cap_per_stratum) is not int or cap_per_stratum<1 or type(data_seed) is not int or data_seed<0:
        raise ValueError('Use a positive cap and a nonnegative integer dataset seed')
    source,output=Path(source).resolve(),Path(output).resolve()
    saved,rows,anchors,states=read_cache(source); pools=pool_units(rows)
    quotas={d:min(cap_per_stratum,len(units)) for d,units in pools.items()}; results={}
    for strategy in ('breadth','depth','random'):
        selected=defaultdict(list)
        for i,j in select_units(rows,quotas,strategy,data_seed): selected[i].append(j)
        chosen=[_take(rows[i],js) for i,js in sorted(selected.items())]
        definition={'kind':'matched_supervision_allocation','strategy':strategy,'data_seed':data_seed,
                    'cap_per_stratum':cap_per_stratum,
                    'quota_rule':'min(cap, observed successful pool size), identical across strategies',
                    'strata':[{'suite':d[0],'task_id':d[1],'condition':d[2],
                               'available_chunks':len(pools[d]),'quota':quotas[d],
                               'available_state_clusters':len({state_key(rows[i]) for i,j in pools[d]})}
                              for d in pools],
                    'selection_unit':'unique chunk; selected chunks need not form an executable trajectory',
                    'cost_boundary':'shared complete-teacher pool; zero new environment interactions for selection'}
        results[strategy]=_publish(source,output/f'{strategy}_d{data_seed:03d}',saved,chosen,anchors,states,definition)
    atomic_json(output/f'budget_d{data_seed:03d}.json',{'resolved_total_chunks':sum(quotas.values()),
                'cap_per_stratum':cap_per_stratum,'data_seed':data_seed,'strategies':results,
                'interpretation':'Support allocation differs; the training sampler is specified separately.'})
    return results


def describe_views(roots, output, sampling_unit='stratum_chunk', seeds=(0,1,2), updates=200, batch_size=8):
    """Quantify the actual tensors changed, and their mass under the chosen sampler."""
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    all_sets={};all_mass={};population=[];exposure=[]
    for path in map(Path,roots):
        _,rows,anchors,_=read_cache(path);p=sampling_probabilities(rows,sampling_unit)
        mass={};arrays={}
        for i,r in enumerate(rows):
            for j,original in enumerate(_indices(r)):
                k=(*demo_key(r),original)
                if k in mass:raise ValueError('Duplicate supervised unit in view')
                mass[k]=float(p[i][j]);arrays[k]=(r['context'][j],r['tokens'][j])
        name=str(path.resolve());all_sets[name]=set(mass);all_mass[name]=(mass,arrays)
        population.append({'root':name,'sampling_unit':sampling_unit,'demonstrations':len(rows),
                           'state_clusters':len({state_key(r) for r in rows}),
                           'unique_chunks':len(mass),'anchor_contexts':sum(len(a['tokens']) for a in anchors)})
        for seed in seeds:
            schedule=teacher_schedule(rows,updates,batch_size,int(seed),sampling_unit)
            exposure.extend({'root':name,'optimizer_seed':int(seed),**item}
                            for item in exposure_rows(rows,schedule,sampling_unit))
    overlaps=[]
    for a,b in itertools.combinations(all_sets,2):
        common=all_sets[a]&all_sets[b];ma,aa=all_mass[a];mb,ab=all_mass[b]
        for k in common:
            if not all(np.array_equal(x,y) for x,y in zip(aa[k],ab[k])):
                raise ValueError('Shared original chunk has different supervised tensors')
        overlaps.append({'a':a,'b':b,'intersection':len(common),'union':len(all_sets[a]|all_sets[b]),
                         'mass_of_common_in_a':sum(ma[k] for k in common),
                         'mass_of_common_in_b':sum(mb[k] for k in common),
                         'identical_support':all_sets[a]==all_sets[b]})
    write_csv(output/'population.csv',population);write_csv(output/'overlap.csv',overlaps)
    write_csv(output/'exposure.csv',exposure)
    atomic_json(output/'description.json',{'sampling_unit':sampling_unit,'teacher_draws_per_seed':updates*batch_size,
                'optimizer_seeds':list(seeds),'views':population,
                'cost_note':'Unique supervision and training draws are not teacher acquisition steps.'})
    return {'population':population,'overlap':overlaps}
