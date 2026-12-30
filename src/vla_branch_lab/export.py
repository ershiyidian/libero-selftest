"""Byte-bounded exports prioritize complete summaries and small diagnostic arrays."""
from __future__ import annotations
from collections import defaultdict, deque
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile
import zlib
import numpy as np
from .io import read_json

DEFAULT_MAX_BYTES = 300_000_000
TEXT_EXT = {'.py','.md','.txt','.yaml','.yml','.toml','.json','.jsonl','.csv','.sh','.log'}
SOURCE_TOP = {'src','tests','configs','scripts','requirements','docs','logs','outputs','cache','external'}
EXCLUDED = {'.git','.venv','venv','__pycache__','.pytest_cache','build','dist','expert_handoff','node_modules','huggingface'}


def input_files(root: Path, include_videos: bool, representative: bool = False):
    files = []
    for directory, dirs, names in os.walk(root, followlinks=False):
        parent = Path(directory)
        dirs[:] = sorted(n for n in dirs if n not in EXCLUDED and
                         not n.startswith(('vla-stage-','vla-export-','.')) and not n.endswith('.egg-info') and
                         not (parent/n).is_symlink() and (parent != root or n in SOURCE_TOP))
        for name in sorted(names):
            path = parent/name; rel = path.relative_to(root)
            if path.is_symlink() or name.startswith('.') or name.lower() in {'credentials.json','secrets.json','token.json'}:
                continue
            if path.suffix not in TEXT_EXT | {'.npz','.mp4','.png','.jpg','.svg'} and name != 'LICENSE':
                continue
            if rel.parts[0] == 'external' and path.suffix not in TEXT_EXT:
                continue
            if path.suffix == '.mp4' and not include_videos:
                continue
            status = path.stat()
            files.append((path, rel, status.st_size, status.st_mtime_ns))
    return files


def role(path, rel):
    if path.suffix == '.mp4':
        return 'video'
    if path.suffix == '.npz' and path.parent.name in {'trajectories','suffix_traces'}:
        return 'trajectory'
    if rel.parts[0] in {'outputs','logs'} and path.suffix in {'.png','.jpg','.svg','.log'}:
        return 'display_or_log'
    return 'required'


def payload(path, compact, summary_contacts):
    omitted = []
    if path.suffix == '.json':
        value = read_json(path)
        if summary_contacts and path.parent.name in {'episodes','outcomes','enrichment','enrichment_control'} and isinstance(value,dict) and 'contact_events' in value:
            value = dict(value); value.pop('contact_events'); omitted = ['contact_events']
            value['export_omitted_fields'] = sorted(set(value.get('export_omitted_fields', [])) | set(omitted))
            value['export_note'] = 'Summary copy; detailed contacts remain in the original server JSON.'
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',',':')).encode(), omitted
    if compact and path.suffix == '.npz' and path.parent.name == 'trajectories':
        with np.load(path, allow_pickle=False) as data:
            omitted = [k for k in data.files if k in {'chunk_contexts', 'student_contexts'}]
            if not omitted:
                return path.read_bytes(), []
            arrays = {k:data[k] for k in data.files if k not in omitted}
            buffer = io.BytesIO(); np.savez_compressed(buffer, **arrays)
        return buffer.getvalue(), omitted
    return path.read_bytes(), omitted


def execution_record(path: Path, rel: Path) -> dict:
    """Associate numerical trajectories using their actual record schema."""
    run = rel.parent.parent
    is_suffix = path.parent.name == 'suffix_traces'
    folder = 'outcomes' if is_suffix else 'episodes'
    location = path.parent.parent / folder / (path.stem + '.json')
    values = read_json(location) if location.is_file() else {}
    if is_suffix and values.get('prefix_id'):
        prefix = path.parent.parent / 'prefixes' / (values['prefix_id'] + '.json')
        if prefix.is_file():
            values = {**read_json(prefix), **values}
    return {**values, 'run': run.as_posix(),
            'record_kind': 'suffix' if is_suffix else 'episode',
            'summary_exists': location.is_file()}


def summary_entry(source: Path, rel: Path, root: Path) -> dict:
    is_suffix = source.parent.name == 'outcomes'
    row = read_json(source)
    run = rel.parent.parent
    folder = 'suffix_traces' if is_suffix else 'trajectories'
    trajectory = run / folder / (source.stem + '.npz')
    linked = execution_record(root / trajectory, trajectory)
    video = run / 'videos' / (source.stem + '.mp4')
    return {
        'run': run.as_posix(), 'episode_id': source.stem, 'record_id': source.stem,
        'record_kind': 'suffix' if is_suffix else 'episode',
        'record': rel.as_posix(), 'trajectory': trajectory.as_posix(),
        'trajectory_exists': (root / trajectory).is_file(),
        'video': video.as_posix() if (root / video).is_file() else None,
        'prefix_id': row.get('prefix_id'), 'candidate': row.get('candidate_name', row.get('candidate')),
        'method': row.get('method'), 'initial_policy': row.get('initial_policy'),
        'receiver_policy': row.get('receiver_policy', row.get('receiver')),
        'requested_switch_step': row.get('requested_switch_step'), 'actual_switch_step': row.get('actual_switch_step'),
        'sampling_phase': row.get('phase'), 'context_checkpoint': row.get('context_checkpoint'),
        'source_run': linked.get('source_run'), 'parent_episode': linked.get('source_episode', linked.get('parent_episode')),
        'task_id': linked.get('task_id'), 'state_id': linked.get('state_id'),
        'condition': linked.get('condition'), 'success': row.get('success'),
        'proposal_id':linked.get('proposal_id'), 'proposal_seed':linked.get('proposal_seed'),
        'continuation_seed':row.get('suffix_seed'), 'origin_prefix':linked.get('origin_prefix'),
        'proposal_checkpoint':linked.get('proposal_checkpoint'),
        'continuation_checkpoint':linked.get('continuation_checkpoint'),
        'command_semantics':linked.get('command_semantics'),
        'success_timing_group':row.get('success_timing_group'),
        'first_student_applied_step':row.get('first_student_applied_step'),
        'first_all_student_applied_step':row.get('first_all_student_applied_step'),
        'handback_receiver_policy':row.get('handback_receiver_policy'),
        'reused_from':row.get('reused_from'),
        'declared_new_environment_interactions':row.get('new_environment_interactions'),
    }


def balanced_order(files, seed):
    groups = defaultdict(list)
    for item in files:
        path,rel,*_ = item
        values = execution_record(path, rel)
        key = (str(rel.parent.parent),) + tuple(str(values.get(k)) for k in
                 ('record_kind','method','checkpoint','condition','intervention','candidate_name','candidate','receiver','phase','task_id','success'))
        groups[key].append(item)
    rng = np.random.default_rng(seed); queues = []
    for key in sorted(groups):
        members = groups[key]; queues.append(deque(members[i] for i in rng.permutation(len(members))))
    result = []
    while any(queues):
        for i in rng.permutation(len(queues)):
            if queues[i]: result.append(queues[i].popleft())
    return result


SAFETY_MARGIN_BYTES = 2_000_000
ENTRY_CENTRAL_DIR_BYTES = 120
ENTRY_COMPRESSED_FILE_BYTES = 12
ENTRY_COMPRESSED_EPISODE_BYTES = 15
CONSERVATIVE_BASE_RESERVE = 8192
CONSERVATIVE_EPISODE_BYTES = 800


def estimate_tail_reserve(files, episodes):
    tight = len(files)*(ENTRY_CENTRAL_DIR_BYTES+ENTRY_COMPRESSED_FILE_BYTES) + len(episodes)*ENTRY_COMPRESSED_EPISODE_BYTES + SAFETY_MARGIN_BYTES
    conservative = CONSERVATIVE_BASE_RESERVE + sum(5*len(str(x[1]).encode())+640 for x in files) + len(episodes)*CONSERVATIVE_EPISODE_BYTES
    return min(conservative, tight)


def build_bundle(root, output, max_bytes=DEFAULT_MAX_BYTES, include_videos=True,
                 compact=False, representative=False, summary_contacts=False, selection_seed=917, retain_runs=(), retain_files=(), optional_array_roots=()):
    root,output = Path(root).expanduser().resolve(),Path(output).expanduser().resolve()
    if not (root/'src/vla_branch_lab').is_dir():
        raise ValueError('Select the actual project root')
    if type(max_bytes) is not int or not 0 < max_bytes <= DEFAULT_MAX_BYTES:
        raise ValueError(f'max_bytes must be in [1, {DEFAULT_MAX_BYTES}]')
    optional_arrays=[]
    for name in optional_array_roots:
        directory=(root/Path(name)).resolve()
        if not directory.is_relative_to(root/'outputs') or not directory.is_dir():
            raise ValueError('Optional archive-array scopes must be existing output directories')
        optional_arrays.append(directory)
    retained=[]
    for name in retain_runs:
        run=(root/Path(name)).resolve()
        if not run.is_relative_to(root/'outputs') or not run.is_dir():
            raise ValueError('Retained runs must be existing directories under project outputs')
        retained.append(run)
    explicit = set()
    for name in retain_files:
        path = (root / Path(name)).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise FileNotFoundError(f'Explicit learning evidence must exist inside the project: {path}')
        if path.suffix not in TEXT_EXT | {'.npz', '.pth'}:
            raise ValueError('Only numerical learning evidence and prior-only weights can be explicitly retained')
        if path.suffix == '.pth':
            import torch
            item = torch.load(path, map_location='cpu', weights_only=True)
            if item.get('format') != 'quest_prior_only_v1':
                raise ValueError('Export a prior-only checkpoint before adding weights to the 300 MB bundle')
        explicit.add(path)
    parent_dependencies=set()
    # A selected teacher suffix needs the physical source history as well.
    for path in list(explicit):
        if path.parent.name != 'suffix_traces' or path.suffix != '.npz':
            continue
        row = read_json(path.parent.parent / 'outcomes' / (path.stem + '.json'))
        prefix = read_json(path.parent.parent / 'prefixes' / (row['prefix_id'] + '.json'))
        source = Path(prefix['source_run']).expanduser()
        source = (root / source).resolve() if not source.is_absolute() else source.resolve()
        if not source.is_relative_to(root):
            raise ValueError('Restore source paths on the server before exporting teacher evidence')
        for folder, suffix in (('episodes', '.json'), ('trajectories', '.npz')):
            dependency = source / folder / (prefix['source_episode'] + suffix)
            if not dependency.is_file():
                raise FileNotFoundError(f'Teacher evidence needs its parent history: {dependency}')
            parent_dependencies.add(dependency)
    for run in retained:
        for path in (run/'prefixes').glob('*.json'):
            prefix=read_json(path)
            if 'source_run' not in prefix or 'source_episode' not in prefix:continue
            source=Path(prefix['source_run']).expanduser()
            source=(root/source).resolve() if not source.is_absolute() else source.resolve()
            if not source.is_relative_to(root/'outputs'):
                raise ValueError('Retained prefix source is outside this project; export on the original server or explicitly restore its paths: '+str(source))
            for directory,suffix in (('episodes','.json'),('trajectories','.npz')):
                parent=source/directory/(prefix['source_episode']+suffix)
                if not parent.is_file():raise FileNotFoundError('Retained prefix requires its original parent: '+str(parent))
                parent_dependencies.add(parent)
    def pinned(path):
        return path in explicit or path in parent_dependencies or any(path.is_relative_to(run) for run in retained)
    files = input_files(root,include_videos); episodes=[]; groups=defaultdict(list)
    present = {item[0] for item in files}
    for path in sorted(explicit | parent_dependencies):
        if path not in present:
            st = path.stat()
            files.append((path, path.relative_to(root), st.st_size, st.st_mtime_ns))
    for source,rel,_,_ in files:
        if source.parent.name in {'episodes', 'outcomes'} and source.suffix == '.json':
            episodes.append(summary_entry(source, rel, root))
    def export_role(path,rel):
        kind=role(path,rel)
        if (kind=='required' and path.suffix=='.npz' and not pinned(path)
                and any(path.is_relative_to(folder) for folder in optional_arrays)):
            return 'archive_array'
        return kind
    for item in files: groups[export_role(item[0],item[1])].append(item)
    pinned_raw=[x for x in groups['trajectory'] if pinned(x[0])]
    optional=balanced_order([x for x in groups['trajectory'] if not pinned(x[0])],selection_seed)+sorted(groups['archive_array'],key=lambda item:(item[2],str(item[1])))+groups['display_or_log']+groups['video']
    for row in episodes:
        if pinned(root/row['record']) and not row['trajectory_exists']:
            raise FileNotFoundError('Retained mechanism outcome lacks its original numerical trace: '+row['trajectory'])
    reserve=estimate_tail_reserve(files,episodes)
    selected=set(); entries=[]; output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='vla-export-') as temp:
        temporary=Path(temp)/'bundle.zip'
        with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
            for source,rel,size,modified in groups['required']+pinned_raw+optional:
                kind=export_role(source,rel); required=kind=='required' or not representative or (kind=='trajectory' and pinned(source))
                name='project/'+rel.as_posix(); reason=None; omitted=[]
                if kind=='video':
                    trace_folder='suffix_traces' if (source.parent.parent/'outcomes'/(source.stem+'.json')).is_file() else 'trajectories'
                    matching=rel.parent.parent/trace_folder/(source.stem+'.npz')
                    if (root/matching).is_file() and str(matching) not in selected:
                        reason='matching numerical trajectory not selected'
                if reason is None:
                    data,omitted=payload(source,compact and not pinned(source),summary_contacts and source not in parent_dependencies)
                    compressed_size=len(data) if source.suffix=='.npz' else len(zlib.compress(data,9))
                    cost=compressed_size+256+2*len(name.encode())
                    if archive.fp.tell()+cost+reserve>max_bytes: reason='byte budget'
                if required and reason is not None:
                    raise ValueError('Required evidence exceeds byte budget; use --summary-contacts or an explicitly smaller run collection. Source files remain unchanged.')
                if reason is None:
                    archive.writestr(name,data,compress_type=zipfile.ZIP_STORED if source.suffix=='.npz' else zipfile.ZIP_DEFLATED)
                    selected.add(str(rel))
                status=source.stat()
                if status.st_size!=size or status.st_mtime_ns!=modified:
                    raise RuntimeError(f'Source changed while exporting: {source}; stop writers first')
                entries.append({'path':str(rel),'role':kind,'source_bytes':size,'included':reason is None,
                                'retained_run_priority':pinned(source),'omission_reason':reason,'omitted_npz_members':omitted if source.suffix=='.npz' else [],
                                'omitted_json_fields':omitted if source.suffix=='.json' else []})
            for row in episodes:
                row['trajectory_included']=row['trajectory'] in selected
                row['video_included']=row['video'] in selected
            metadata={'created_utc':datetime.now(timezone.utc).isoformat(),'source_root':str(root),
                      'input_files':len(files),'included_files':len(selected),'episode_records':sum(e['record_kind']=='episode' for e in episodes),
                      'suffix_outcome_records':sum(e['record_kind']=='suffix' for e in episodes),
                      'total_execution_records':len(episodes),
                      'records_with_explicit_reuse':sum(e['reused_from'] is not None for e in episodes),
                      'records_without_reuse_marker':sum(e['reused_from'] is None for e in episodes),
                      'record_counts_are_not_counts_of_independent_physical_executions':True,
                      'fully_retained_run_paths':[str(x.relative_to(root)) for x in retained],
                      'explicit_learning_evidence': sorted(str(x.relative_to(root)) for x in explicit),
                      'prior_only_checkpoints':sum(x.suffix == '.pth' for x in explicit),
                      'retained_parent_dependency_paths':sorted(str(x.relative_to(root)) for x in parent_dependencies),
                      'all_existing_episode_summaries_included':all(x['record'] in selected for x in episodes if x['record_kind']=='episode'),
                      'all_existing_execution_summaries_included':all(x['record'] in selected for x in episodes),
                      'trajectory_npz_files':sum(e['included'] and e['role']=='trajectory' for e in entries),
                      'other_npz_files':sum(e['included'] and e['role']!='trajectory' and e['path'].endswith('.npz') for e in entries),
                      'video_files':sum(e['included'] and e['role']=='video' for e in entries),
                      'episodes_missing_trajectory':sum(not e['trajectory_exists'] for e in episodes if e['record_kind']=='episode'),
                      'suffix_outcomes_missing_trajectory':sum(not e['trajectory_exists'] for e in episodes if e['record_kind']=='suffix'),
                      'execution_records_missing_trajectory':sum(not e['trajectory_exists'] for e in episodes),
                      'all_existing_trajectory_files_included':all(e['trajectory_included'] for e in episodes if e['trajectory_exists']),
                      'representative':representative,'selection_seed':selection_seed,
                      'selection_rule':'Random order within full-run/record-kind/model/condition/intervention/candidate/task/outcome; round-robin strata then byte budget',
                      'raw_sample_is_self_weighting':False,'compact':compact,'summary_contacts':summary_contacts,
                      'cached_training_contexts_preserved':not any(e['role']=='archive_array' and not e['included'] for e in entries),
                      'optional_archive_array_roots':[str(x.relative_to(root)) for x in optional_arrays],
                      'explicit_learning_arrays_preserved':all(str(x.relative_to(root)) in selected for x in explicit if x.suffix=='.npz'),
                      'optional_trajectory_contexts_preserved':not compact,'contains_large_model_checkpoints':False,
                      'small_npz_scorers_preserved_as_required_inputs':not optional_arrays,
                      'maximum_archive_bytes':max_bytes}
            for name,value in [('metadata.json',metadata),('episodes.json',episodes),('files.json',entries)]:
                archive.writestr('package/'+name,json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':')))
            archive.writestr('package/README.md','# Result handoff\n\nActual coverage is in metadata.json, episodes.json and files.json.\n'
                'All discovered episode and suffix summaries and explicitly retained arrays are required. Archived arrays are optional only in the named scopes in metadata. Optional files are not a self-weighting sample.\n'
                'Use complete summaries for success statistics. Omitted contact details/contexts remain on the source server.\n'
                'No source files, results or success labels were changed by export.\n')
        actual=temporary.stat().st_size
        if actual>max_bytes:raise ValueError(f'Final archive exceeds {max_bytes} bytes; destination unchanged')
        with zipfile.ZipFile(temporary) as archive:
            bad=archive.testzip()
            if bad:raise ValueError(f'Invalid exported member: {bad}')
        with tempfile.NamedTemporaryFile(dir=output.parent,prefix='.vla-export-',delete=False) as stream:
            sibling=Path(stream.name)
            try:
                with temporary.open('rb') as source:shutil.copyfileobj(source,stream)
                stream.flush();os.fsync(stream.fileno())
            except BaseException:
                sibling.unlink(missing_ok=True);raise
        try:os.replace(sibling,output)
        finally:sibling.unlink(missing_ok=True)
    return {**metadata,'archive':str(output),'archive_bytes':actual}
