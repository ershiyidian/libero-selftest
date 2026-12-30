"""Command surface for normal-start composition and single-policy continuation learning."""
from pathlib import Path
import json


def register(commands):
    for name in ('switch-plan', 'switch-run', 'switch-worker', 'recovery-prepare', 'recovery-run', 'recovery-worker'):
        p = commands.add_parser(name)
        p.add_argument('--spec', required=True)
        if name.endswith('-run'):
            p.add_argument('--gpus', type=int, nargs='+', default=[0, 1, 2, 3])
        if name.endswith('-worker'):
            p.add_argument('--gpu', type=int, required=True)
            p.add_argument('--rank', type=int, required=True)
            p.add_argument('--world-size', type=int, required=True)
    p = commands.add_parser('switch-report')
    p.add_argument('--root', required=True)
    p.add_argument('--baseline', default='native_ript')
    p.add_argument('--bootstrap', type=int, default=4000)
    p = commands.add_parser('switch-seed-report')
    p.add_argument('--root', required=True)
    p.add_argument('--prefix', default='distilled_')
    p.add_argument('--baseline', default='native_ript')
    p.add_argument('--bootstrap', type=int, default=4000)
    p = commands.add_parser('switch-self-check')
    p.add_argument('--root', required=True)
    p = commands.add_parser('handoff-curves')
    p.add_argument('--root', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--budgets', type=int, nargs='+', default=[64, 128, 256, 512])
    p.add_argument('--bootstrap', type=int, default=4000)
    p = commands.add_parser('recovery-labels')
    p.add_argument('--root', required=True)
    p = commands.add_parser('recovery-fit')
    p.add_argument('--spec', required=True)
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--resume', action='store_true')
    p = commands.add_parser('recovery-eval-config')
    p.add_argument('--template', required=True)
    p.add_argument('--fit-root', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--models-only', action='store_true', help='Use one separately collected fixed-baseline run')
    p.add_argument('--evaluation-root')


def dispatch(args):
    c = args.command
    if c.startswith('switch-'):
        from . import runtime, deadlines
        if c == 'switch-plan':
            _, _, root, jobs, _ = runtime.prepare(args.spec)
            print(json.dumps({'output': str(root), 'episodes': len(jobs)}))
        elif c == 'switch-run':
            runtime.launch(args.spec, args.gpus)
        elif c == 'switch-worker':
            runtime.worker(args.spec, args.rank, args.world_size, args.gpu)
        elif c == 'switch-report':
            deadlines.report(args.root, args.baseline, args.bootstrap)
        elif c == 'switch-seed-report':
            from .summary import seed_report
            seed_report(args.root, args.prefix, args.baseline, args.bootstrap)
        elif c == 'switch-self-check':
            print(json.dumps(deadlines.compare_self(args.root)))
        else:
            return False
        return True
    if c == 'handoff-curves':
        from .deadlines import handoff_curves
        handoff_curves(args.root, args.output, tuple(args.budgets), args.bootstrap)
        return True
    if c.startswith('recovery-'):
        from . import recovery
        if c == 'recovery-prepare':
            root, jobs = recovery.prepare(args.spec)
            print(json.dumps({'output': str(root), 'suffixes': len(jobs)}))
        elif c == 'recovery-run':
            recovery.launch(args.spec, args.gpus)
        elif c == 'recovery-worker':
            recovery.worker(args.spec, args.rank, args.world_size, args.gpu)
        elif c == 'recovery-labels':
            recovery.paired_labels(args.root)
        elif c == 'recovery-fit':
            from .distill import train
            train(args.spec, args.gpu, args.seed, args.resume)
        elif c == 'recovery-eval-config':
            from .distill import evaluation_config
            evaluation_config(args.template, args.fit_root, args.output, tuple(args.seeds),
                              include_baselines=not args.models_only, evaluation_root=args.evaluation_root)
        else:
            return False
        return True
    return False
