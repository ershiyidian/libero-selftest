"""CLI registration stays separate from expensive optional runtime imports."""

def register(sub):
    p=sub.add_parser('control-probe');p.add_argument('--root',required=True);p.add_argument('--gpu',type=int,default=0);p.add_argument('--limit',type=int,default=4);p.add_argument('--output')
    p=sub.add_parser('handoff-prepare');p.add_argument('--spec',required=True);p.add_argument('--gpu',type=int,default=0)
    for c in ('handoff-report','dose-report'):
        p=sub.add_parser(c);p.add_argument('--root',required=True);p.add_argument('--output');p.add_argument('--bootstrap',type=int,default=10000)
    p=sub.add_parser('command-report');p.add_argument('--root',required=True);p.add_argument('--output');p.add_argument('--semantics',choices=['raw','panda_sign'],default='panda_sign')
    p=sub.add_parser('scorer-policy');p.add_argument('--root',required=True);p.add_argument('--weights',required=True);p.add_argument('--output')
    p.add_argument('--minimum-advantage',type=float,default=0.);p.add_argument('--edit-penalty',type=float,default=0.);p.add_argument('--validation',action='store_true');p.add_argument('--bootstrap',type=int,default=10000)
    p=sub.add_parser('fork-enrich');p.add_argument('--root',required=True);p.add_argument('--gpu',type=int,default=0);p.add_argument('--all-records',action='store_true');p.add_argument('--control',action='store_true')
    p=sub.add_parser('fork-expand');p.add_argument('--spec',required=True);p.add_argument('--gpu',type=int,default=0)
    p=sub.add_parser('fork-import-controls');p.add_argument('--root',required=True);p.add_argument('--source-root')
    for command in ('factorial-report','proposal-report'):
        p=sub.add_parser(command);p.add_argument('--root',required=True);p.add_argument('--output');p.add_argument('--bootstrap',type=int,default=10000)
        if command=='proposal-report':p.add_argument('--source-root')
    for command in ('fork-prepare','fork-run','fork-worker'):
        p=sub.add_parser(command);p.add_argument('--spec',required=True)
        if command=='fork-run':p.add_argument('--gpus',type=int,nargs='+',default=[0,1,2,3])
        else:p.add_argument('--gpu',type=int,default=0)
        if command=='fork-worker':
            p.add_argument('--rank',type=int,required=True);p.add_argument('--world-size',type=int,required=True)
    p=sub.add_parser('fork-report');p.add_argument('--root',required=True);p.add_argument('--output');p.add_argument('--weights');p.add_argument('--bootstrap',type=int,default=2000)
    p=sub.add_parser('scorer-fit');p.add_argument('--train',required=True);p.add_argument('--validation',required=True);p.add_argument('--output',required=True)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--view',choices=['current','stale','blind'],default='current');p.add_argument('--epochs',type=int,default=80);p.add_argument('--learning-rate',type=float,default=1e-3)
    p.add_argument('--objective',choices=['absolute_bce','paired_mse'],default='absolute_bce')
    p.add_argument('--architecture',choices=['legacy','shallow','linear','bilinear'],default='legacy')
    p.add_argument('--hidden',type=int,default=128);p.add_argument('--deduplicate',action='store_true')
    p.add_argument('--select-by',choices=['objective','paired_mse'],default='objective')
    p.add_argument('--feature-semantics',choices=['raw','panda_sign'],default='raw')
    p.add_argument('--candidate-semantics',choices=['raw','panda_sign'])
    for command in ('fork-diagnostics','persistence-report','repair-compare-sham'):
        p=sub.add_parser(command);p.add_argument('--root',required=True);p.add_argument('--output')
        if command=='fork-diagnostics':
            p.add_argument('--weights');p.add_argument('--bootstrap',type=int,default=2000)
    p=sub.add_parser('fork-reuse');p.add_argument('--target',required=True);p.add_argument('--source',required=True)
    p.add_argument('--candidates',nargs='+',default=['continue','replan']);p.add_argument('--matched-only',action='store_true')
    for command in ('repair-run','repair-worker'):
        p=sub.add_parser(command);p.add_argument('--spec',required=True)
        if command=='repair-run':p.add_argument('--gpus',type=int,nargs='+',default=[0,1,2,3])
        else:
            p.add_argument('--gpu',type=int,required=True);p.add_argument('--rank',type=int,required=True);p.add_argument('--world-size',type=int,required=True)
    p=sub.add_parser('repair-report');p.add_argument('--root',required=True);p.add_argument('--output')
    p=sub.add_parser('advisor');p.add_argument('--root',required=True);p.add_argument('--output',required=True);p.add_argument('--model',default=None,help='Required for execution: choose a model available in your approved account')
    p.add_argument('--mode',choices=['text','images','tools','stale'],default='images');p.add_argument('--allow-api',action='store_true')
    p.add_argument('--max-cases',type=int,default=16);p.add_argument('--max-calls',type=int,default=3);p.add_argument('--max-output-tokens',type=int,default=1024)
    p=sub.add_parser('advisor-score');p.add_argument('--root',required=True);p.add_argument('--choices',required=True);p.add_argument('--output',required=True)


def dispatch(args):
    c=args.command
    if c=='control-probe':
        from .control_probe import probe
        print(probe(args.root,args.gpu,args.limit,args.output))
    elif c=='handoff-prepare':
        from .handoff import prepare_handoff
        print(prepare_handoff(args.spec,args.gpu))
    elif c=='handoff-report':
        from .handoff import handoff_report
        print(handoff_report(args.root,args.output,args.bootstrap))
    elif c=='dose-report':
        from .dose import dose_report
        print(dose_report(args.root,args.output,args.bootstrap))
    elif c=='command-report':
        from .command_report import report
        print(report(args.root,args.output,args.semantics))
    elif c=='scorer-policy':
        from .selection import policy_report
        print(policy_report(args.root,args.weights,args.output,args.minimum_advantage,args.edit_penalty,args.validation,args.bootstrap))
    elif c=='fork-enrich':
        from .enrichment import enrich
        print(enrich(args.root,args.gpu,not args.all_records,args.control))
    elif c=='fork-expand':
        from .expansion import expand
        print(expand(args.spec,args.gpu))
    elif c=='fork-import-controls':
        from .expansion import import_controls
        print(import_controls(args.root,args.source_root))
    elif c in ('factorial-report','proposal-report'):
        from .mechanisms import factorial_report,proposal_report
        if c=='factorial-report':print(factorial_report(args.root,args.output,args.bootstrap))
        else:print(proposal_report(args.root,args.output,args.bootstrap,args.source_root))
    elif c=='fork-prepare':
        from .prepare import prepare
        prepare(args.spec,args.gpu)
    elif c=='fork-run':
        from .runner import launch
        launch(args.spec,args.gpus)
    elif c=='fork-worker':
        from .runner import worker
        worker(args.spec,args.rank,args.world_size,args.gpu)
    elif c=='fork-report':
        from .analysis import report
        report(args.root,args.output,args.weights,args.bootstrap)
    elif c=='scorer-fit':
        from .learning import fit
        print(fit(args.train,args.validation,args.output,args.seed,args.view,args.epochs,args.learning_rate,objective=args.objective,architecture=args.architecture,hidden=args.hidden,deduplicate=args.deduplicate,select_by=args.select_by,feature_semantics=args.feature_semantics,candidate_semantics=args.candidate_semantics))
    elif c=='fork-diagnostics':
        from .diagnostics import diagnostics
        print(diagnostics(args.root,args.output,args.weights,args.bootstrap))
    elif c=='persistence-report':
        from .persistence import report_persistence
        print(report_persistence(args.root,args.output))
    elif c=='repair-compare-sham':
        from .sham import compare_sham
        print(compare_sham(args.root,args.output))
    elif c=='fork-reuse':
        from .reuse import reuse_controls
        print(reuse_controls(args.target,args.source,args.candidates,args.matched_only))
    elif c=='repair-run':
        from .deployment import launch
        launch(args.spec,args.gpus)
    elif c=='repair-worker':
        from .deployment import worker
        worker(args.spec,args.rank,args.world_size,args.gpu)
    elif c=='repair-report':
        from .deployment import report
        report(args.root,args.output)
    elif c=='advisor':
        from .advisor import run
        run(args.root,args.output,args.model,args.mode,args.allow_api,args.max_cases,args.max_calls,args.max_output_tokens)
    elif c=='advisor-score':
        from .advisor import score
        score(args.root,args.choices,args.output)
    else:return False
    return True
