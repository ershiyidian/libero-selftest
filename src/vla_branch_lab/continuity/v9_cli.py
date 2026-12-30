"""Small interfaces for teacher-data views and actual-command hand-back timing."""
from pathlib import Path
import json


def register(commands):
    p=commands.add_parser('fragment-window', help='Select a fixed contiguous window from each teacher demonstration')
    p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    p.add_argument('--position',choices=['first','last','random'],default='first')
    p.add_argument('--chunks',type=int,default=4);p.add_argument('--data-seed',type=int,default=0)
    p=commands.add_parser('fragment-support',help='Same-size supervised-chunk selection with explicit provenance')
    p.add_argument('--source',required=True);p.add_argument('--reference',required=True);p.add_argument('--output',required=True)
    p.add_argument('--mode',choices=['return_selected','random_matched'],default='return_selected')
    p.add_argument('--data-seed',type=int,default=0)
    p=commands.add_parser('fragment-compare',help='Compare demonstration identities, anchors and sampling-slot schedules')
    p.add_argument('--roots',nargs='+',required=True);p.add_argument('--output',required=True)
    p.add_argument('--updates',type=int,default=200);p.add_argument('--batch-size',type=int,default=8)
    p=commands.add_parser('burst-attribution',help='Derive teacher/receiver command timing without editing old success labels')
    p.add_argument('--root',required=True);p.add_argument('--output',required=True)
    p=commands.add_parser('burst-recipient-effects',help='Direct paired effect of trained receiver, with and without teacher prefix')
    p.add_argument('--root',required=True);p.add_argument('--output',required=True)
    p.add_argument('--bootstrap',type=int,default=10000)


def dispatch(args):
    if args.command == 'fragment-window':
        from .fragments import window_cache
        result=window_cache(args.source,args.output,args.position,args.chunks,args.data_seed)
    elif args.command == 'fragment-support':
        from .fragments import support_cache
        result=support_cache(args.source,args.reference,args.output,args.mode,args.data_seed)
    elif args.command == 'fragment-compare':
        from .fragments import compare_positions
        result=compare_positions(args.roots,args.output,args.updates,args.batch_size)
    elif args.command == 'burst-attribution':
        from .attribution import report
        result=report(args.root,args.output)
    elif args.command == 'burst-recipient-effects':
        from .attribution import recipient_effects
        result=recipient_effects(args.root,args.output,args.bootstrap)
    else:return False
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return True
