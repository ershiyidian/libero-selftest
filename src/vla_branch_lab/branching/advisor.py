"""Optional hosted visual advisor. It sees observations, never continuation outcomes.

The adapter only exposes bounded image inspection and candidate selection. It neither
executes arbitrary code nor asks a language model to define the physical reward.
"""
from __future__ import annotations
import base64
import io
import json
import os
from pathlib import Path
import time
import urllib.request
import numpy as np
from ..io import atomic_json,read_json,read_jsonl,write_csv

ENDPOINT='https://api.openai.com/v1/responses'


def image_item(images,index,crop=None):
    from PIL import Image
    if type(index) is not int or not 0<=index<4:raise ValueError('View index must be 0..3')
    # Raw policy images retain OpenGL orientation; human-readable advisor images are flipped here only.
    array=np.asarray(images[index])[::-1].copy()
    if crop is not None:
        if len(crop)!=4 or not all(isinstance(x,(float,int)) and np.isfinite(x) for x in crop):raise ValueError('Invalid crop')
        x0,y0,x1,y1=crop
        if not (0<=x0<x1<=1 and 0<=y0<y1<=1):raise ValueError('Crop coordinates must describe a nonempty normalized rectangle')
        h,w=array.shape[:2];array=array[int(y0*h):max(int(y0*h)+1,int(y1*h)),int(x0*w):max(int(x0*w)+1,int(x1*w))]
    buffer=io.BytesIO();Image.fromarray(array).save(buffer,format='PNG')
    return {'type':'input_image','image_url':'data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode(),'detail':'high'}


def tools(labels,inspect=True):
    definitions=[{'type':'function','name':'choose_plan','description':'Select one candidate plan. This ends the decision.',
                  'parameters':{'type':'object','properties':{'label':{'type':'string','enum':labels}},
                                'required':['label'],'additionalProperties':False},'strict':True}]
    if inspect:
        definitions.append({'type':'function','name':'inspect_view','description':'Inspect one already available image: 0 previous overview, 1 previous wrist, 2 current overview, 3 current wrist. No future observation is available.',
             'parameters':{'type':'object','properties':{'view':{'type':'integer','enum':[0,1,2,3]},
                           'crop':{'type':'array','items':{'type':'number'},'minItems':4,'maxItems':4}},
                           'required':['view','crop'],'additionalProperties':False},'strict':True})
    return definitions


def request_api(payload,api_key,timeout=120):
    request=urllib.request.Request(ENDPOINT,data=json.dumps(payload,allow_nan=False).encode(),
                                  headers={'Authorization':'Bearer '+api_key,'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=timeout) as response:return json.load(response)


def decide(metadata,arrays,mode,model,send,max_calls=3,max_output_tokens=1024,seed=917):
    if mode not in {'text','images','tools','stale'}:raise ValueError('Unsupported advisor mode')
    if max_calls<1:raise ValueError('At least one bounded request is needed')
    images=arrays['images'].copy()
    if mode=='stale':images[2:]=images[:2]
    order=np.random.default_rng(seed).permutation(len(arrays['plans']))
    labels=[chr(ord('A')+i) for i in range(len(order))]
    visible={'task':metadata['language'],'control_hz':20,'decision_delay_steps':metadata['wait'],
             'known_pending_commands':np.where(arrays['pending_mask'],arrays['pending'],0).tolist(),
             'delayed_components':arrays['pending_mask'].tolist(),
             'previous_proprioception':arrays['numeric'][0,:12].tolist(),
             'current_proprioception':arrays['numeric'][0,12:24].tolist(),
             'old_unexecuted_plan':arrays['old_remainder'][:8].tolist(),
             'candidate_commands':{label:arrays['plans'][i].tolist() for label,i in zip(labels,order)},
             'command_convention':'Each row has 6 normalized OSC end-effector command components then 1 gripper component. Values are not metres or joint velocities. -1 gripper opens; +1 closes.'}
    content=[{'type':'input_text','text':json.dumps(visible,separators=(',',':'))}]
    shown=[]
    if mode in {'images','stale'}:
        for index in range(4):
            content.extend([{'type':'input_text','text':f'View {index}'},image_item(images,index)]);shown.append(index)
    elif mode=='tools':content.extend([{'type':'input_text','text':'Current overview, view 2'},image_item(images,2)]);shown.append(2)
    messages=[{'role':'user','content':content}];transcript=[];started=time.perf_counter()
    instructions=('Choose the candidate most likely to complete the stated manipulation task after queued commands execute. '
                  'You may inspect only provided past/current camera images. Do not invent simulator outcomes. '
                  'Select exactly one label using choose_plan; no free-form explanation is required.')
    for call in range(max_calls):
        inspect=mode=='tools' and call<max_calls-1
        payload={'model':model,'instructions':instructions,'input':messages,'tools':tools(labels,inspect),
                 'tool_choice':'required' if inspect else {'type':'function','name':'choose_plan'},
                 'parallel_tool_calls':False,'max_output_tokens':max_output_tokens,'store':False,
                 'include':['reasoning.encrypted_content']}
        t=time.perf_counter();response=send(payload)
        output=response.get('output',[]);calls=[x for x in output if x.get('type')=='function_call']
        transcript.append({'response_id':response.get('id'),'resolved_model':response.get('model'),'usage':response.get('usage'),
                           'latency_seconds':time.perf_counter()-t,'function_calls':calls})
        if len(calls)!=1:raise ValueError('Advisor did not return exactly one supported function call')
        item=calls[0];arguments=json.loads(item['arguments']);name=item['name']
        if name=='choose_plan':
            if set(arguments)!={'label'} or arguments['label'] not in labels:raise ValueError('Invalid selected label')
            selected=int(order[labels.index(arguments['label'])])
            return {'selected':selected,'label':arguments['label'],'candidate_permutation':order.tolist(),
                    'requests':len(transcript),'total_seconds':time.perf_counter()-started,
                    'views_shown':shown,'transcript':transcript,'model':model,'mode':mode,
                    'available_old_prediction_seconds':len(arrays['old_remainder'])/20}
        if name!='inspect_view' or not inspect or set(arguments)!={'view','crop'}:raise ValueError('Unsupported advisor tool or arguments')
        inspected=image_item(images,arguments['view'],arguments['crop']);shown.append(arguments['view'])
        # Carry all response items, including reasoning continuation state, back as required by Responses.
        messages.extend(output)
        messages.append({'type':'function_call_output','call_id':item['call_id'],'output':'Requested image is supplied in the next message; its capture time has not changed.'})
        messages.append({'role':'user','content':[inspected]})
    raise RuntimeError('Request budget exhausted without a plan choice')


def _run(root,output,model,mode,allow_api=False,max_cases=16,max_calls=3,max_output_tokens=1024):
    if not allow_api:raise PermissionError('Hosted API calls require explicit --allow-api')
    if not isinstance(model,str) or not model.strip():raise ValueError('Specify an approved model with --model')
    key=os.environ.get('OPENAI_API_KEY')
    if not key:raise ValueError('Set OPENAI_API_KEY in the process environment')
    if not 1<=max_cases<=100 or not 1<=max_calls<=5 or not 128<=max_output_tokens<=4096:raise ValueError('Invalid explicit API budget')
    root=Path(root).resolve();output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    config={'root':str(root),'model':model,'mode':mode,'max_cases':max_cases,'max_calls':max_calls,'max_output_tokens':max_output_tokens}
    if (output/'advisor.json').exists() and read_json(output/'advisor.json')!=config:raise ValueError('Advisor settings changed; use another output directory')
    atomic_json(output/'advisor.json',config)
    prefixes=read_jsonl(root/'prefixes.jsonl')
    order=np.random.default_rng(917).permutation(len(prefixes))[:max_cases]
    selected=[prefixes[i] for i in order]
    atomic_json(output/'cases.json',[p['prefix_id'] for p in selected])
    for p in selected:
        path=output/(p['prefix_id']+'.json')
        if path.exists():continue  # failures are retained too; no hidden charge-generating retries
        with np.load(root/'prefixes'/(p['prefix_id']+'.npz'),allow_pickle=False) as data:
            arrays={k:data[k] for k in ('images','numeric','plans','pending','pending_mask','old_remainder')}
        try:
            ledger_path=output/'request_attempts.json'
            ledger=read_json(ledger_path) if ledger_path.exists() else {}
            used=int(ledger.get(p['prefix_id'],0))
            if used>=max_calls:raise RuntimeError('Previously reserved requests exhausted this case budget')
            def send(body):
                ledger[p['prefix_id']]=int(ledger.get(p['prefix_id'],0))+1
                atomic_json(ledger_path,ledger)
                return request_api(body,key)
            result=decide(p,arrays,mode,model,send,max_calls-used,max_output_tokens,917+p['ordinal'])
            atomic_json(path,{'prefix_id':p['prefix_id'],'status':'ok',**result})
        except Exception as exc:
            atomic_json(path,{'prefix_id':p['prefix_id'],'status':'error','error':str(exc),'model':model,'mode':mode})
            raise


def score(root,choices,output):
    from .analysis import dataset,clustered_interval
    prefixes,names,rewards,costs=dataset(root);lookup={p['prefix_id']:i for i,p in enumerate(prefixes)}
    choices=Path(choices);ids=read_json(choices/'cases.json');rows=[];values=[];identities=[]
    errors=[]
    for pid in ids:
        row=read_json(choices/(pid+'.json'))
        if row['status']!='ok':errors.append(pid);continue
        i=lookup[pid];selected=row['selected']
        values.append(float(rewards[i,selected].mean()));identities.append(prefixes[i])
        rows.append({'prefix_id':pid,'selected_candidate':names[selected],'measured_success':values[-1],
                     'seconds':row['total_seconds'],'requests':row['requests'],
                     'fits_old_prediction_time':row['total_seconds']<=row['available_old_prediction_seconds']})
    write_csv(Path(output)/'choices.csv',rows)
    atomic_json(Path(output)/'summary.json',{'successful_api_cases':len(rows),'api_error_cases':errors,
          'conditional_physical_score':clustered_interval(values,identities) if rows else None,
          'note':'Offline candidate advice. No physical rollout outcomes were sent to the model; API errors are not robot failures. This is not a real-time closed-loop robot score.'})


def run(root,output,model,mode,allow_api=False,max_cases=16,max_calls=3,max_output_tokens=1024):
    import fcntl
    if not allow_api:raise PermissionError('Hosted API calls require explicit --allow-api')
    if not isinstance(model,str) or not model.strip():raise ValueError('Specify an approved model with --model')
    directory=Path(output).resolve();directory.mkdir(parents=True,exist_ok=True)
    with (directory/'advisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return _run(root,output,model,mode,allow_api,max_cases,max_calls,max_output_tokens)
