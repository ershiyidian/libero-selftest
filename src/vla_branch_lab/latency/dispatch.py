from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import multiprocessing as mp
import os
import time
from ..io import atomic_json


def worker_entry(path, gpu, rank, count, queue):
    from .resources import prepare_runtime
    prepare_runtime()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[name] = '1'
    from .study_runtime import worker
    log = Path(path).parent / f'worker_{rank}.log'
    with log.open('a', buffering=1) as stream, redirect_stdout(stream), redirect_stderr(stream):
        worker(path, gpu, rank, count, queue)


def run_dynamic(path, jobs, gpus, workers_per_gpu, packet_size=16):
    if workers_per_gpu < 1 or packet_size < 1:
        raise ValueError('Worker count and packet size must be positive')
    context = mp.get_context('spawn')
    queue = context.Queue()
    count = min(len(jobs), len(gpus)*workers_per_gpu)
    # Batch same task and model consecutively to preserve cache locality; dispatch longer-delay batches first.
    ordered = sorted(jobs, key=lambda j:(j.get('policy',''), j['task']['suite'],
        j['task']['task_id'], -j.get('delay',0), j.get('interface','')))
    packets = [ordered[i:i+packet_size] for i in range(0,len(ordered),packet_size)]
    packets.sort(key=lambda p:max(j.get('delay',0) for j in p), reverse=True)
    for packet in packets:
        queue.put(packet)
    for _ in range(count):
        queue.put(None)
    processes = []
    started = time.time()
    try:
        for rank in range(count):
            process = context.Process(target=worker_entry,
                args=(str(path),gpus[rank % len(gpus)],rank,count,queue))
            process.start()
            processes.append(process)
        while any(p.is_alive() for p in processes):
            failures = [(p.pid,p.exitcode) for p in processes if p.exitcode not in (None,0)]
            if failures:
                raise RuntimeError(f'Workers failed: {failures}; see worker logs')
            time.sleep(.2)
        if any(p.exitcode != 0 for p in processes):
            raise RuntimeError('A worker exited unsuccessfully; see worker logs')
        result = {'status':'completed','jobs':len(jobs),'workers':count,'gpus':gpus,
                  'workers_per_gpu':workers_per_gpu,'start_time':started,'end_time':time.time()}
        atomic_json(Path(path).parent/'completion.json',result)
        return result
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join(timeout=10)
            if process.is_alive():
                process.kill()
                process.join()
        queue.cancel_join_thread()
        queue.close()
