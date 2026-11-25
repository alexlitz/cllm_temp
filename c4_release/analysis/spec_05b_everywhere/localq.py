"""Run TEST jobs (proof-queue format) locally, N at a time, 1 thread each, niced; same done/ record
format as ~/c4_runs/proof_queue (verdict from the PROOF_RESULT line).  Used because the shared queue
was saturated; these are light 1-thread measurements.  usage: localq.py N"""
import json, os, subprocess, sys, time, glob
Q = os.path.expanduser('~/c4_runs/spec05b_everywhere/localq')
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3
run = {}
while True:
    for jid, (p, job, t0, lp) in list(run.items()):
        if p.poll() is None:
            continue
        verdict, detail = 'NO_RESULT_LINE', ''
        for line in open(lp, errors='replace').read().splitlines()[::-1]:
            if line.startswith('PROOF_RESULT:'):
                parts = line.split(None, 2); verdict = parts[1]; detail = parts[2] if len(parts) > 2 else ''; break
        if p.returncode == 124: verdict = 'TIMEOUT'
        job.update(verdict=verdict, detail=detail[:600], exit=p.returncode, wall_s=round(time.time() - t0, 1),
                   log=lp, finished=time.strftime('%Y-%m-%d %H:%M:%S'), runner='localq (1 thread, nice 10)')
        json.dump(job, open(f'{Q}/done/{jid}.json', 'w'), indent=1)
        del run[jid]
        print(time.strftime('%H:%M:%S'), jid, verdict, flush=True)
    pend = sorted(glob.glob(f'{Q}/pending/*.json'), key=lambda f: json.load(open(f))['timeout_s'])
    while pend and len(run) < N:
        f = pend.pop(0)
        try:
            os.rename(f, f + '.claimed')          # atomic claim: only one runner wins
        except FileNotFoundError:
            continue
        job = json.load(open(f + '.claimed')); os.remove(f + '.claimed')
        lp = f"{Q}/logs/{job['id']}.log"
        env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONHASHSEED='0', CUDA_VISIBLE_DEVICES='')
        p = subprocess.Popen(['nice', '-n', '10', 'timeout', '-k', '30', str(job['timeout_s']), 'bash', '-c', job['cmd']],
                             cwd=job['cwd'], env=env, stdout=open(lp, 'w'), stderr=subprocess.STDOUT, start_new_session=True)
        run[job['id']] = (p, job, time.time(), lp)
        print(time.strftime('%H:%M:%S'), 'start', job['id'], flush=True)
    if not run and not pend:
        break
    time.sleep(10)
