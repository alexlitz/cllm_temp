"""Submit a TEST job to ~/c4_runs/proof_queue (atomic rename).
usage: submit.py ID TIMEOUT_S THREADS MEM_GB "claim" "cmd" """
import json, os, sys
jid, to, th, mem, claim, cmd = sys.argv[1:7]
Q = os.path.expanduser('~/c4_runs/proof_queue/pending')
job = dict(id=jid, target='perf/spec-05b-everywhere', claim=claim, method='TEST', domain='as stated (measured gate)',
           cwd='/home/alexlitz/c4_wt/spec-05b-everywhere/c4_release', cmd=cmd, threads=int(th),
           timeout_s=int(to), mem_gb=float(mem), author='claude-opus-5.5 perf/spec-05b-everywhere')
tmp = f'{Q}/.{jid}.tmp'
json.dump(job, open(tmp, 'w'), indent=1)
os.rename(tmp, f'{Q}/{jid}.json')
print('submitted', jid)
