"""Re-submit the llmvm-qwen2.5-0.5b proof jobs against the v2 weights (docs/REBUILD_05B_V2.md).

For every finished job of the four 0.5B proof families in ~/c4_runs/proof_queue/done, write a
copy to pending/ with id '<id>-v2', the same command, and cwd moved from the original proof
worktree to this worktree (whose builder default and package weights are v2).  memread jobs
read a fresh v2 weight dump (--memread-dump) and get its sha256 as --expect-sha; their --out
files go to a v2 directory.  Superseded ids (an earlier version of a job that was re-run under
a new id) can be skipped with --skip.
    python analysis/rebuild_05b_v2/resubmit_proofs.py --memread-dump DIR [--dry-run]
"""
import argparse
import glob
import hashlib
import json
import os
import re
from pathlib import Path

Q = Path.home() / 'c4_runs/proof_queue'
HERE = Path(__file__).resolve()
C4 = HERE.parents[2]                       # .../rebuild-05b-v2/c4_release
FAMILIES = ('radix16-', '05b-memread-', '05bstep-', '05b-compaction-')
OLD_DUMP = str(Path.home() / 'c4_runs/proof_05b_memread/weights')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--memread-dump', required=True)
    ap.add_argument('--weights-sha', required=True, help='package state-dict sha256 (for the claim text)')
    ap.add_argument('--skip', nargs='*', default=['05b-compaction-lean-invariant'])
    ap.add_argument('--only', nargs='*', default=None, help='family prefixes to submit')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--suffix', default='-v2')
    ap.add_argument('--skip-cmd', nargs='*', default=[],
                    help='skip jobs whose command contains one of these (weight-independent checks)')
    a = ap.parse_args()
    dump_sha = hashlib.sha256(open(os.path.join(a.memread_dump, 'weights.npz'), 'rb').read()).hexdigest()
    outdir = Path.home() / 'c4_runs/rebuild_05b_v2/memread_out'
    outdir.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(glob.glob(str(Q / 'done' / '*.json'))):
        j = json.load(open(f))
        jid = j['id']
        if not jid.startswith(FAMILIES) or '-v2' in jid or jid in a.skip or any(x in j['cmd'] for x in a.skip_cmd):
            continue
        if a.only and not jid.startswith(tuple(a.only)):
            continue
        cwd = j['cwd']
        k = cwd.index('/c4_release', cwd.index('/worktrees/'))
        new_cwd = str(C4) + cwd[k + len('/c4_release'):]
        cmd = j['cmd'].replace('$HOME/c4_runs/proof_05b_memread/weights', OLD_DUMP)
        cmd = cmd.replace(OLD_DUMP, a.memread_dump)
        cmd = cmd.replace(str(Path.home() / 'c4_runs/proof_05b_memread/out'), str(outdir))
        if 'prove_memcam.py' in cmd:
            cmd = re.sub(r'--expect-sha \S+', '', cmd) + f' --expect-sha {dump_sha}'
        job = {key: j[key] for key in ('target', 'method', 'domain', 'threads', 'timeout_s', 'mem_gb') if key in j}
        if j.get('gpu'):
            job['gpu'] = True
        job.update(id=jid + a.suffix, cwd=new_cwd, cmd=cmd, author='rebuild-05b-v2',
                   claim=f"[re-run on llmvm-qwen2.5-0.5b v2, state-dict sha256 {a.weights_sha[:8]}] " + j['claim'])
        n += 1
        if a.dry_run:
            print(job['id'], '|', new_cwd[-60:], '|', cmd[:140])
            continue
        tmp = Q / 'pending' / f".{job['id']}.tmp"
        tmp.write_text(json.dumps(job, indent=1))
        tmp.rename(Q / 'pending' / f"{job['id']}.json")
    print('submitted' if not a.dry_run else 'would submit', n)


if __name__ == '__main__':
    main()
