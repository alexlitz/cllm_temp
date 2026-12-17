"""python run_fast.py c4_min.run_v5_gate|c4_min.run_v5_io_gate ARGS...: run the module with the fastrows
speed patch (no semantic change; see fastrows.py)."""
import os, runpy, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault('PYTHONHASHSEED', '0')
assert os.environ['PYTHONHASHSEED'] == '0', 'run with PYTHONHASHSEED=0'
import fastrows  # noqa: E402
fastrows.patch()
if os.environ.get('FASTROWS_PREFILL_CHUNK'):
    fastrows.patch_prefill(int(os.environ['FASTROWS_PREFILL_CHUNK']))
mod = sys.argv[1]
sys.argv = [mod] + sys.argv[2:]
runpy.run_module(mod, run_name='__main__')
