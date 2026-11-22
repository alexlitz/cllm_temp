"""Full88 driver with the combined carrier's complete frozen dependencies.

The corpus compiler, three readiness references, and genuine token executor
are the existing validator. This driver eagerly registers lazy wiring/oracle
modules, pins readiness to execution provenance, and checks source immutability
between batches. It never supplies arithmetic or positional state to a model.
"""
from __future__ import annotations
import argparse,hashlib,json,os,resource,sys
from pathlib import Path
if os.environ.get('PYTHONHASHSEED')!='0':
    os.execve(sys.executable,[sys.executable,'-u',*sys.argv],{**os.environ,'PYTHONHASHSEED':'0'})
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='2'
for key in ('USE_TF','USE_FLAX'):os.environ[key]='0'
os.environ['HF_HUB_OFFLINE']='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
# These are otherwise imported inside build/ref_steps, after readiness's
# model-source discovery. Eager import changes provenance collection only.
from c4_min import divide_radix16_feasibility,divide_radix16_divmod,byte_memory_oracle_divmod
from c4_min import validate_autonomous_corpus88 as C


def main():
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--model-source',type=Path)
    parser.add_argument('--readiness-report',type=Path)
    parser.add_argument('--max-context-tokens',type=int)
    options,_=parser.parse_known_args()
    if options.model_source is None:
        sys.argv+=['--model-source',str(Path(__file__).with_name('autonomous_qwen05b_combined.py'))]
    original_hashes=C.source_hashes
    def source_hashes():
        return {**original_hashes(),'combined_driver':C.sha(Path(__file__).read_bytes())}
    C.source_hashes=source_hashes
    initial_hashes=source_hashes()
    original_loader=C.load_model_source
    recorded={}
    def load_model_source(path):
        module,info=original_loader(path)
        assert Path(path).name=='autonomous_qwen05b_combined.py'
        if options.max_context_tokens is not None:
            assert options.max_context_tokens<=module.HORIZON,'Requested context exceeds compiled phase/parking window'
        if options.readiness_report is not None:
            previous=options.readiness_report
            prior=json.loads(previous.read_text())
            assert prior['source_sha256']==initial_hashes,'Readiness compiler/validator changed'
            assert prior['model_source']==info,'Readiness model/dependency closure changed'
        recorded.update(info)
        return module,info
    C.load_model_source=load_model_source
    original_batch=C.run_token_batch
    def check_frozen():
        assert source_hashes()==initial_hashes,'Corpus/validator changed during execution'
        paths=[{'path':recorded['path'],'sha256':recorded['sha256']},*recorded['dependencies'].values()]
        for item in paths:
            assert C.sha(Path(item['path']).read_bytes())==item['sha256'],item['path']
    def frozen_batch(*args,**kwargs):
        check_frozen()
        result=original_batch(*args,**kwargs)
        check_frozen()
        assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<8*1024*1024
        return result
    C.run_token_batch=frozen_batch
    try:return C.main()
    finally:
        C.source_hashes=original_hashes;C.load_model_source=original_loader;C.run_token_batch=original_batch

if __name__=='__main__':raise SystemExit(main())
