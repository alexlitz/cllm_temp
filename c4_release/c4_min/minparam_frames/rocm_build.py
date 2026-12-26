"""ROCm build adapter for the frame verifier's generated kernels."""
import re
from functools import partial
from unittest.mock import patch


def native_launches():
    # Let hipcc handle <<<...>>>. The PyTorch launch rewriter can join 'else'
    # to the rewritten launch. cpp_extension.load has no hip_clang_launch option.
    from torch.utils.hipify import hipify_python
    return patch.object(hipify_python, "hipify", partial(hipify_python.hipify, hip_clang_launch=True))


def hip_source(source):
    # A gfx942 wave contains two logical 32-lane groups. Restrict shuffles and
    # extract the correct half of a ballot for each group.
    cu = source.decode()
    cu = re.sub(r"__shfl(_xor)?_sync\(0xffffffffu, (\w+), (\w+)\)", r"__shfl\1(\2, \3, 32)", cu)
    cu = cu.replace("__ballot_sync(0xffffffffu, m)", "(unsigned)(__ballot(m) >> (threadIdx.x & 32))")
    cu = cu.replace("__all_sync(0xffffffffu, !act || g == g0)",
                    "((unsigned)(__ballot(act && g != g0) >> (threadIdx.x & 32)) == 0)")
    cu = cu.replace("unsigned peers = __match_any_sync(0xffffffffu, k);",
                    "unsigned peers = 0; for(int src=0; src<32; ++src) "
                    "peers |= (unsigned)(k==__shfl(k,src,32)) << src;")
    return cu.encode()
