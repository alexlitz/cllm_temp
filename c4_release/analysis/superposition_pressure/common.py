# common.py — shared infra for the SUPERPOSITION-PRESSURE experiment (wave 3).
#
# Subject: small transformers of the SAME family as analysis/already_clean
# (pre-LN, learned pos-emb, 4 heads, FFN 4x GELU, final LN, untied unembed
# without bias, nn.MultiheadAttention-style in/out projections with biases)
# trained on a MIXTURE of K algorithmic tasks signalled by a task token.
# Every task's intermediate factors are exact by construction, so per-neuron
# selectivity and causal role can be scored against ground truth.
#
# Sequence format (LSB-first digits, length 20):
#   pos 0      : task token  T_t
#   pos 1..6   : operand a digits a_0..a_5
#   pos 7..12  : operand b digits b_0..b_5
#   pos 13     : '='
#   pos 14..19 : answer r_0..r_5
# The model sees positions 0..18; answer digit r_k is predicted at position
# 13+k (so the "current token" there is '=' for k=0, r_{k-1} otherwise).
#
# The model is implemented with a leading MODEL axis M so that several
# independent models (seeds x sparsity conditions of one width) train in ONE
# process: Adam/AdamW are elementwise and the loss is a sum of per-model
# losses, and grad clipping is done per model, so this is mathematically
# identical to M independent training runs.
from __future__ import annotations
import math, os
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = "cuda:0" if torch.cuda.is_available() else "cpu"   # run with CUDA_VISIBLE_DEVICES=1
ND = 6                       # digits per operand, answer digits
T_FULL = 1 + 2 * ND + 1 + ND  # 20
T_IN = T_FULL - 1             # 19 model input positions
EQ_POS = 1 + 2 * ND           # 13: position of '=' (predicts r_0)
ANS_POS = [EQ_POS + k for k in range(ND)]  # predicting positions for r_0..r_5
TASKS = ["ADD", "CMP", "XOR", "SUB", "DMUL", "AND", "PAR", "SMUL"]
TASK_SETS = {1: TASKS[:1], 2: TASKS[:2], 4: TASKS[:4], 8: TASKS[:8]}
N_DIG = 10
TASK_TOK0 = 10                # task tokens 10..17
EQ_TOK = 18
VOCAB = 19
BINARY_TASKS = {"XOR", "AND"}

# ---------------------------------------------------------------- tasks


def answers_all(A, B):
    """A, B: integer tensors (N, ND) digits LSB-first. Returns dict task -> (N, ND)
    answer digits computed for EVERY task (caller selects by task id)."""
    N = A.shape[0]
    out = {}
    # ADD (mod 10^ND)
    c = torch.zeros(N, dtype=A.dtype, device=A.device)
    r = []
    for k in range(ND):
        s = A[:, k] + B[:, k] + c
        r.append(s % 10); c = s // 10
    out["ADD"] = torch.stack(r, 1)
    # SUB (mod 10^ND)
    bw = torch.zeros_like(c); r = []
    for k in range(ND):
        dd = A[:, k] - B[:, k] - bw
        r.append(dd % 10); bw = (dd < 0).to(A.dtype)
    out["SUB"] = torch.stack(r, 1)
    # DMUL: per-digit product mod 10
    out["DMUL"] = (A * B) % 10
    # XOR / AND on bits (operands are 0/1 for these tasks)
    out["XOR"] = (A % 2) ^ (B % 2)
    out["AND"] = (A % 2) & (B % 2)
    # CMP: prefix comparison of the number formed by digits 0..k ; 0=lt 1=eq 2=gt
    st = torch.ones_like(c); r = []
    for k in range(ND):
        lc = torch.sign(A[:, k] - B[:, k]) + 1
        st = torch.where(lc != 1, lc, st)
        r.append(st.clone())
    out["CMP"] = torch.stack(r, 1)
    # PAR: prefix parity of sum_j (a_j + b_j)
    p = torch.zeros_like(c); r = []
    for k in range(ND):
        p = (p + A[:, k] + B[:, k]) % 2
        r.append(p.clone())
    out["PAR"] = torch.stack(r, 1)
    # SMUL: a * b_0 (multi-digit times the single digit b_0), mod 10^ND
    c = torch.zeros_like(c); r = []
    for k in range(ND):
        v = A[:, k] * B[:, 0] + c
        r.append(v % 10); c = v // 10
    out["SMUL"] = torch.stack(r, 1)
    return out


def make_batch(task_ids, task_names, gen, device=DEV):
    """task_ids: LongTensor (N,) indices into task_names. Returns tokens (N, T_FULL)."""
    N = task_ids.shape[0]
    A = torch.randint(0, 10, (N, ND), generator=gen, device=device)
    B = torch.randint(0, 10, (N, ND), generator=gen, device=device)
    is_bin = torch.zeros(N, dtype=torch.bool, device=device)
    for i, t in enumerate(task_names):
        if t in BINARY_TASKS:
            is_bin |= task_ids == i
    A = torch.where(is_bin[:, None], A % 2, A)
    B = torch.where(is_bin[:, None], B % 2, B)
    ans = answers_all(A, B)
    R = torch.zeros_like(A)
    for i, t in enumerate(task_names):
        m = task_ids == i
        R[m] = ans[t][m]
    gtok = torch.tensor([TASK_TOK0 + TASKS.index(t) for t in task_names], device=device)[task_ids]
    toks = torch.cat([gtok[:, None], A, B, torch.full((N, 1), EQ_TOK, device=device, dtype=A.dtype), R], 1)
    return toks


def task_probs(K, sparsity, perm_seed=0, alpha=None):
    """Task-frequency distribution. 'uniform' or 'zipf' (p ∝ 1/rank^alpha, alpha=2
    by default). For zipf, which task gets which rank is a SEED-SPECIFIC
    permutation, so task difficulty and task frequency are not confounded
    across seeds."""
    if K == 1 or sparsity == "uniform":
        return np.full(K, 1.0 / K)
    a = 2.0 if alpha is None else alpha
    if sparsity.startswith("zipf") and len(sparsity) > 4:
        a = float(sparsity[4:])
    ranks = np.arange(1, K + 1, dtype=np.float64)
    p = 1.0 / ranks ** a
    p /= p.sum()
    perm = np.random.default_rng(1000 + perm_seed).permutation(K)
    out = np.zeros(K)
    out[perm] = p           # task perm[i] gets rank i
    return out


# ---------------------------------------------------------------- ground-truth factors (numpy)

def factors_np(task, A, B, R):
    """Ground-truth factors at each answer position k (arrays (N, ND), int).
    Factor lists are 3-4 per task, mirroring already_clean's (a, b, s, carry)."""
    A = np.asarray(A); B = np.asarray(B); R = np.asarray(R)
    N = A.shape[0]
    f = {}
    if task == "ADD":
        c = np.zeros((N, ND), np.int64)
        for k in range(1, ND):
            c[:, k] = (A[:, k - 1] + B[:, k - 1] + c[:, k - 1]) >= 10
        f = dict(a=A, b=B, s=A + B, carry=c)
    elif task == "SUB":
        bw = np.zeros((N, ND), np.int64)
        for k in range(1, ND):
            bw[:, k] = (A[:, k - 1] - B[:, k - 1] - bw[:, k - 1]) < 0
        f = dict(a=A, b=B, dlt=A - B + 9, borrow=bw)
    elif task == "DMUL":
        P = A * B
        f = dict(a=A, b=B, prod=P, ptens=P // 10)
    elif task == "XOR":
        f = dict(a=A, b=B, x=A ^ B)
    elif task == "AND":
        f = dict(a=A, b=B, y=A & B)
    elif task == "CMP":
        lc = np.sign(A - B) + 1
        st = np.ones((N, ND), np.int64)        # prefix state BEFORE position k
        for k in range(1, ND):
            st[:, k] = R[:, k - 1]
        f = dict(a=A, b=B, lc=lc, state=st)
    elif task == "PAR":
        lp = (A + B) % 2
        st = np.zeros((N, ND), np.int64)
        for k in range(1, ND):
            st[:, k] = R[:, k - 1]
        f = dict(a=A, b=B, lp=lp, state=st)
    elif task == "SMUL":
        m = np.repeat(B[:, :1], ND, 1)
        c = np.zeros((N, ND), np.int64)
        for k in range(1, ND):
            c[:, k] = (A[:, k - 1] * B[:, 0] + c[:, k - 1]) // 10
        f = dict(a=A, m=m, prod=A * m, carry=c)
    return f


def binary_factor(task, f):
    """One binary intermediate per task (for AUC: SAE atom vs linear probe).
    Returns (N, ND) 0/1 array; positions where it's constant are skipped by callers."""
    if task == "ADD":  return f["carry"]
    if task == "SUB":  return f["borrow"]
    if task == "DMUL": return (f["prod"] >= 10).astype(np.int64)
    if task == "XOR":  return f["x"]
    if task == "AND":  return f["y"]
    if task == "CMP":  return (f["lc"] == 0).astype(np.int64)
    if task == "PAR":  return f["lp"]
    if task == "SMUL": return (f["carry"] > 0).astype(np.int64)
    raise KeyError(task)


# ---------------------------------------------------------------- batched model

def init_params(M, d, n_layers=2, n_heads=4, vocab=VOCAB, seq=T_IN, seed=0, device=DEV):
    """PyTorch-default-like init (nn.Embedding N(0,1); nn.Linear kaiming-uniform;
    MHA in_proj xavier-uniform, zero in/out biases). Leading axis M = models."""
    g = torch.Generator(device="cpu").manual_seed(seed)

    def U(shape, bound):
        return (torch.rand(*shape, generator=g) * 2 - 1) * bound

    p = {}
    p["emb"] = torch.randn(M, vocab, d, generator=g)
    p["pos"] = torch.randn(M, seq, d, generator=g)
    for l in range(n_layers):
        p[f"l{l}.ln1.w"] = torch.ones(M, d); p[f"l{l}.ln1.b"] = torch.zeros(M, d)
        p[f"l{l}.Wqkv"] = U((M, d, 3 * d), math.sqrt(6.0 / (d + 3 * d)))
        p[f"l{l}.bqkv"] = torch.zeros(M, 3 * d)
        p[f"l{l}.Wo"] = U((M, d, d), 1 / math.sqrt(d))
        p[f"l{l}.bo"] = torch.zeros(M, d)
        p[f"l{l}.ln2.w"] = torch.ones(M, d); p[f"l{l}.ln2.b"] = torch.zeros(M, d)
        p[f"l{l}.W1"] = U((M, d, 4 * d), 1 / math.sqrt(d))
        p[f"l{l}.b1"] = U((M, 4 * d), 1 / math.sqrt(d))
        p[f"l{l}.W2"] = U((M, 4 * d, d), 1 / math.sqrt(4 * d))
        p[f"l{l}.b2"] = U((M, d), 1 / math.sqrt(4 * d))
    p["lnf.w"] = torch.ones(M, d); p["lnf.b"] = torch.zeros(M, d)
    p["unemb"] = U((M, d, vocab), 1 / math.sqrt(d))
    return {k: v.to(device).requires_grad_(True) for k, v in p.items()}


def _mm(x, W):
    """Batched (M, R, din) @ (M, din, dout) with SPLIT-K over the row axis: the
    weight-gradient GEMM of a plain bmm has a tiny output and a huge reduction
    (R = N*T) -> one tile per model, GPU idle. Splitting R into S chunks via a
    broadcast matmul gives M*S parallel GEMMs whose backward sums over S.
    Numerically the same op (fp32 summation order differs only)."""
    M, R, din = x.shape
    S = next(s for s in (32, 16, 8, 4, 2, 1) if R % s == 0 and R // s >= 64 or s == 1)
    if S == 1:
        return torch.bmm(x, W)
    return torch.matmul(x.reshape(M, S, R // S, din), W[:, None]).reshape(M, R, W.shape[-1])


def _ln(x, w, b):
    # x (M, N, T, d); w,b (M, d)
    x = F.layer_norm(x, x.shape[-1:])
    return x * w[:, None, None, :] + b[:, None, None, :]


def forward(p, x, n_layers=2, n_heads=4, cache=None, unit_mask=None, mask_pos=None):
    """p: params with leading M axis; x: tokens (M, N, T). Returns logits (M, N, T, V).

    cache: optional dict -> stores 'L{l}_act' (post-GELU MLP hidden, (M,N,T,4d)),
           'L{l}_resid' (residual after block l, (M,N,T,d)).
    unit_mask: optional dict {layer: tensor broadcastable to (M,N,1,4d)} multiplied
           into the post-GELU activation at positions mask_pos (list of ints)
           — used for single-neuron zero-ablation (teacher-forced). A tuple
           (keep, add) instead does act <- act*keep + add (mean-ablation; add
           broadcastable to (M,N,len(mask_pos),4d))."""
    M, N, T = x.shape
    d = p["emb"].shape[-1]
    H = n_heads; hd = d // H
    oh = F.one_hot(x.reshape(M, N * T), p["emb"].shape[1]).to(p["emb"].dtype)
    h = _mm(oh, p["emb"]).reshape(M, N, T, d)          # == embedding lookup (exact: one-hot)
    h = h + p["pos"][:, None, :T, :]
    causal = torch.full((T, T), float("-inf"), device=x.device).triu(1)
    for l in range(n_layers):
        a_in = _ln(h, p[f"l{l}.ln1.w"], p[f"l{l}.ln1.b"])
        qkv = _mm(a_in.reshape(M, N * T, d), p[f"l{l}.Wqkv"]) + p[f"l{l}.bqkv"][:, None, :]
        q, k, v = qkv.reshape(M, N, T, 3, H, hd).unbind(3)          # (M,N,T,H,hd)
        q = q.permute(0, 1, 3, 2, 4); k = k.permute(0, 1, 3, 2, 4); v = v.permute(0, 1, 3, 2, 4)
        att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(hd) + causal, -1)
        o = (att @ v).permute(0, 1, 3, 2, 4).reshape(M, N * T, d)
        ao = _mm(o, p[f"l{l}.Wo"]) + p[f"l{l}.bo"][:, None, :]
        h = h + ao.reshape(M, N, T, d)
        m_in = _ln(h, p[f"l{l}.ln2.w"], p[f"l{l}.ln2.b"])
        pre = _mm(m_in.reshape(M, N * T, d), p[f"l{l}.W1"]) + p[f"l{l}.b1"][:, None, :]
        act = F.gelu(pre).reshape(M, N, T, 4 * d)
        if unit_mask is not None and l in unit_mask:
            mk = unit_mask[l]
            act = act.clone()
            if isinstance(mk, tuple):          # (keep, add): act <- act*keep + add  (mean-ablation)
                keep, add = mk
                act[:, :, mask_pos, :] = act[:, :, mask_pos, :] * keep + add
            else:
                act[:, :, mask_pos, :] = act[:, :, mask_pos, :] * mk
        if cache is not None:
            cache[f"L{l}_act"] = act.detach()
        mo = _mm(act.reshape(M, N * T, 4 * d), p[f"l{l}.W2"]) + p[f"l{l}.b2"][:, None, :]
        h = h + mo.reshape(M, N, T, d)
        if cache is not None:
            cache[f"L{l}_resid"] = h.detach()
    h = _ln(h, p["lnf.w"], p["lnf.b"])
    return _mm(h.reshape(M, N * T, d), p["unemb"]).reshape(M, N, T, -1)


def slice_model(p, m):
    """Single-model params (M=1) from a batched param dict."""
    return {k: v[m:m + 1].detach().clone() for k, v in p.items()}


def n_params(d, n_layers=2, vocab=VOCAB, seq=T_IN):
    per = 2 * d + 3 * d * d + 3 * d + d * d + d + 2 * d + 4 * d * d + 4 * d + 4 * d * d + d
    return vocab * d + seq * d + n_layers * per + 2 * d + d * vocab


# ---------------------------------------------------------------- eval

@torch.no_grad()
def eval_tasks(p, task_names, n_per_task=1000, seed=12345, n_layers=2):
    """Per-task (greedy autoregressive exact-match, teacher-forced per-token acc)
    for a SINGLE model p (M=1). Balanced eval set; fresh generator."""
    gen = torch.Generator(device=DEV).manual_seed(seed)
    out = {}
    for i, t in enumerate(task_names):
        tid = torch.full((n_per_task,), i, device=DEV, dtype=torch.long)
        toks = make_batch(tid, task_names, gen)
        # teacher-forced
        logits = forward(p, toks[None, :, :-1], n_layers)[0]
        pred_tf = logits[:, ANS_POS].argmax(-1)
        gold = toks[:, EQ_POS + 1:]
        tok_acc = (pred_tf == gold).float().mean().item()
        # greedy
        cur = toks[:, :EQ_POS + 1].clone()
        for k in range(ND):
            lg = forward(p, cur[None], n_layers)[0][:, -1]
            cur = torch.cat([cur, lg.argmax(-1, keepdim=True)], 1)
        em = (cur[:, EQ_POS + 1:] == gold).all(1).float().mean().item()
        greedy_tok = (cur[:, EQ_POS + 1:] == gold).float().mean().item()
        # majority-class baseline for per-token acc (task's answer distribution)
        g = gold.flatten().cpu().numpy()
        maj = np.bincount(g, minlength=10).max() / len(g)
        out[t] = dict(exact_match=em, tf_token_acc=tok_acc, greedy_token_acc=greedy_tok,
                      majority_token_baseline=float(maj))
    return out


def task_status(em, tok, maj):
    """(Superseded by task_status2 — kept because train_*.json store its output.)
    solved: EM>=0.95 ; partial: not solved but EM>=0.05 OR token acc >= baseline+0.5*(1-baseline)."""
    if em >= 0.95:
        return "solved"
    if em >= 0.05 or tok >= maj + 0.5 * (1 - maj):
        return "partial"
    return "failed"


_SHORTCUT = None


def shortcut_em():
    """Exact-match achievable by the best of a few CHEAP SHORTCUTS per task, by
    simulation (200k samples): per-position majority token; ADD/SUB digitwise
    without carry/borrow; CMP local compare only (ignore the prefix state);
    PAR local parity only; SMUL solved only for b_0 in {0,1} (zero / copy).
    A task is 'partial' only if its EM clears this baseline by >= 0.10."""
    global _SHORTCUT
    if _SHORTCUT is not None:
        return _SHORTCUT
    rng = np.random.default_rng(0)
    N = 200000
    out = {}
    for t in TASKS:
        A = rng.integers(0, 10, (N, ND)); B = rng.integers(0, 10, (N, ND))
        if t in BINARY_TASKS:
            A %= 2; B %= 2
        R = answers_all(torch.tensor(A), torch.tensor(B))[t].numpy()
        maj = np.array([np.bincount(R[:, k], minlength=10).argmax() for k in range(ND)])
        cands = [(R == maj).all(1).mean()]
        if t == "ADD": cands.append((R == (A + B) % 10).all(1).mean())
        if t == "SUB": cands.append((R == (A - B) % 10).all(1).mean())
        if t == "CMP": cands.append((R == np.sign(A - B) + 1).all(1).mean())
        if t == "PAR": cands.append((R == (A + B) % 2).all(1).mean())
        if t == "SMUL": cands.append(np.isin(B[:, 0], [0, 1]).mean())
        out[t] = float(max(cands))
    _SHORTCUT = out
    return out


def task_status2(task, em):
    """solved: EM >= 0.95; partial: shortcut+0.10 <= EM < 0.95; failed: below."""
    if em >= 0.95:
        return "solved"
    if em >= shortcut_em()[task] + 0.10:
        return "partial"
    return "failed"
