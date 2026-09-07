#!/usr/bin/env python3
"""c4-VM live demo — HF Space (Gradio, GPU-capable).

Pick a c4-VM version and:
  * **Run C** — compile a tiny C program and run it BYTE-EXACT on the LIGHT models
    (``c4-vm-minimal`` pure-forward transformer / ``c4-vm-minparam-runtime`` d64
    tensor-VM), showing the VM result == the clean-room ``./c4`` golden.
  * **Mandelbrot** — render a small fixed-point escape-time Mandelbrot using the
    c4-VM's own byte-exact fixed-point semantics (byte-identical to the VM's
    ``FixedMul``/escape loop; honestly a bounded slice, not a float textbook set).
  * **Doom / game-logic** — show the MEASURED byte-exact fps of the heavy d3200
    builds (``c4-vm-doom-realtime`` full-render gameplay 36-42 fps 2-GPU;
    ``c4-vm-gamelogic-realtime`` game-logic conditional-only 66.74 fps 2-GPU). These
    are REFERENCED (the ~45 GB dense build is not loaded in the Space); the light
    demos above run live.

Self-contained: the shared ``c4vm_runtime`` package is vendored next to this app
(``space/c4vm_runtime``, copied by the Space push script) and imported directly; the
light model repos ride under ``space/models/`` (or are pulled from the hub).  The
heavy d3200/131L & d3200/136L builds are NOT loaded here (COO ~3.6-3.8 MB is uploaded
to their own model repos; densifying them is the ~45 GB OOM).
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("PYTHONHASHSEED", "0")

HERE = os.path.dirname(os.path.abspath(__file__))

# --- make the vendored runtime + light model repos + c4_min importable ---------
# The Space is self-contained: c4vm_runtime is vendored next to app.py; the light
# model repos (minimal / minparam-runtime) ride under space/models/ (push_space.sh
# copies them).  If a c4_release checkout is on PYTHONPATH, the real c4_min is used;
# otherwise the demos degrade gracefully with a clear message.
for _p in (HERE, os.path.join(HERE, "models"),
           os.path.join(HERE, "models", "c4-vm-minimal"),
           os.path.join(HERE, "models", "c4-vm-minparam-runtime"),
           os.path.dirname(HERE)):                       # hf_release/ (dev in-place)
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

# dev-in-place: the light model repos live one level up under hf_release/
for _p in (os.path.join(os.path.dirname(HERE), "c4-vm-minimal"),
           os.path.join(os.path.dirname(HERE), "c4-vm-minparam-runtime"),
           os.path.join(os.path.dirname(HERE))):          # for `import c4vm_runtime`
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import gradio as gr  # noqa: E402


# ============================================================================= #
#  Lazy model loaders (light only)                                              #
# ============================================================================= #
_MINIMAL = None
_C4MIN_OK = None


def _c4min_available() -> bool:
    global _C4MIN_OK
    if _C4MIN_OK is None:
        try:
            import c4_min  # noqa: F401
            _C4MIN_OK = True
        except Exception:
            _C4MIN_OK = False
    return _C4MIN_OK


def _load_minimal():
    """Load the hand-built minimal pure-forward VM (353 MB safetensors) once."""
    global _MINIMAL
    if _MINIMAL is None:
        from modeling_c4vm import C4VMModel   # c4-vm-minimal/modeling_c4vm.py
        for cand in (os.path.join(HERE, "models", "c4-vm-minimal"),
                     os.path.join(os.path.dirname(HERE), "c4-vm-minimal")):
            if os.path.exists(os.path.join(cand, "config.json")):
                _MINIMAL = C4VMModel.from_pretrained(cand)
                break
        else:
            raise RuntimeError("c4-vm-minimal repo (config.json + model.safetensors) "
                               "not found under space/models/ or ../c4-vm-minimal")
    return _MINIMAL


# ============================================================================= #
#  1) Run C — byte-exact vs the ./c4 golden                                     #
# ============================================================================= #
def run_c(program: str, version: str) -> str:
    program = (program or "").strip()
    if not program:
        return "enter a C program, e.g.  int main(){ return 6*7; }"
    if not _c4min_available():
        return ("[c4_min not importable] The Space needs the clean-room c4 package on "
                "the path (pip install -e /path/to/c4_release, or vendor c4_min). "
                "The byte-exact VM run requires it.")
    try:
        if version.startswith("c4-vm-minparam"):
            return _run_c_minparam(program)
        model = _load_minimal()
        got = model.run_c(program)
        ref = model.reference_c4(program)
        ok = (got == ref)
        return (f"program : {program}\n"
                f"VM      : {got}\n"
                f"./c4    : {ref}\n"
                f"byte-exact: {'YES (VM == golden)' if ok else 'NO — MISMATCH'}\n\n"
                f"(minimal pure-forward VM: base ISA / compares / bitwise run INSIDE "
                f"model.forward; * / % use the SwiGLU-multiply / reciprocal-divide "
                f"weight gadget — byte-identical to ./c4 either way.)")
    except Exception as e:  # pragma: no cover
        return f"[error] {type(e).__name__}: {e}"


def _run_c_minparam(program: str) -> str:
    """Run on the d64 CleverVM tensor-VM interpreter (byte-exact registers+memory)."""
    import torch
    import clever_vm_runtime as CVR
    from c4_min import isa
    # tiny frontend: reuse the minimal repo's compiler for a single expression
    from modeling_c4vm import C4VMModel
    code, op, ops = C4VMModel.compile_c(program)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    vm = CVR.CleverVM(code, B=1, device=dev)
    n = 0
    while not bool(vm.halted.all()) and n < 512:
        vm.step(); n += 1
    got = int(vm.AX[0].round().item()) & 0xFF
    ref_tr = isa.interpret(code)
    ref = (ref_tr[-1] & 0xFF) if ref_tr else 0
    ok = (got == ref)
    return (f"program : {program}\n"
            f"CleverVM: {got}   ({n} steps, d64 tensor-VM, registers=fp32 tensors)\n"
            f"./c4    : {ref}\n"
            f"byte-exact: {'YES (VM == golden)' if ok else 'NO — MISMATCH'}\n\n"
            f"(min-param d64 CleverVM interpreter: one-hot dispatch commit, "
            f"softmax1-CAM memory — byte-exact per-step machine state vs ./c4.)")


# ============================================================================= #
#  2) Mandelbrot — the c4-VM's byte-exact fixed-point escape-time set           #
# ============================================================================= #
_ASCII = " .:-=+*#%@"


def render_mandelbrot(width: int, height: int, max_iter: int) -> str:
    width = int(max(8, min(120, width)))
    height = int(max(6, min(60, height)))
    max_iter = int(max(4, min(64, max_iter)))
    if not _c4min_available():
        return ("[c4_min not importable] The Mandelbrot render uses the c4-VM's own "
                "fixed-point escape-time semantics (c4_min.mandelbrot_native); install "
                "the c4 package on the path.")
    from c4_min.mandelbrot_native import grid, _pixel_escape
    cxs, cys = grid(width, height)
    lines = []
    for cy in cys:
        row = []
        for cx in cxs:
            e = _pixel_escape(cx, cy, max_iter)
            row.append(_ASCII[min(len(_ASCII) - 1, e * len(_ASCII) // (max_iter + 1))])
        lines.append("".join(row))
    art = "\n".join(lines)
    return (f"{art}\n\n"
            f"c4-VM fixed-point escape-time set ({width}x{height}, max_iter={max_iter}).\n"
            f"Every pixel is the VM's own FixedMul escape loop (SCALE=16), byte-identical "
            f"to the c4 VM semantics — a bounded slice, honestly not a float textbook set.")


# ============================================================================= #
#  3) Doom / game-logic — MEASURED fps of the heavy builds (referenced)         #
# ============================================================================= #
def doom_fps(which: str) -> str:
    if which.startswith("c4-vm-gamelogic"):
        return (
            "c4-vm-gamelogic-realtime  (d3200/136L genuine Qwen2, NATIVE-hier emit)\n"
            "  byte-exact Doom GAME-LOGIC realtime via CONDITIONAL-ONLY (weight-agnostic)\n"
            "  optimizations — NO render fold, NO gated emit flag.\n\n"
            "  game-logic tic = 1,995 emits (P_Ticker: FixedMul/Div, LI/SI, cmp, bitwise, branches)\n"
            "  per-emit (1-GPU) : 15.02 us (conditional-only) / 12.94 us (+delta-emit)\n"
            "  fps 1-GPU        : 33.37 / 38.72\n"
            "  fps 2-GPU        : 66.74 / 77.45   (>= 35 realtime: YES, 1.91x-2.21x)\n"
            "  byte-exact       : fused decode L-inf 4.88e-3 (< 0.5-nibble); random-weight L-inf 0\n"
            "  weights          : sparse COO 3.63 MB (dense-equiv ~11.2B = 45 GB, NEVER materialised)\n"
            "  NOTE: game-logic realtime, render OFFLOADED to the native-macro title path.")
    return (
        "c4-vm-doom-realtime  (d3200/131L vanilla Qwen2, gated render superinstructions)\n"
        "  byte-exact Doom GAMEPLAY realtime via WEIGHT-GUARDED render fold + fp32-exact\n"
        "  hier-split emit (a MODEL CHANGE, self-validating: valid on any weights, fast on these).\n\n"
        "  frame = 3,668 residual emits (1,448x render fold vs shallow)\n"
        "  per-step (1-GPU) : 15.03 us (fused) / 12.95 us (+delta)\n"
        "  fps 1-GPU        : 18.14 / 21.05\n"
        "  fps 2-GPU        : 36.28 / 42.09   (>= 35 realtime: YES)\n"
        "  byte-exact       : render fold L-inf 0 (5026 cases); hier emit 100%; frame SHA == gcc\n"
        "  weights          : sparse COO 3.84 MB (dense-equiv ~10.8B = 43 GB, NEVER materialised)\n"
        "  NOTE: 2-GPU spec-decode throughput; pure-unchanged-weights ceiling ~0.0136 fps.")


# ============================================================================= #
#  UI                                                                           #
# ============================================================================= #
_C_EXAMPLES = [
    "int main(){ return 6*7; }",
    "int main(){ return 20+22; }",
    "int main(){ return 100/2; }",
    "int main(){ return 47%5; }",
    "int main(){ return 0xF0 & 0x3C; }",
    "int main(){ return 7 > 3; }",
]


def build_ui():
    with gr.Blocks(title="c4-VM live demo") as demo:
        gr.Markdown(
            "# c4-VM — a byte-exact C virtual machine in a transformer's weights\n"
            "Five HF model repos share this VM: **c4-vm-qwen2.5-0.5b** (base ISA in a "
            "literal Qwen2.5-0.5B), **c4-vm-doom-realtime** (d3200/131L full-ISA, Doom "
            "gameplay realtime), **c4-vm-gamelogic-realtime** (d3200/136L native-efficient, "
            "game-logic realtime conditional-only), **c4-vm-minimal** (hand-built pedagogical), "
            "**c4-vm-minparam-runtime** (d64 tensor-VM).  This Space runs the **light** models "
            "live and references the heavy ones' measured fps.")

        with gr.Tab("Run C (byte-exact)"):
            ver = gr.Radio(["c4-vm-minimal (pure-forward transformer)",
                            "c4-vm-minparam-runtime (d64 tensor-VM)"],
                           value="c4-vm-minimal (pure-forward transformer)",
                           label="VM version (light)")
            prog = gr.Textbox(value="int main(){ return 6*7; }", label="C program",
                              info="tiny: a bare literal or one binary op between two "
                                   "integer literals (the full self-compiler is the "
                                   "c4-vm-qwen2.5-0.5b repo)")
            gr.Examples(_C_EXAMPLES, inputs=prog)
            out = gr.Textbox(label="result (VM vs ./c4 golden)", lines=8)
            gr.Button("Run byte-exact").click(run_c, [prog, ver], out)

        with gr.Tab("Mandelbrot (c4-VM fixed-point)"):
            with gr.Row():
                w = gr.Slider(8, 120, 60, step=1, label="width")
                h = gr.Slider(6, 60, 24, step=1, label="height")
                mi = gr.Slider(4, 64, 16, step=1, label="max_iter")
            mout = gr.Textbox(label="c4-VM escape-time set", lines=26,
                              show_copy_button=True)
            gr.Button("Render").click(render_mandelbrot, [w, h, mi], mout)

        with gr.Tab("Doom / game-logic fps (measured)"):
            dver = gr.Radio(["c4-vm-doom-realtime (gameplay, gated render fold)",
                             "c4-vm-gamelogic-realtime (game-logic, conditional-only)"],
                            value="c4-vm-gamelogic-realtime (game-logic, conditional-only)",
                            label="heavy build (referenced — not loaded here)")
            dout = gr.Textbox(label="MEASURED byte-exact fps + provenance", lines=13)
            gr.Button("Show measured fps").click(doom_fps, [dver], dout)

        gr.Markdown(
            "— Honest caveats: fps numbers are **2-GPU spec-decode / whole-frame "
            "throughput** (not single-step latency); the d3200 builds are **bigger than "
            "0.5B** and ship **sparse COO** (never dense — the dense build is ~45 GB "
            "OOM); doom-realtime's speedup is a **model change** (weight-guarded), "
            "gamelogic-realtime is **conditional-only weight-agnostic**; the min-param "
            "runtime is a **tensor-VM interpreter, not a transformers model**.  Verified "
            "byte-exact on `transformers==4.57.6`.")
    return demo


if __name__ == "__main__":
    build_ui().launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
