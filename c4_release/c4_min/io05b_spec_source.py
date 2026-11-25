"""Builder-interface shim for c4_min/spec_qwen05b.py / fast_qwen05b.py drivers: the 0.5B I/O build
with I/O on and empty stdin (input section = [T_IEOF]).  Everything else is the v2 builder's."""
from . import autonomous_qwen05b_divmod_endpark as _EP
from . import autonomous_qwen05b_io as _IO


def build_prompt(code):
    return _IO.build_prompt_io(code, [_IO.T_IEOF])


def build(*args, **kwargs):
    return _IO.build_io("neural", *args, **kwargs)


def __getattr__(name):
    return getattr(_EP, name)
