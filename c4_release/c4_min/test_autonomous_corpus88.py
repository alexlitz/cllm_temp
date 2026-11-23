"""CPU fake-model regressions for the strict corpus batch driver."""
from types import SimpleNamespace
import pytest
import torch
from c4_min import validate_autonomous_corpus88 as C


class ScriptedModel(torch.nn.Module):
    def __init__(self,scripts):
        super().__init__()
        self.anchor=torch.nn.Parameter(torch.zeros(()))
        self.scripts=scripts
        self.inputs=[]
    def forward(self,**kwargs):
        self.inputs.append(kwargs['input_ids'].tolist())
        step=len(self.inputs)-1
        logits=torch.full((len(self.scripts),1,10),-100.0)
        for index,script in enumerate(self.scripts):
            logits[index,0,script[min(step,len(script)-1)]]=100.0
        return SimpleNamespace(logits=logits)


def run(model,limits=(5,5),budget=100,seconds=10,clock=None):
    options={} if clock is None else dict(clock=clock)
    return C.run_token_batch(SimpleNamespace(T_HALT=9),model,[[3,4],[5,6]],
                             list(limits),seconds,budget,**options)


def test_early_halt_uses_own_later_outputs_without_extending_checked_trace():
    model=ScriptedModel([[9,7,8],[1,2,9]])
    streams,rows,shared=run(model)
    assert streams==[[9],[1,2,9]]
    assert model.inputs==[[[3,4],[5,6]],[[9],[1]],[[7],[2]]]
    assert shared['physical_forward_calls']==3
    assert shared['checked_prefix_tokens']==4 and shared['total_lane_outputs']==6
    assert rows[0]['post_termination_forward_calls']==2
    assert not C.compare_tokens(streams[0],[1,9])['exact']
    assert C.compare_tokens(streams[1],[1,2,9])['exact']


def test_wrong_token_cannot_hide_behind_passing_batch_member():
    streams,rows,shared=run(ScriptedModel([[1,8,9],[1,2,9]]))
    verdicts=[C.compare_tokens(s,[1,2,9])['exact'] for s in streams]
    assert verdicts==[False,True]
    assert all(r['termination']=='halt' for r in rows)
    assert shared['physical_forward_calls']==3


def test_nonhalting_stream_hits_declared_limit_and_keeps_other_prefix():
    streams,rows,shared=run(ScriptedModel([[9,7,8],[1,2,3]]),limits=(5,3))
    assert streams==[[9],[1,2,3]]
    assert [r['termination'] for r in rows]==['halt','token_budget']
    assert shared['physical_forward_calls']==3
    assert not C.compare_tokens(streams[1],[1,2,9])['exact']


def test_total_budget_stops_remaining_stream_without_overrun():
    streams,rows,shared=run(ScriptedModel([[9,7,8],[1,2,9]]),budget=2)
    assert streams==[[9],[1]]
    assert [r['termination'] for r in rows]==['halt','total_token_budget']
    assert shared['checked_prefix_tokens']==2 and shared['physical_forward_calls']==1


def test_wall_watchdog_does_not_call_model_after_deadline():
    ticks=iter([0.,2.,2.])
    model=ScriptedModel([[1,9],[1,9]])
    streams,rows,shared=run(model,seconds=1,clock=lambda:next(ticks))
    assert streams==[[],[]] and model.inputs==[]
    assert all(r['termination']=='wall_timeout' for r in rows)
    assert shared['physical_forward_calls']==0


def test_unequal_prompts_are_rejected_instead_of_padded():
    model=ScriptedModel([[9],[9]])
    with pytest.raises(AssertionError):
        C.run_token_batch(SimpleNamespace(T_HALT=9),model,[[1],[1,2]],[5,5],10,100)
    assert model.inputs==[]


def test_mid_batch_error_preserves_halted_member_partial_prefix_and_counts(monkeypatch):
    # Use a small token vocabulary so this exercises the full post-generation
    # verdict path without constructing the stock model or allocating GPU memory.
    A=SimpleNamespace(T_HALT=9,T_END=8,T_MST=7,T_MNP=6,SP_INIT=0x10000,
                      M_IDS=dict(zip(('PC','AX','SP','BP','STK'),range(1,6))),
                      T_BYTE=lambda value:value&255)
    complete=C.frame_tokens(A,dict(pc=1,ax=0,sp=A.SP_INIT,bp=A.SP_INIT,stk=0,mrow=None))+[A.T_HALT]
    assert len(complete)==36

    class FailingModel(ScriptedModel):
        def __init__(self):
            super().__init__([complete+[7,8],[1]*40])
            self.attempts=0
        def forward(self,**kwargs):
            self.attempts+=1
            if self.attempts==38:
                raise RuntimeError('injected forward failure')
            return super().forward(**kwargs)

    model=FailingModel()
    original=model.forward
    actual_reference=C.reference
    reference_calls=[]
    def reference_after_generation(*args,**kwargs):
        assert model.attempts==38
        reference_calls.append(True)
        return actual_reference(*args,**kwargs)
    monkeypatch.setattr(C,'reference',reference_after_generation)
    streams,rows,shared=C.run_token_batch(A,model,[[3,4],[5,6]],[100,100],10,200)
    assert model.forward==original
    assert streams==[complete,[1]*37]
    assert [row['termination'] for row in rows]==['halt','execution_error']
    assert shared['physical_forward_calls']==37
    assert shared['attempted_physical_forward_calls']==38
    assert shared['failed_physical_forward_calls']==1
    assert shared['total_lane_outputs']==74
    assert shared['checked_prefix_tokens']==73
    assert rows[0]['post_termination_forward_calls']==1
    assert rows[1]['post_termination_forward_calls']==0
    assert not reference_calls  # The model never consults the reference.

    finished=[]
    for code,stream,execution in zip(([C.isa.Instr(C.isa.HALT,0)],
                                    [C.isa.Instr(C.isa.NOP,0),C.isa.Instr(C.isa.HALT,0)]),
                                   streams,rows):
        finished.append(C.finish_case(A,code,10,0,stream,execution))
    assert [row['verdict'] for row in finished]==['pass','execution_error']
    assert finished[0]['token_comparison']['exact']
    assert finished[1]['emitted_ids']==[1]*37
    assert 'injected forward failure' in finished[1]['error']
    report=dict(programs=[dict(selected=True,**row) for row in finished],batches=[shared])
    summary=C.summarize(report)
    assert summary['model_passes']==1
    assert summary['checked_model_prefix_tokens']==73
    assert summary['physical_model_forward_calls']==37
    assert summary['attempted_physical_model_forward_calls']==38


def test_one_forward_may_finish_after_watchdog_deadline_and_reports_overrun():
    ticks=iter([0.,0.,2.,2.,2.])
    streams,rows,shared=run(ScriptedModel([[9],[9]]),seconds=1,clock=lambda:next(ticks))
    assert streams==[[9],[9]]
    assert [row['termination'] for row in rows]==['halt','halt']
    assert shared['wall_watchdog']=='between_forwards'
    assert shared['wall_budget_overrun_seconds']==1
    assert all(row['prefix_wall_budget_overrun_seconds']==1 for row in rows)
