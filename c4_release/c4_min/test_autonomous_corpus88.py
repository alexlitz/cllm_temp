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
