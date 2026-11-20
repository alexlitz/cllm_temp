"""Guard the lockstep harness against false passes and wrong diagnostics."""
from types import SimpleNamespace

from run_machine_fp32 import validate_steps


class FakeMachine:
    def __init__(self, transitions=(), *, halted=False):
        self.state = (4, 0, 128, 128)
        self.halted = [halted]
        self.io = SimpleNamespace(stdout=bytearray())
        self.transitions = iter(transitions)

    def step(self):
        self.state, self.halted[0], text = next(self.transitions)
        self.io.stdout.extend(text)


class FakeReplica:
    def __init__(self, transitions=(), *, halted=False):
        self.pc, self.ax, self.sp, self.bp = 4, 0, 128, 128
        self.halted = halted
        self.stdout = bytearray()
        self.transitions = iter(transitions)

    def step(self, _):
        state, self.halted, text = next(self.transitions)
        self.pc, self.ax, self.sp, self.bp = state
        self.stdout.extend(text)


def check(machine, replica, steps):
    return validate_steps(machine, replica, [(1, i) for i in range(8)],
                          [100+i for i in range(8)], steps,
                          state_of=lambda m: m.state, progress_every=0)


def test_zero_steps_and_initial_halt_do_not_invent_a_transition():
    for steps, halted in ((0, False), (100, True)):
        result = check(FakeMachine(halted=halted), FakeReplica(halted=halted), steps)
        assert result['ok']
        assert result['executed_steps'] == result['verified_steps'] == 0


def test_initial_halt_disagreement_fails_before_execution():
    result = check(FakeMachine(halted=True), FakeReplica(), 100)
    assert not result['ok']
    assert result['executed_steps'] == 0
    assert result['first_divergence']['machine_halted']
    assert not result['first_divergence']['replica_halted']


def test_output_mismatch_fails_even_when_registers_match():
    machine = FakeMachine([((1, 7, 128, 128), False, b'A')])
    replica = FakeReplica([((1, 7, 128, 128), False, b'B')])
    result = check(machine, replica, 1)
    assert not result['ok']
    assert result['executed_steps'] == 1 and result['verified_steps'] == 0
    assert result['first_divergence']['before_pc'] == 4
    assert result['first_divergence']['source_pc'] == 104
    assert result['first_divergence']['instruction'] == (1, 4)


def test_halt_after_one_transition_counts_one_and_stops():
    transition = [((1, 7, 128, 128), True, b'OK')]
    result = check(FakeMachine(transition), FakeReplica(transition), 100)
    assert result['ok'] and result['halted']
    assert result['executed_steps'] == result['verified_steps'] == 1
    assert result['stdout_equal'] and result['stdout_bytes'] == 2
