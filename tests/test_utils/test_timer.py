import pytest

from colossalai.utils import timer as timer_module
from colossalai.utils.timer import MultiTimer


class _FakeAccelerator:
    def synchronize(self):
        pass


@pytest.fixture(autouse=True)
def fake_accelerator(monkeypatch):
    monkeypatch.setattr(timer_module, "get_accelerator", lambda: _FakeAccelerator())


def _make_timer_with_history():
    multi_timer = MultiTimer()
    for name in ("forward", "backward"):
        multi_timer.start(name)
        multi_timer.stop(name, keep_in_history=True)
    return multi_timer


def test_reset_named_timer_keeps_others():
    multi_timer = _make_timer_with_history()
    multi_timer.reset("forward")
    assert not multi_timer.get_timer("forward").has_history
    assert multi_timer.get_timer("backward").has_history


def test_reset_all_timers():
    multi_timer = _make_timer_with_history()
    multi_timer.reset()
    for _, timer in multi_timer:
        assert not timer.has_history


def test_reset_is_noop_when_off():
    multi_timer = MultiTimer(on=False)
    multi_timer.reset()
    assert multi_timer.stop("forward", keep_in_history=True) is None


if __name__ == "__main__":
    pytest.main([__file__])
