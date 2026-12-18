import pytest

from colossalai.utils.common import disposable

pytestmark = pytest.mark.cpu


def test_disposable_retries_after_failed_call():
    calls = []

    @disposable
    def initialize():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("transient failure")
        return "initialized"

    with pytest.raises(RuntimeError, match="transient failure"):
        initialize()

    assert initialize() == "initialized"
    assert initialize() is None
    assert len(calls) == 2


def test_disposable_calls_once_after_success():
    calls = []

    @disposable
    def initialize():
        calls.append(1)
        return "initialized"

    assert initialize() == "initialized"
    assert initialize() is None
    assert initialize() is None
    assert len(calls) == 1
