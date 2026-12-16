from examples.worldmodel.cloudrobo_wm.sampling12 import AccumulatingRankBatchSampler, gradient_order_from_template


class Sampler:
    quantum = 12
    samples_per_epoch = 24
    epoch = 0
    committed = {"position": 0}

    def __iter__(self):
        return iter((i, i) for i in range(self.committed["position"], self.samples_per_epoch))


def test_accumulation_yields_global_stream_once_and_resumes():
    samplers = [Sampler(), Sampler()]
    batches = [list(AccumulatingRankBatchSampler(s, r, 2, 2, 3)) for r, s in enumerate(samplers)]
    assert len(batches[0]) == 6
    for micro in range(6):
        assert batches[0][micro] + batches[1][micro] == [(i, i) for i in range(micro * 4, micro * 4 + 4)]
    samplers[0].committed = {"position": 12}
    resumed = list(AccumulatingRankBatchSampler(samplers[0], 0, 2, 2, 3))
    assert resumed == batches[0][3:]


def test_rejects_wrong_quantum():
    import pytest

    with pytest.raises(ValueError, match="quantum"):
        AccumulatingRankBatchSampler(Sampler(), 0, 2, 1, 3)


def test_gradient_order_keeps_matching_shapes_and_prepends_new_heads():
    from types import SimpleNamespace

    params = {name: SimpleNamespace(shape=shape) for name, shape in [("a", (2,)), ("b", (3,)), ("new", (4,))]}
    template = {
        "version": "cloudrobo_wm.gradient_order.v1",
        "parameters": ["b", "a", "old"],
        "shapes": {"b": [9], "a": [2], "old": [1]},
    }
    assert gradient_order_from_template(params, template) == ["new", "b", "a"]
