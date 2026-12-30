import pytest

from colossalai.cluster import ProcessGroupMesh
from colossalai.pipeline.stage_manager import PipelineStageManager


class _FakePipelineMesh:
    """A one-axis mesh that needs no process group, enough for layer assignment."""

    def __init__(self, num_stages: int, stage: int) -> None:
        self.shape = (num_stages,)
        self._coord = (stage,)

    def size(self, dim=None):
        return self.shape if dim is None else self.shape[dim]

    def coordinate(self, dim=None):
        return self._coord if dim is None else self._coord[dim]

    ravel = staticmethod(ProcessGroupMesh.ravel)

    def get_group_along_axis(self, axis, indices_at_axis=None, backend=None):
        return None


def _stage_manager(stage: int, use_zbv: bool, num_layers_per_stage):
    return PipelineStageManager(
        _FakePipelineMesh(num_stages=2, stage=stage),
        pipeline_axis=0,
        enable_interleave=True,
        use_zbv=use_zbv,
        num_model_chunks=2,
        num_layers_per_stage=num_layers_per_stage,
    )


# 2 stages x 2 model chunks: one entry per (chunk, stage), in the same order as
# PipelineGradientCheckpointConfig.num_ckpt_layers_per_stage.
NUM_LAYERS_PER_STAGE = [1, 2, 3, 2]
EXPECTED = {
    # interleaved: device s holds entries s and s + num_stages
    False: {0: [[0, 1], [3, 6]], 1: [[1, 3], [6, 8]]},
    # zbv: device s holds entries s and 2 * num_stages - 1 - s
    True: {0: [[0, 1], [6, 8]], 1: [[1, 3], [3, 6]]},
}


@pytest.mark.parametrize("use_zbv", [False, True])
@pytest.mark.parametrize("stage", [0, 1])
def test_custom_layers_per_stage_with_model_chunks(stage: int, use_zbv: bool):
    stage_manager = _stage_manager(stage, use_zbv, NUM_LAYERS_PER_STAGE)

    layers_per_stage = stage_manager.distribute_layers(sum(NUM_LAYERS_PER_STAGE))
    assert layers_per_stage == NUM_LAYERS_PER_STAGE

    stage_indices = [[int(start), int(end)] for start, end in stage_manager.get_stage_index(layers_per_stage)]
    assert stage_indices == EXPECTED[use_zbv][stage]


@pytest.mark.parametrize("use_zbv", [False, True])
def test_custom_layers_per_stage_needs_one_entry_per_model_chunk(use_zbv: bool):
    # one entry per device is not enough when each device holds two model chunks
    with pytest.raises(ValueError, match="num_layers_per_stage"):
        _stage_manager(0, use_zbv, [4, 4])
