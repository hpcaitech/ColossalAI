# DiffusionGemma training integration

Selected-canvas text training orchestration, shared Gemma experts, candidate
categorical objectives and checkpoint-budget inspection for phase-two 2C4.
See [scope, shared contract and commands](../../../docs/DIFFUSIONGEMMA-PREPARATION.md).

The training adapter is in `colossalai.shardformer.modeling.diffusion_gemma`;
this example's `training.py` preserves the original imports. Production callers
must supply a per-example objective. The common tiny numerical entry uses the
candidate `colossalai.nn.diffusion_categorical` extension; independent formulas
under `tests/test_diffusiongemma` are test-only.

2D2 API consolidation, full official multi-canvas/real data equivalence and
real eight-GPU ZeRO-3 smoke remain acceptance gates. A tiny report must not be
presented as real-weight training, convergence or multimodal full training.
