# DiffusionGemma preparation

CPU training orchestration and checkpoint-budget inspection for phase-two 2C4.
See [scope, shared 2D2 contract and commands](../../../docs/DIFFUSIONGEMMA-PREPARATION.md).

The training model requires an injected per-example objective. The reference
functions under `tests/test_diffusiongemma` are test-only. Production shared
corruption/loss integration, shared Gemma expert replacement, CUDA numerical
acceptance and real eight-GPU ZeRO-3 smoke remain pending.
