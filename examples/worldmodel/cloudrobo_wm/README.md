# CloudRobo-WM 1.2 RoboTwin training

This experimental entry integrates the matching official CloudRobo-WM 1.2 release with ColossalAI ZeRO-2. The official release must be on `PYTHONPATH`, and the release configuration, model assets, weights, and dataset must be available. Validated runs require the official input-validation receipt; `--smoke-unvalidated` permits only bounded experimental runs.

Use `python -m examples.worldmodel.cloudrobo_wm.train12 --help` for the required `--release`, `--data`, `--assets`, `--weights`, `--output`, and `--steps` arguments and the available training and audit options. Unless `--config` is supplied, the entry reads `configs/robotwin_posttrain_video_action.json` from the release directory. Launch distributed training with the appropriate PyTorch distributed launcher for your environment.

This entry is not the official 288-rank launcher. Verify numerical behavior and checkpoint compatibility for the intended configuration before using it for extended training. The experimental optimizer, kernel, and checkpointing options have configuration-specific validation boundaries.

## Acknowledgements

The model, its release configuration and the benchmark are not ours, and this entry does not redistribute any
of them -- it reads them from a release directory the operator supplies.

- **[CloudRobo-WM](https://github.com/XPolicyLab/XPolicyLab/tree/main/policy/CloudRobo_WM)**, the
  Ascend-native embodied world model released by Huawei Cloud in November 2026, distributed as a RoboTwin 2.0
  adapter in [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) (Apache-2.0). This directory integrates
  that release with ColossalAI ZeRO-2; the weights, the release code on `PYTHONPATH` and
  `configs/robotwin_posttrain_video_action.json` all come from it, and its licence governs their use. Obtain it
  from the publisher rather than from this repository. The technical report is at
  [Barry-Liang/CloudRobo-WM](https://github.com/Barry-Liang/CloudRobo-WM).
- **[RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin)** (MIT), the manipulation benchmark the release's
  post-training configuration targets -- the adapter is meant to sit inside a RoboTwin workspace.

What this directory adds is the training entry and the ZeRO-2 integration, not the model, the configuration or
the evaluation protocol. It is also not the official 288-rank launcher, as stated above.
