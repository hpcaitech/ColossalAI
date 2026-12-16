# CloudRobo-WM 1.2 RoboTwin training

This experimental entry integrates the matching official CloudRobo-WM 1.2 release with ColossalAI ZeRO-2. The official release must be on `PYTHONPATH`, and the release configuration, model assets, weights, and dataset must be available. Validated runs require the official input-validation receipt; `--smoke-unvalidated` permits only bounded experimental runs.

Use `python -m examples.worldmodel.cloudrobo_wm.train12 --help` for the required `--release`, `--data`, `--assets`, `--weights`, `--output`, and `--steps` arguments and the available training and audit options. Unless `--config` is supplied, the entry reads `configs/robotwin_posttrain_video_action.json` from the release directory. Launch distributed training with the appropriate PyTorch distributed launcher for your environment.

This entry is not the official 288-rank launcher. Verify numerical behavior and checkpoint compatibility for the intended configuration before using it for extended training. The experimental optimizer, kernel, and checkpointing options have configuration-specific validation boundaries.

## Acknowledgements

Thanks to the teams whose work this entry builds on; it integrates their release rather than reimplementing
it, and none of it is redistributed here.

- **[CloudRobo-WM](https://github.com/XPolicyLab/XPolicyLab/tree/main/policy/CloudRobo_WM)** -- our thanks to
  the CloudRobo team at Huawei Cloud for releasing this Ascend-native embodied world model, and to
  [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) (Apache-2.0) for distributing it as a RoboTwin 2.0
  adapter. The weights, the release code this entry expects on `PYTHONPATH` and
  `configs/robotwin_posttrain_video_action.json` all come from them, under their licence; obtain the release
  from the publisher rather than from this repository. The technical report is at
  [Barry-Liang/CloudRobo-WM](https://github.com/Barry-Liang/CloudRobo-WM).
- **[RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin)** (MIT) -- thanks for the manipulation benchmark
  and workspace the adapter is meant to sit inside, and that the release's post-training configuration targets.

What this directory contributes on top is the training entry and the ZeRO-2 integration. It is not the
official 288-rank launcher, as stated above.
