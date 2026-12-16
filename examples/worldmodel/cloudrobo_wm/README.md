# CloudRobo-WM 1.2 RoboTwin training

This experimental entry integrates the matching official CloudRobo-WM 1.2 release with ColossalAI ZeRO-2. The official release must be on `PYTHONPATH`, and the release configuration, model assets, weights, and dataset must be available. Validated runs require the official input-validation receipt; `--smoke-unvalidated` permits only bounded experimental runs.

Use `python -m examples.worldmodel.cloudrobo_wm.train12 --help` for the required `--release`, `--data`, `--assets`, `--weights`, `--output`, and `--steps` arguments and the available training and audit options. Unless `--config` is supplied, the entry reads `configs/robotwin_posttrain_video_action.json` from the release directory. Launch distributed training with the appropriate PyTorch distributed launcher for your environment.

This entry is not the official 288-rank launcher. Verify numerical behavior and checkpoint compatibility for the intended configuration before using it for extended training. The experimental optimizer, kernel, and checkpointing options have configuration-specific validation boundaries.

## Acknowledgements

Thanks to the teams whose work this entry builds on; it integrates their release rather than reimplementing
it, and none of it is redistributed here.

- **[CloudRobo-WM](https://gitcode.com/cloudrobo-lab/CloudRobo-WM)** -- our thanks to the CloudRobo team at
  Huawei Cloud for releasing this Ascend-native embodied world model together with its weights, post-training
  code and evaluation recipes. The release this entry expects on `PYTHONPATH`, the weights, and
  `configs/robotwin_posttrain_video_action.json` all come from there. It is covered by the **CloudRobo-WM
  License Agreement**, not by this repository's Apache-2.0 licence: read it and obtain the release from the
  publisher rather than from here. Before that repository existed we worked against the RoboTwin 2.0 adapter
  in [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab), and our thanks go there too.
- **[RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin)** (MIT) -- thanks for the manipulation benchmark
  and workspace that the release's post-training configuration targets.

What this directory contributes on top is the training entry and the ZeRO-2 integration. It is not the
official 288-rank launcher, as stated above.
