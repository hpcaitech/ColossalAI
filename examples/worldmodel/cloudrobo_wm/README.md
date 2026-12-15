# CloudRobo-WM 1.2 RoboTwin training

This experimental entry integrates the matching official CloudRobo-WM 1.2 release with ColossalAI ZeRO-2. The official release must be on `PYTHONPATH`, and the release configuration, model assets, weights, and dataset must be available. Validated runs require the official input-validation receipt; `--smoke-unvalidated` permits only bounded experimental runs.

Use `python -m examples.worldmodel.cloudrobo_wm.train12 --help` for the required `--release`, `--data`, `--assets`, `--weights`, `--output`, and `--steps` arguments and the available training and audit options. Unless `--config` is supplied, the entry reads `configs/robotwin_posttrain_video_action.json` from the release directory. Launch distributed training with the appropriate PyTorch distributed launcher for your environment.

This entry is not the official 288-rank launcher. Verify numerical behavior and checkpoint compatibility for the intended configuration before using it for extended training. The experimental optimizer, kernel, and checkpointing options have configuration-specific validation boundaries.
