# Pinned LLaDA2 test fixtures

The config and two Python modules per model are verbatim Apache-2.0 source
files from inclusionAI. Each upstream model card identifies the license.
The original copyright notices are preserved. See LICENSE for the terms.

- [LLaDA2.1-mini](https://huggingface.co/inclusionAI/LLaDA2.1-mini/tree/20e64e2ad21644d0e5248586ed9c942cdd45de0f)
- [LLaDA2.2-mini](https://huggingface.co/inclusionAI/LLaDA2.2-mini/tree/e4f77d25ab5ca86f2223c6cdc6a72b887e20c8a5)

The offline test loader verifies SHA256 against each manifest before importing
these files. To refresh, copy just the files listed in the manifest from the
pinned revision and update their digests. Keep adaptations in ColossalAI.
No weights, tokenizer or generation assets are included.
