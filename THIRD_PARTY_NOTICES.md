# Third-party notices

This repository is Apache-2.0 (see [LICENSE](LICENSE)). It also ships third-party material that carries its own
licence, which the root licence does not cover. This file is the inventory of that material, so that it can be
found without walking the tree -- it is not a substitute for the per-file notices, which are authoritative.

| Path | What | Licence | Text |
| --- | --- | --- | --- |
| [examples/worldmodel/cosmos3/vendor/](examples/worldmodel/cosmos3/vendor/) | The DROID data pipeline from NVIDIA's cosmos-framework, copied verbatim | OpenMDW-1.1 | [vendor/LICENSE-OpenMDW-1.1](examples/worldmodel/cosmos3/vendor/LICENSE-OpenMDW-1.1) |
| [examples/images/diffusion/](examples/images/diffusion/) | Stable Diffusion training example | CreativeML Open RAIL-M | [examples/images/diffusion/LICENSE](examples/images/diffusion/LICENSE) |
| [examples/language/gpt/titans/](examples/language/gpt/titans/) | Titans GPT example | Apache-2.0 | [examples/language/gpt/titans/LICENSE](examples/language/gpt/titans/LICENSE) |

## OpenMDW-1.1, under `examples/worldmodel/cosmos3/vendor/`

Copied from [NVIDIA/cosmos-framework](https://github.com/NVIDIA/cosmos-framework) at commit `5950e7b4`;
[vendor/README.md](examples/worldmodel/cosmos3/vendor/README.md) records what was taken, what was left out and
how to re-copy from a newer commit.

OpenMDW-1.1 asks two things of a redistribution: ship a copy of the agreement, and retain the copyright and
origin notices. Both are met by keeping the copy byte-identical to upstream, which is also what makes checking
this example against a newer upstream one `diff -r`. Two consequences worth stating, because both look like
cleanups:

- The tree is excluded from `autoflake`, `isort` and `black` in [.pre-commit-config.yaml](.pre-commit-config.yaml).
  Reformatting it would end the property above.
- 35 of the 36 files carry `SPDX-FileCopyrightText` and `SPDX-License-Identifier` headers; the remaining one
  (`cosmos_framework/data/generator/action/action_caption_attribute_adapter.py`) carries the same copyright notice as a banner
  comment instead. Do not add an SPDX header to it: the notice obligation is already met, and editing the file
  would break byte-identity.

## CreativeML Open RAIL-M, under `examples/images/diffusion/`

Unlike the other two, this licence carries **use-based restrictions** (its Attachment A). Anything derived from
or distributed with that example inherits them.

## Adapted code elsewhere

Files adapted from other projects -- NVIDIA, Microsoft/DeepSpeed, Meta, ByteDance, Google and HuggingFace among
them -- keep their original copyright headers and are distributed under this repository's Apache-2.0. They are
not listed here individually; the headers on those files are the record.
