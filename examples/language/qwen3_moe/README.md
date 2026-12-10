# Qwen3-MoE examples

These examples include offline model verification and the [eight-NPU TP2 smoke recipe](npu_tp2/README.md).

## Verify offline model snapshots

[model_manifest.py](model_manifest.py) checks that a local model snapshot matches
the GPU 2G1 reference. It uses only the Python standard library and is independent
of the training device and parallel topology.

Run the commands below from the repository root. Set:

- `MODEL`: the local model snapshot directory.
- `MODEL_ID` and `REVISION`: the exact repository ID and revision recorded by GPU 2G1.
- `MANIFEST_TSV`: the GPU 2G1 TSV containing `repo`, `revision`, `path`, `bytes` and `sha256` columns.
- `VERIFY_OUT`: a directory outside the model snapshot for generated manifests and the comparison report.

```bash
python examples/language/qwen3_moe/model_manifest.py import-tsv \
  --input "$MANIFEST_TSV" --model-id "$MODEL_ID" --revision "$REVISION" \
  --output "$VERIFY_OUT/reference.json"

python examples/language/qwen3_moe/model_manifest.py create \
  --root "$MODEL" --model-id "$MODEL_ID" --revision "$REVISION" \
  --output "$VERIFY_OUT/local.json"

python examples/language/qwen3_moe/model_manifest.py compare \
  --expected "$VERIFY_OUT/reference.json" --actual "$VERIFY_OUT/local.json" \
  --output "$VERIFY_OUT/comparison.json"
```

`import-tsv` converts recorded digests without reading the referenced model files.
`create` reads the local files and computes their sizes and SHA256 digests.
`compare` checks model identity and the complete file inventory, reporting missing,
added or changed files. It returns 0 for a match, 1 for a mismatch and 2 for an
input or I/O error.

The tool does not download models or infer a revision from the directory name.
Keep the reference manifest and comparison report with the experiment evidence.
