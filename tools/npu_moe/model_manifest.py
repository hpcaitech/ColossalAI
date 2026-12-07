"""Create, import and compare offline model manifests with the standard library.

Pass the exact model ID and revision from GPU 2G1. The create command hashes
existing files; import-tsv converts recorded digests without verifying file contents.
No command downloads models or infers a revision from a directory name. File
symlinks are followed by create, allowing Hugging Face snapshots to use their blob
cache. Directory symlinks are rejected rather than silently omitted.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import stat
import sys
import tempfile
from pathlib import Path, PurePosixPath

SCHEMA_VERSION = 1


def _path_key(path):
    return os.path.normcase(os.path.abspath(path))


def _hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
        after = os.fstat(stream.fileno())
    current = path.stat()
    identity = lambda value: (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)
    if identity(before) != identity(after) or identity(after) != identity(current):
        raise ValueError(f"File changed while hashing: {path}")
    return after.st_size, digest.hexdigest()


def create_manifest(root, model_id, revision, output=None):
    """Hash every regular file under ``root``, excluding the output manifest itself.

    Missing files, broken symlinks, unreadable directories and files changing while
    being read raise an error. No absolute local path is stored in the manifest.
    """
    root = Path(root).absolute()
    if not root.is_dir():
        if not root.exists():
            raise FileNotFoundError(root)
        raise NotADirectoryError(root)
    excluded = _path_key(output) if output is not None else None
    files = []

    def visit(directory):
        # scandir errors propagate; pathlib.rglob can hide some traversal errors.
        with os.scandir(directory) as entries:
            children = sorted(entries, key=lambda entry: entry.name)
        for child in children:
            path = Path(child.path)
            if excluded is not None and _path_key(path) == excluded:
                continue
            info = child.stat(follow_symlinks=True)
            if stat.S_ISDIR(info.st_mode):
                if child.is_symlink():
                    raise ValueError(f"Directory symlinks are not supported: {path}")
                visit(path)
            elif stat.S_ISREG(info.st_mode):
                size, sha256 = _hash_file(path)
                files.append({"path": path.relative_to(root).as_posix(), "size": size, "sha256": sha256})
            else:
                raise ValueError(f"Not a regular model file: {path}")

    visit(root)
    if not files:
        raise ValueError("Model directory contains no files")
    result = {
        "schema_version": SCHEMA_VERSION,
        "model_id": model_id,
        "revision": revision,
        "files": sorted(files, key=lambda entry: entry["path"]),
    }
    _validate_manifest(result)
    return result


def import_2g1_tsv(source, model_id, revision):
    """Convert an exact repo/revision selection from a GPU 2G1 MANIFEST.tsv.

    Required columns are repo, revision, path, bytes and sha256. Extra cache
    metadata columns are ignored, not verified. Every row must fit the header;
    file metadata is validated for selected rows only. This imports reference
    digests and never opens the referenced model files or infers identity.
    """
    for field, value in (("model_id", model_id), ("revision", revision)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Exact {field} must be a nonempty string")
    files = []
    try:
        with Path(source).open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.reader(stream, delimiter="\t", strict=True)
            header = next(rows, None)
            required = {"repo", "revision", "path", "bytes", "sha256"}
            if (
                not header
                or len(set(header)) != len(header)
                or any(not name or name.strip() != name for name in header)
                or not required.issubset(header)
            ):
                raise ValueError("TSV needs unique column names including repo, revision, path, bytes and sha256")
            for row in rows:
                if not row:
                    continue
                if len(row) != len(header):
                    raise ValueError(f"TSV line {rows.line_num} does not match the header field count")
                entry = dict(zip(header, row))
                if entry["repo"] != model_id or entry["revision"] != revision:
                    continue
                if re.fullmatch(r"[0-9]+", entry["bytes"]) is None:
                    raise ValueError(f"Invalid byte size on TSV line {rows.line_num}")
                files.append({"path": entry["path"], "size": int(entry["bytes"]), "sha256": entry["sha256"]})
    except csv.Error as error:
        raise ValueError(f"Malformed TSV: {error}") from error
    if not files:
        raise ValueError("TSV has no files matching the exact model_id and revision")
    result = {
        "schema_version": SCHEMA_VERSION,
        "model_id": model_id,
        "revision": revision,
        "files": sorted(files, key=lambda entry: entry["path"]),
    }
    _validate_manifest(result)
    return result


def _validate_manifest(value):
    if not isinstance(value, dict) or type(value.get("schema_version")) is not int:
        raise ValueError("Manifest must be an object with an integer schema_version")
    if value["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"Unsupported manifest schema: {value['schema_version']}")
    for field in ("model_id", "revision"):
        if not isinstance(value.get(field), str) or not value[field].strip():
            raise ValueError(f"Manifest {field} must be a nonempty string")
    if not isinstance(value.get("files"), list) or not value["files"]:
        raise ValueError("Manifest files must be a nonempty list")
    by_path = {}
    for entry in value["files"]:
        if not isinstance(entry, dict):
            raise ValueError("Each file entry must be an object")
        path = entry.get("path")
        if (
            not isinstance(path, str)
            or not path
            or "\x00" in path
            or "\\" in path
            or ":" in path
            or PurePosixPath(path).is_absolute()
            or any(part in ("", ".", "..") for part in path.split("/"))
        ):
            raise ValueError(f"File path must be normalized and relative: {path!r}")
        if path in by_path:
            raise ValueError(f"Duplicate file entry: {path}")
        if type(entry.get("size")) is not int or entry["size"] < 0:
            raise ValueError(f"Invalid file size: {path}")
        if not isinstance(entry.get("sha256"), str) or re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) is None:
            raise ValueError(f"Invalid SHA256: {path}")
        by_path[path] = {"size": entry["size"], "sha256": entry["sha256"]}
    return by_path


def compare_manifests(expected, actual):
    """Compare identity and complete file sets; ignore optional provenance fields."""
    expected_files = _validate_manifest(expected)
    actual_files = _validate_manifest(actual)
    metadata = [
        {"field": field, "expected": expected[field], "actual": actual[field]}
        for field in ("model_id", "revision")
        if expected[field] != actual[field]
    ]
    missing = sorted(expected_files.keys() - actual_files.keys())
    unexpected = sorted(actual_files.keys() - expected_files.keys())
    changed = [
        {"path": path, "expected": expected_files[path], "actual": actual_files[path]}
        for path in sorted(expected_files.keys() & actual_files.keys())
        if expected_files[path] != actual_files[path]
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "match": not (metadata or missing or unexpected or changed),
        "metadata_mismatches": metadata,
        "missing_files": missing,
        "unexpected_files": unexpected,
        "changed_files": changed,
    }


def _write_json(output, value):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=output.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create", help="Hash an existing model snapshot")
    create.add_argument("--root", required=True, type=Path)
    create.add_argument("--model-id", required=True)
    create.add_argument("--revision", required=True, help="Exact GPU 2G1 revision")
    create.add_argument("--output", required=True, type=Path)
    import_tsv = commands.add_parser("import-tsv", help="Convert recorded GPU 2G1 digests; does not verify model bytes")
    import_tsv.add_argument("--input", required=True, type=Path, help="Original MANIFEST.tsv")
    import_tsv.add_argument("--model-id", required=True, help="Exact repo column value")
    import_tsv.add_argument("--revision", required=True, help="Exact revision column value; never inferred")
    import_tsv.add_argument("--output", required=True, type=Path)
    compare = commands.add_parser("compare", help="Compare complete GPU and NPU manifests")
    compare.add_argument("--expected", required=True, type=Path)
    compare.add_argument("--actual", required=True, type=Path)
    compare.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    error_output = None
    try:
        if args.command == "create":
            result = create_manifest(args.root, args.model_id, args.revision, output=args.output)
            _write_json(args.output, result)
            print(f"Created manifest for {len(result['files'])} files")
            return 0
        if args.command == "import-tsv":
            if _path_key(args.output.resolve()) == _path_key(args.input.resolve()):
                raise ValueError("Import output must not overwrite the input TSV")
            result = import_2g1_tsv(args.input, args.model_id, args.revision)
            _write_json(args.output, result)
            print(f"Imported reference manifest for {len(result['files'])} files; model contents were not verified")
            return 0
        if args.output is not None:
            if _path_key(args.output.resolve()) in {
                _path_key(args.expected.resolve()),
                _path_key(args.actual.resolve()),
            }:
                raise ValueError("Comparison output must not overwrite an input manifest")
            error_output = args.output
        expected = json.loads(args.expected.read_text(encoding="utf-8-sig"))
        actual = json.loads(args.actual.read_text(encoding="utf-8-sig"))
        result = compare_manifests(expected, actual)
        if args.output is not None:
            _write_json(args.output, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["match"] else 1
    except (OSError, ValueError) as error:
        print(f"Manifest error: {error}", file=sys.stderr)
        if error_output is not None:
            try:
                _write_json(
                    error_output,
                    {"schema_version": SCHEMA_VERSION, "status": "error", "match": False, "error": str(error)},
                )
            except (OSError, ValueError) as report_error:
                print(f"Could not write error report: {report_error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
