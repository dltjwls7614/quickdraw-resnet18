# Export preparation checks

- Python syntax: passed for every exported `.py` file using AST compilation.
- Shell syntax: passed for every exported `.sh` file with `bash -n`.
- Root baseline `verify.py`: passed, 14 CPU tests; includes a small CPU ResNet forward/backward plus prefix/policy checks.
- Team `test_stop_features.py`: passed for current (52) and history (63) dimensions. This VM lacks PyYAML, so the light check used a no-op YAML import shim; `PyYAML` is listed in `requirements-experiments.txt` for regular use.
- `artifacts/TEASER_CALIMERA/combination_checks.py`: passed.
- Validation partition: exact files and counts 10k/20k/20k; 50,000 unique IDs cover 0–49,999; SHA256 `2d9d4622878f7a05317cdb8a36df64a57aa1cbe97cb9df9f2c7a102db5e7e271`.
- No VM absolute paths remain in text files; internal runner import/path targets are present.
- No model/checkpoint, raw data, logits/feature cache, per-sketch CSV or result ZIP is inside the export. The one NPZ is the shared validation partition.
- `.gitignore` ignores model/cache patterns and permits the common validation partition to be tracked.
- `EXPORT_MANIFEST.csv` lists each payload file's path, byte size, and SHA256 (the manifest excludes itself).
- A local Git repository was initialized on branch `main`; no remote, commit, or push was created.
- `github_export.zip` was built without `.git` metadata and passed `ZipFile.testzip()`; see the adjacent `.sha256` file.
