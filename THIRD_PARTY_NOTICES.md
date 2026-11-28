# Third-party source and data notices

## Team stop-score implementation

- Source provided to this project as `quickdraw-early-classification-main.zip`.
- Source ZIP SHA256: `66ee13ee0c32bed46c8bad48338cc95a91108bf16938aa1ca35ce8df994a62b2`.
- ZIP archive comment: `a560c03b160e9053276dae941137ea808a7c82dd`. The archive contained no Git metadata, so this value is recorded as an archive comment rather than independently verified Git history.
- Source URL supplied by the user: [tony3ynot/quickdraw-early-classification](https://github.com/tony3ynot/quickdraw-early-classification). This URL is user-provided; it was not used to fetch or verify the archive during this export.
- No upstream Git history was included or independently verified. The archive comment (`a560c03b160e9053276dae941137ea808a7c82dd`) is not treated as a confirmed upstream commit.
- No LICENSE/NOTICE file was present in the supplied archive. License terms remain unverified; do not infer or add a license. Confirm redistribution terms with the source owner before making this repository public.
- The export carries the relevant original files under `vendor/quickdraw-early-classification-main/`: `qd/agc.py`, `qd/common.py`, `qd/policies.py`, `qd/stop_scores.py`, the common baseline config, tests, and `data_splits/validation_partitions.npz`.
- Those vendor files were copied from the supplied archive without intended source edits. Project-specific ResNet adapters, runners, stage controls and result packaging are maintained outside the vendor directory.
- The validation partition file SHA256 is `2d9d4622878f7a05317cdb8a36df64a57aa1cbe97cb9df9f2c7a102db5e7e271`.

## QuickDraw data

The QuickDraw Sketch-RNN data is not included. The upstream project README identifies the official Google QuickDraw Sketch-RNN source. See [Google Creative Lab QuickDraw dataset](https://github.com/googlecreativelab/quickdraw-dataset). Follow that dataset's own terms and attribution requirements when obtaining data.
