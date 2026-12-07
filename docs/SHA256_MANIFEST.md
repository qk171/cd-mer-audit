# Checking distributed assets

The [SHA-256 manifest](../SHA256SUMS) records every distributed file except the manifest itself. Run `python scripts/verify_repository.py` from the repository root to check the file bytes, the mask and results inventories, and the four comparator parameter counts. The command uses only the Python standard library. The release uses LF for source and documentation and preserves the supplied bytes of the CSVs and masks. GNU `sha256sum -c SHA256SUMS` can also verify the listed digests.

To check the exact contents of an extracted ZIP or a clean upload directory, run `python -B scripts/verify_repository.py --release` before generating figures or running models. This also detects files outside the manifest. The check skips Git metadata at the root. Local plots, private inputs and run outputs belong outside the upload directory.

| Mask | Shape | Type | Active pixels |
| --- | --- | --- | ---: |
| common_support_224.npy | 224 x 224 | uint8 | 38,733 |
| SYM112.npy | 112 x 112 | bool | 9,004 |

Use `python scripts/verify_repository.py --models` to check the mask metadata, symmetry, architecture parameter counts and the signed horizontal reflection. The hash manifest covers the files in this release. It does not certify historical timing, supply participant-level data, or independently validate scientific results.
