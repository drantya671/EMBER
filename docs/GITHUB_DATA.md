# Dataset and checkpoint on GitHub

The real checkpoint, metadata, full 2020 validation report and a saved real observation/prediction map are tracked under `models/real-20261019`. A fresh clone opens those measured results. Install `requirements-real.txt` with Python 3.12 for the matching model dependencies. Synthetic generation remains only in the separate CLI software smoke test, not the app.

The original 48.4 GB WildfireSpreadTS archive is mirrored by the **Publish original dataset** GitHub Actions workflow into the repository's Releases. It creates a draft and downloads exact byte ranges into parts below 2 GiB. The expected per-part SHA256 checksums in `scripts/dataset-checksums.json` were calculated from the complete local archive after verifying its published MD5. Every downloaded part and GitHub asset must match these checksums before publication. Interrupted runs resume by skipping already verified assets; incomplete downloads are retried. If the workflow fails, the release stays a draft: a draft or a running workflow is not a completed dataset upload. Check the Actions result before relying on the mirror.

The dataset release uses tag `wildfirespreadts-v1.0`. After successful publication, open:
https://github.com/drantya671/EMBER/releases/tag/wildfirespreadts-v1.0

A Git clone includes the model but does not download release attachments. Download all numbered parts and `dataset-manifest.json` from that release into one folder. For this private repository, use your signed-in GitHub account. Then run:

```bash
python scripts/restore_dataset.py --parts /path/to/downloaded-parts --out WildfireSpreadTS.zip
python scripts/extract_real_data.py --archive WildfireSpreadTS.zip --out data
python -m streamlit run app.py
```

Allow disk space for parts, the reassembled 48.4 GB archive, and extracted data. Reassembly verifies every part and the complete archive before renaming its temporary output. It never overwrites an existing ZIP. Extraction defaults to 2018–2020; the original archive also contains 2021, but storing it does not evaluate the final test.

New predictions use real event observations under `data/raw/<year>/<event>`. For a historical forecast, supply only observations through the chosen issue day. The full data and new generated runs remain ignored by Git to keep ordinary code clones small.

Dataset attribution: Sebastian Gerard, Yu Zhao, Josephine Sullivan (2023), *WildfireSpreadTS: A dataset of multi-modal time series for wildfire spread prediction*, v1.0, https://doi.org/10.5281/zenodo.8006177. License: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Archive bytes are unchanged; the GitHub mirror only splits them into smaller downloadable parts. Original archive MD5: `dc1a04e63ccc70037b277d585b8fe761`.

