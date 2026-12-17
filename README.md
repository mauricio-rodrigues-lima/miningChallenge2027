# Observed Branching of Shared Agent Skill Files

Open [the executed Python notebook](Notebooks/Observed%20Branching%20of%20Shared%20Agent%20Skill%20Files/Paper1-replication.ipynb) alongside its scripts and manifests. Install Python 3.12, then run `python -m pip install -r requirements.txt` from the [paper folder](Notebooks/Observed%20Branching%20of%20Shared%20Agent%20Skill%20Files/). Use a local Jupyter Python kernel. With the default switches the notebook reads the recorded summaries, checks the reported values, and renders the figures.

## Recompute from the sources

Install Git and curl. Enable `DOWNLOAD_PUBLIC_TABLES` to download the exact Parquet files and validate SHA-256. Enable `DOWNLOAD_REPOSITORIES` to restore bare Git clones and check the pinned commit IDs. Enable RECOMPUTE_RQ1 and RECOMPUTE_RQ2 for the analyses you want to replay. The manifest fixes the 10,000 repositories and their commit tips. Restore attempts report any unavailable pinned objects.

Set `WORK_DIR`, `DATA_DIR`, and `GIT_CACHE_DIR` in the notebook to use working storage outside the paper folder. The notebook can reuse existing inputs in the original workspace. Leave roughly 447 GB for the Git packfiles plus additional space for Parquet files and working outputs.

The recorded run used Windows 11, an Intel Core i9-13980HX, 32 GB RAM, and 12 concurrent Git processes. The notebook shows the analysis versions and the four sampling strata.

[GitSkills July 2026 release](https://doi.org/10.5281/zenodo.21875637) · [SpecMine July 2026 release](https://doi.org/10.5281/zenodo.22102779) · [AIDev v5 repository table](https://huggingface.co/datasets/hao-li/AIDev/tree/v5)
