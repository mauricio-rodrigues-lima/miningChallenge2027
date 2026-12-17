# Structure, Reuse, and Observable Maintenance of Agent Skills

Open [the executed notebook](Notebooks/Structure%2C%20Reuse%2C%20and%20Observable%20Maintenance%20of%20Agent%20Skills/Paper3-replication.ipynb) with Python 3.12 and a Jupyter kernel. Install the dependencies listed in [requirements.txt](Notebooks/Structure%2C%20Reuse%2C%20and%20Observable%20Maintenance%20of%20Agent%20Skills/requirements.txt) from the [paper folder](Notebooks/Structure%2C%20Reuse%2C%20and%20Observable%20Maintenance%20of%20Agent%20Skills/). The default run verifies and displays the archived historical summaries and recalculates the paired-session statistics from the archived records.

## Replay

Use Git and curl and enable DOWNLOAD_PUBLIC_TABLES and DOWNLOAD_REPOSITORIES to restore the fixed data and commit tips. Set WORK_DIR, DATA_DIR, or GIT_CACHE_DIR to external directories when needed. Plan for about 447 GB of Git packfiles plus working space. GitHub availability determines whether every pinned object can still be fetched.

RECOMPUTE_HISTORY rebuilds Git lineages, fits the historical models, and recomputes enrichment. RERUN_REVIEW and RERUN_TRIALS require an authenticated Codex CLI that can run the specified model. The historical case and documentary manifests identify their original blobs. The trial driver creates separate fresh sessions and verifies the document and controlled-code contracts.

The repository and dataset manifests preserve public revisions and SHA-256 checksums. The session records report model, task, layout, timings, counts, and audit hashes. They omit raw submitted text and retain no account credentials.

[GitSkills release](https://doi.org/10.5281/zenodo.21875637) · [SpecMine release](https://doi.org/10.5281/zenodo.22102779) · [AIDev release](https://huggingface.co/datasets/hao-li/AIDev/tree/v5)
