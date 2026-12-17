# Structure, Reuse, and Observable Maintenance of Agent Skills

[Open the executed notebook](Paper3-replication.ipynb). It presents the complete-window and competing-event analyses, equal-hash and earliest-placement estimates, secondary holdout tests, packaging measures, and paired synthetic tasks. Its default run uses the recorded results.

## Verify or open the notebook

Use Python 3.12. Run these commands from the folder containing this README.

```sh
python -m pip install -r requirements.txt
python reproduce.py verify
python -m notebook
```

`reproduce.py verify` reconciles the three-calendar measurements with the original in-scope results and recomputes the archived synthetic-session statistics. The notebook displays the same values and the additional structural analyses.

## Rebuild from the pinned Git histories

The [sample manifest](sample.json.gz) records 10,000 repositories, their frozen branch and tag tips, the sampling strata, and the broader path rules. The [data manifest](datasets.json) pins the public Parquet releases and their SHA-256 checksums for verifying sample-frame membership. The notebook can retrieve and validate those releases using `DOWNLOAD_PUBLIC_TABLES`.

The history rebuild uses Git and the pinned tips. Plan for about 447 GB of Git packs plus working space. Supply an existing manifest-addressed bare-clone cache, or use `--download-repositories` to create it from public repositories. The restoration checks that each pinned commit is available. If a public host has removed an object, use a previously preserved bare clone that contains that object.

```sh
python reproduce.py rebuild --clones /path/to/bare-clones --work /path/to/work --download-repositories
```

The rebuild extracts lineages, computes the original history and packaging measures, reconstructs the last repository-wide author date, and recomputes all observation calendars and structural checks. It compares the resulting aggregates with the recorded outputs. To resume from previously extracted data from this same frozen sample, pass `--lineages /path/to/lineages.jsonl.gz` and, if available, `--repository-end /path/to/repository-end.json`. Keep those detailed working files in local storage.

## Recorded evidence

| Result | Repository file |
| --- | --- |
| Original in-scope coverage, associations, and holdouts | [historical.json](recorded/historical.json) |
| Three observation calendars, 90-day outcomes, and wider future holdouts | [three-calendars.json](recorded/three-calendars.json) |
| Reuse graph, heading analyses, and component-level prediction comparisons | [structural-checks.json](recorded/structural-checks.json) |
| Front matter, packaging, lexical measures, and size | [enrichment.json](recorded/enrichment.json) |
| Synthetic task measurements and bootstrap summaries | [controlled-runs.jsonl](recorded/controlled-runs.jsonl), [synthetic-layout.json](recorded/synthetic-layout.json) |
| Result of the offline privacy audit | [privacy-audit.json](recorded/privacy-audit.json) |

The 12 [synthetic fixtures](experiment.py) require exact document and syntax-tree matches before executing three calls on the known fixture. The recorded run used two repetitions per layout. An optional fresh run uses `python experiment.py --work /path/to/synthetic-replay` with an authenticated Codex CLI and access to the recorded model. Hosted timings and outputs can vary. Rechecking the archived synthetic measurements requires no model session.

The historical categories and documentary-session results are outside the evidence in the revised paper. The repository provides the [offline audit procedure](audit_inputs.py) and aggregate audit results. Repeating that audit requires the separately held original case mappings and model-input records. They may contain identifiers and remain restricted.

[GitSkills release](https://doi.org/10.5281/zenodo.21875637) · [SpecMine release](https://doi.org/10.5281/zenodo.22102779) · [AIDev v5 repository table](https://huggingface.co/datasets/hao-li/AIDev/tree/v5)
