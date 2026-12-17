# Structure, Reuse, and Observable Maintenance of Agent Skills

The replication artifact for the revised manuscript includes the executed notebook, the frozen sample manifest, analysis code, and recorded results. The notebook reproduces the comparisons across the three observation calendars and the synthetic task summaries from the repository files.

- [Executed replication notebook](Notebooks/Structure%2C%20Reuse%2C%20and%20Observable%20Maintenance%20of%20Agent%20Skills/Paper3-replication.ipynb)
- [Full replication instructions](Notebooks/Structure%2C%20Reuse%2C%20and%20Observable%20Maintenance%20of%20Agent%20Skills/README.md)
- [Three-calendar results and future holdouts](Notebooks/Structure%2C%20Reuse%2C%20and%20Observable%20Maintenance%20of%20Agent%20Skills/recorded/three-calendars.json)
- [Aggregate privacy audit](Notebooks/Structure%2C%20Reuse%2C%20and%20Observable%20Maintenance%20of%20Agent%20Skills/recorded/privacy-audit.json)

## Verify the recorded results

Use Python 3.12. From the root of the repository, run the following commands.

```sh
cd "Notebooks/Structure, Reuse, and Observable Maintenance of Agent Skills"
python -m pip install -r requirements.txt
python reproduce.py verify
```

The [full instructions](Notebooks/Structure%2C%20Reuse%2C%20and%20Observable%20Maintenance%20of%20Agent%20Skills/README.md) describe how to restore the pinned Git histories and rebuild the analyses. The verification command uses the files already in this repository.
