# Threat model

Scope: the batch pipeline (`pipeline.py`), the local MLflow store (`mlflow.db`, `mlruns/`), the
dataset versions (`data/clean/`), and the API (`serve/app.py`) running on one machine or a local
network. Assets: the champion model, the dataset, the API key, the decisions in `reports/`.

| # | What could go wrong | Impact | Defence in this repo | Remaining risk |
|---|---|---|---|---|
| 1 | **Bad input to the API** (sentinels like -999, negative km, text in numbers, huge batches, extra fields) | wrong scores, crashes | pydantic schema with physical ranges, vehicle-id pattern, real dates, `extra="forbid"`, batch size ≤ 1,000, unknown vehicles → 422; tested in `tests/test_api.py` | plausible-but-false values inside the ranges are accepted |
| 2 | **Personal data sent to the API or logged** | privacy breach | driver fields rejected by the schema; driver columns dropped at ingestion; the API logs only counts, never request bodies | none known |
| 3 | **Leaked API key** (committed, pasted in a screenshot) | anyone on the network can call the API | key only in the environment; `.env` gitignored; `.env.example` holds a placeholder; constant-time comparison; server refuses to serve without a key (503) | no rate limit or key rotation service: rotate by restarting with a new key |
| 4 | **Bad batch from the feed** (renamed column, new units, date format, duplicates) | silent wrong model | schema and value checks stop the pipeline (exit 2) and record FIX DATA; known renames/units handled by explicit rules | a change that keeps values inside all ranges can pass |
| 5 | **Poisoned data** (someone edits a CSV to make a challenger look good) | a worse model promoted | originals are never edited; every dataset version has SHA-256 hashes checked on load; manifests in git; promotion needs a measured gain on rows the challenger never saw; rollback with `python -m fleet.versioning rollback vNNN` | someone who can edit both the data and `reports/` in git can hide it; mitigated by reviewing PRs |
| 6 | **Stolen model or MLflow store** | someone copies the model | the model holds only patterns of synthetic data and no personal data; `mlflow.db` and `mlruns/` are local and gitignored | none of value |
| 7 | **Malicious model file** (pickle loaded from a tampered registry) | code execution when the server loads the model | the registry is local and only written by our pipeline; we never load models from other people | anyone with write access to the folder could replace it |
| 8 | **API exposed on public Wi-Fi** (two-computer demo) | unknown callers | default host is 127.0.0.1; `--host 0.0.0.0` only on a trusted local network with the key on; never on public Wi-Fi | no TLS on the local network |
| 9 | **Misuse of the output** (ranking drivers) | unfair treatment of people | model card states forbidden uses; no driver ids in outputs | depends on the users |
| 10 | **Dependency compromise** | malicious code | pinned versions in `requirements.txt`; CI installs the same pins | pins are not hash-locked |
