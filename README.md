# Measuring Successful Zero-Value Address Poisoning on Five Ethereum Rollups: artefacts

Code and data that recompute the results of the paper "Measuring Successful Zero-Value Address Poisoning on Five Ethereum Rollups"
(Kaczyński and Wiącek, submitted to IEEE Access).

## Contents

| Kind | Files |
|---|---:|
| code | 37 |
| code (detection pipeline) | 8 |
| code (locations) | 1 |
| configuration read by a level-1 stage | 2 |
| input of a level-1 stage | 69 |
| result quoted by the paper | 40 |
| result read by a level-1 stage | 29 |

- `papers/rollup-poisoning-access/checks/`: the report stages of level 1, the scripts that wrote
  the shipped result files, and the modules they import.
- `analysis/src/`: the modules of the detection pipeline that the stages import.
- `papers/rollup-poisoning-access/results/`: the result files the paper's numbers are read from,
  and the tables the report stages read.
- `inputs/` (not in this repository; see below): tables the report stages read from outside
  `results/` (`inputs/main/`: outputs of the detection pipeline and a daily ETH/USD price series;
  `inputs/work/`: pair-level outputs of the scan stages).
- `RELEASE_MANIFEST.json`: SHA-256 and size of every file.

## Rows held back in this release

Some rows are held back in this release and will be added in a later release:
3,820,747 rows or entries in 39 files
(below). A held-back row is any row that names one of 1,536 addresses. Results that the paper
quotes are shipped as computed on all rows, so 14 of the 19 results of level 1
are reproduced exactly only with the later release (marked in the table of stages below);
`reproduce.py` reports them as such and checks that every other result is identical.

| File | Rows held back |
|---|---:|
| `inputs/work/wp2a/arbitrum-one/wp2b_pairs.parquet` | 493,560 |
| `inputs/work/wp2a/base/wp2b_pairs.parquet` | 2,553,075 |
| `inputs/work/wp2a/optimism/wp2b_pairs.parquet` | 510,601 |
| `inputs/work/wp3/arbitrum-one/labels.parquet` | 17,507 |
| `inputs/work/wp3/base/labels.parquet` | 110 |
| `inputs/work/wp3/optimism/labels.parquet` | 8 |
| `inputs/work/wp3_dust/arbitrum-one/labels.parquet` | 111,438 |
| `inputs/work/wp3_dust/base/labels.parquet` | 76,412 |
| `inputs/work/wp3_dust/optimism/labels.parquet` | 7,836 |
| `inputs/work/wp6/arbitrum-one/code.json` | 15 |
| `inputs/work/wp6/arbitrum-one/fake_rows.parquet` | 6,600 |
| `inputs/work/wp6/arbitrum-one/labels.parquet` | 10,721 |
| `inputs/work/wp6/optimism/code.json` | 5 |
| `inputs/work/wp6/optimism/fake_rows.parquet` | 518 |
| `inputs/work/wp6/optimism/labels.parquet` | 25,540 |
| `inputs/work/wp7/arbitrum-one/contacts.parquet` | 1,494 |
| `inputs/work/wp7/base/contacts.parquet` | 1,323 |
| `inputs/work/wp7/optimism/contacts.parquet` | 300 |
| `papers/rollup-poisoning-access/results/families_arbitrum-one_pairs.csv` | 78 |
| `papers/rollup-poisoning-access/results/families_base_pairs.csv` | 60 |
| `papers/rollup-poisoning-access/results/families_optimism_pairs.csv` | 19 |
| `papers/rollup-poisoning-access/results/relabel_arbitrum-one_anymatch.csv` | 78 |
| `papers/rollup-poisoning-access/results/relabel_arbitrum-one_labels.csv` | 78 |
| `papers/rollup-poisoning-access/results/relabel_arbitrum-one_logs.csv` | 857 |
| `papers/rollup-poisoning-access/results/relabel_base_anymatch.csv` | 60 |
| `papers/rollup-poisoning-access/results/relabel_base_labels.csv` | 60 |
| `papers/rollup-poisoning-access/results/relabel_base_logs.csv` | 320 |
| `papers/rollup-poisoning-access/results/relabel_optimism_anymatch.csv` | 19 |
| `papers/rollup-poisoning-access/results/relabel_optimism_labels.csv` | 19 |
| `papers/rollup-poisoning-access/results/relabel_optimism_logs.csv` | 99 |
| `papers/rollup-poisoning-access/results/signers_arbitrum-one_pairs.csv` | 78 |
| `papers/rollup-poisoning-access/results/signers_base_pairs.csv` | 60 |
| `papers/rollup-poisoning-access/results/signers_optimism_pairs.csv` | 19 |
| `papers/rollup-poisoning-access/results/success_logs_arbitrum-one.csv` | 857 |
| `papers/rollup-poisoning-access/results/success_logs_base.csv` | 320 |
| `papers/rollup-poisoning-access/results/success_logs_optimism.csv` | 99 |
| `papers/rollup-poisoning-access/results/success_txs_arbitrum-one.parquet` | 364 |
| `papers/rollup-poisoning-access/results/success_txs_base.parquet` | 113 |
| `papers/rollup-poisoning-access/results/success_txs_optimism.parquet` | 27 |

## Reproducing the results

The tables under `inputs/` (about 1.2 GB) are in the data record https://doi.org/10.5281/zenodo.24773419. Download
`inputs.tar` from it and unpack it at the root of this repository (`tar -xf inputs.tar`);
`reproduce.py` checks every input file against `RELEASE_MANIFEST.json` before it runs.

Level 1 needs Python 3.11.13 (other 3.11 versions should work) and the
packages of `requirements.txt`; it needs neither the corpus nor a network and runs in about a
minute:

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
tar -xf inputs.tar
python reproduce.py /tmp/reproduction
```

`reproduce.py` copies the code and results to the given folder, runs the report stages below in
order, and compares every recomputed file with the shipped one by SHA-256 (results marked "later
release" are expected to differ in this release).

| Stage | Command (from `papers/rollup-poisoning-access/`) | Writes |
|---|---|---|
| `signers` | `python checks/classify_transactions.py arbitrum-one optimism base` | `signers_arbitrum-one.json` (later release), `signers_arbitrum-one_pairs.csv`, `signers_base.json` (later release), `signers_base_pairs.csv`, `signers_optimism.json` (later release), `signers_optimism_pairs.csv` |
| `wp11_removed` | `python checks/wp11_removed.py` | `wp11_removed.json` (later release) |
| `wp11_failure` | `python checks/wp11_failure.py` | `wp11_failure.json` (later release) |
| `wp1_reconcile` | `python checks/wp1_reconcile.py` | `wp1_reconcile.json` (later release) |
| `wp2d_losses` | `python checks/wp2d_losses.py` | `wp2d_losses.json` (later release) |
| `wp2b_capbound` | `python checks/wp2b_label.py capbound` | `wp2b_capbound.json` |
| `wp2d_window` | `python checks/wp2d_window.py` | `wp2d_window.json` (later release) |
| `wp4_null` | `python checks/wp4_null.py report` | `wp4_null.json` |
| `wp3_recall` | `python checks/wp3_recall.py report` | `wp3_recall.json` (later release) |
| `wp3_invisible` | `python checks/wp3_invisible.py report` | `wp3_invisible.json` (later release) |
| `wp3_dust` | `python checks/wp3_dust.py report` | `wp3_dust.json` (later release) |
| `wp5_exposure` | `python checks/wp5_exposure.py report` | `wp5_exposure.json` (later release) |
| `wp6_ftt` | `python checks/wp6_ftt.py report` | `wp6_ftt.json` (later release) |
| `wp7_counterfactual` | `python checks/wp7_counterfactual.py report` | `wp7_counterfactual.json` (later release) |

The other result files that the paper quotes are shipped as computed and are not recomputed by
`reproduce.py`: most of them read the corpus, pair-level work files that are not in the data
record, or the records of the adjudication. Each was written by the script named below (in
`papers/rollup-poisoning-access/`). The records that the adjudication's analyses read
(the readers' forms, the consensus records, the dossiers, the answers of the model reader and the working manifest of the adjudication) will be added in a later release.

| Result | Written by |
|---|---|
| `corpus_index.json` | `checks/corpus_index.py` |
| `corpus_relation.json` | `checks/corpus_relation.py` |
| `d0_ablation.json` | `checks/d0_ablation.py` |
| `dust_known_sensitivity.json` | `checks/dust_known_sensitivity.py` |
| `label_nesting.json` | `checks/label_nesting.py` |
| `prior_labels_corpus.json` | `checks/prior_labels_corpus.py` |
| `relabel_arbitrum-one@cap1024.json` | `checks/relabel_time_respecting.py` |
| `relabel_arbitrum-one_labels.csv` | `checks/relabel_time_respecting.py` |
| `relabel_base_labels.csv` | `checks/relabel_time_respecting.py` |
| `relabel_optimism_labels.csv` | `checks/relabel_time_respecting.py` |
| `wp1_reconcile_ftt.json` | `checks/wp1_reconcile_ftt.py` |
| `wp2a_arbitrum-one.json` | `checks/wp2a_candidates.py` |
| `wp2a_base.json` | `checks/wp2a_candidates.py` |
| `wp2a_optimism.json` | `checks/wp2a_candidates.py` |
| `wp2b_arbitrum-one.json` | `checks/wp2b_label.py` |
| `wp2b_base.json` | `checks/wp2b_label.py` |
| `wp2b_optimism.json` | `checks/wp2b_label.py` |
| `wp2c.json` | `checks/wp2c_analyse.py` |
| `wp2c_audit_matrix.json` | `checks/wp2c_audit_matrix.py` |
| `wp2c_by_reader.json` | `checks/wp2c_by_reader.py` |
| `wp2c_f_q2.json` | `checks/wp2c_f_q2.py` |
| `wp5_volume_check.json` | `checks/wp5_volume_check.py` |
| `wp9_environment.json` | `checks/wp9_records.py` |
| `wp9_parameters.json` | `checks/wp9_records.py` |
| `wp9_provenance.json` | `checks/wp9_records.py` |
| `wp9_registry.csv` | `checks/wp9_records.py` |

Levels 2 and 3 re-fetch the labelled pairs' logs and transactions from the public chain, and
rebuild the transfer-log corpus from the first block of each chain. They use the scan stages of
the same scripts (each script's docstring names its stages) and a HyperSync token in the
environment variable `HYPERSYNC_BEARER_TOKEN`; no token is shipped.

## Licences

Code: MIT (`LICENSE`). Data: CC BY 4.0 (`LICENSE-DATA`). Please cite the paper (`CITATION.cff`).
