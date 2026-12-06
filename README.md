# Working-Memory Readability in Scientific Prose

This replication package accompanies *Working-Memory Readability in Scientific Prose: Executable Dual-Scale Benchmarking and the Limits of Synthetic Pretraining Curation*. It contains a frozen readability evaluator, executable scientific-editing tasks, and the audited results and code used to assemble the publication tables and figures.

![Figure 1](figures/Fig1.png)

## Audited findings

- **Eye tracking and peer review.** In OneStop (324 paragraph versions), the regression head added 0.00812 to held-out R² beyond surface features (95% interval −0.02747 to 0.03648). The gaze increment was −0.00635. The PoTeC transfer regression correlation was −0.03217 across 12 texts. On 496 matched ICLR papers, added clarity R² was −0.00378 for abstract WMBE, 0.00087 for full-paper WMBE, and 0.13084 for the full-paper machine baseline. [Table 1](tables/table1_eyetracking_and_peer_review.csv)
- **Executable editing.** The 24-fixture Harbor audit accepted all 24 oracle revisions and rejected all 72 adversarial submissions. Across 1,440 archived revisions, results varied by corpus. SciEdit-RLVR Arm 3 passed 48/120 Beemo revisions (human edits 30/120) and 24/120 IteraTeR revisions (human revisions 28/120). Its paired gain over Qwen4 was 14.17 percentage points on Beemo (95% interval 1.67 to 25.83) and 0.83 points on IteraTeR (−9.73 to 12.40). The repository ships the first 12 executable tasks and the audit data for all 24. [Table 2](tables/table2_sciread_bench_verification.csv)
- **Synthetic pretraining.** Across 12,177 passages in 18 cohorts, the adjusted Cosmopedia–human STEM contrast was −0.11719 for clarity, +0.15863 for unbridged transitions, and −0.51791 for grounding. Across 19 evaluated checkpoints, the raw synthetic lineage's short-window loss improved (2.82939 to 2.80346 nats/token), while long-range synthesis gain fell (0.38471 to 0.31423 nats/token, 18.3%) and upper-layer entity lookback dropped from 28.94% to 24.24%. First-generation curation improved generated clarity (0.64351 to 0.65333), while the curated second generation retained 23.93% entity lookback. Each trained checkpoint used 239,616 tokens. [Table 3](tables/table3_pretraining_collapse_and_recursive_cpt.csv)

## Quickstart

Use Python 3.11 or newer and install the dependencies from the repository root. Once installed, evaluation and the release verifier run offline.

```sh
python -m pip install -r requirements.txt
python -B verify_replication_package.py
```

A successful verification prints `ALL_REPLICATION_CHECKS_PASS`. With the repository root on Python's import path, the reader loads the frozen encoder and the bundled calibration from any working directory.

```python
from wmbe_v1.dualscale_wmbe import DualScaleWMBE

text = (
    "Quartz accumulated in the sediment column. "
    "The quartz formed a permeable layer.\n\n"
    "Groundwater passed through the quartz layer. "
    "Silica in the groundwater accumulated in fractures."
)
scores = DualScaleWMBE().evaluate(text)
print(scores["wmbe_v1_clarity_score"], scores["wmbe_v1_regression_risk"])
```

For a local SciRead-Bench positive control, run the bundled Harbor-compatible runner. Use `--submission revised.md` in place of `--system oracle` to score your own revision through the task's fixture grader.

```sh
python -B -m sciread_bench.runner.harbor_lite sciread_bench/harbor_tasks/sciread_001 --system oracle
```

The published dual-scale gates are available separately. This example applies the released threshold to the same fixture.

```python
import json
from pathlib import Path

from sciread_bench.harbor_v1_eval.grade import apply_gates, measure_submission
from sciread_bench.runner.harbor_lite import oracle

task = Path("sciread_bench/harbor_tasks/sciread_001")
draft = (task / "environment/workspace/draft.md").read_text(encoding="utf-8")
ledger = json.loads((task / "tests/ledger.json").read_bytes())
config = json.loads(Path("sciread_bench/harbor_v1_eval/grading_calibration.json").read_bytes())
print(apply_gates(measure_submission(draft, oracle(task), ledger), config["threshold"]))
```

## Repository contents

| Path | Contents |
| --- | --- |
| `wmbe/`, `wmbe_v1/` | Frozen encoder, classical baselines, and dual-scale readability scoring |
| `eye_tracking/`, `fullpaper_peer_review/` | Behavioral calibration, transfer, paired contrasts, and paper coverage |
| `sciread_bench/` | Twelve Harbor tasks with source notices, local runner, and audited dual-scale evaluation |
| `pretraining_collapse/` | Corpus-scan, training, and analysis code with archived Stage A–D results |
| `tables/`, `figures/` | Eleven audited CSVs and six figures as vector PDF and PNG |
| `scripts_figures/` | Table and figure builders with audited table inputs |

Rebuild all 11 tables from the archived inputs and render the six figures to separate directories. The table builder checks every output against its audited digest. Figure files can vary with fonts and renderer versions.

```sh
python -B scripts_figures/build_phase3_tables.py --output-dir ../reproduced/tables
python -B scripts_figures/render_phase3_figures.py --output-dir ../reproduced/figures
```

The bundled Stage A–D results support offline inspection and table assembly. A new corpus scan requires the pilot Parquet inputs (`SCIREAD_PILOT_DIR`, plus `statsmodels` and a Parquet engine). A new continued-pretraining run requires staged text and `torch`. Full mode additionally requires CUDA, `transformers`, `peft`, the two model snapshots (configurable with `SCIREAD_BASE_MODEL` and `SCIREAD_REWRITER_MODEL`), and the trained Arm 3 adapter. These training assets are external to the release.

Replication software is released under the [MIT License](LICENSE). Fixture notices retain third-party attributions and source licenses. Cite the software using [CITATION.cff](CITATION.cff).
