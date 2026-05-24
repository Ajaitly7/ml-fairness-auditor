# ML Fairness Auditor

A Python + SQLite pipeline that trains multiple classifiers on the UCI Adult
Income dataset and systematically audits them for bias across demographic
subgroups — producing fairness metrics, statistical significance tests, and
a visual bias report.

---

## Motivation

Accuracy alone does not guarantee equitable model behaviour. A classifier
that achieves 85% overall accuracy can simultaneously produce dramatically
different outcomes for men vs. women, or for different racial groups.
This tool operationalises the measurement of that gap using established
fairness metrics, compares three classifiers side-by-side, and identifies
which models are more equitable and by how much.

---

## Architecture

```
ml-fairness-auditor/
├── schema.sql                  ← 7-table SQLite schema
├── database/
│   ├── connection.py           ← context-manager DB wrapper
│   └── models.py               ← dataclasses for all schema entities
├── data/
│   ├── loader.py               ← downloads + cleans UCI Adult dataset
│   └── preprocessor.py        ← feature engineering, scaling, DB storage
├── models/
│   ├── trainer.py              ← trains LogReg, RandomForest, XGBoost
│   └── evaluator.py            ← accuracy, precision, recall, AUC per model
├── fairness/
│   ├── metrics.py              ← demographic parity, equalized odds, calibration
│   ├── auditor.py              ← per-subgroup audit across all models
│   └── statistical.py         ← chi-square + proportion z-tests
├── reports/
│   ├── chart_generator.py     ← matplotlib fairness comparison charts
│   └── bias_report.py         ← full bias report (terminal + CSV)
├── cli.py                      ← end-to-end pipeline CLI
└── tests/                      ← pytest test suite
```

---

## Dataset

**UCI Adult Income** — 48,842 samples, 14 features.  
Binary target: income >$50K/yr.  
Sensitive attributes audited: **sex**, **race**, **age_group**.

---

## Fairness Metrics

| Metric | Definition | Fairness threshold |
|---|---|---|
| Demographic Parity Difference | \|P(Ŷ=1\|A=a) - P(Ŷ=1\|A=b)\| | < 0.10 |
| Disparate Impact Ratio | P(Ŷ=1\|A=minority) / P(Ŷ=1\|A=majority) | > 0.80 |
| Equalized Odds Difference | max(\|ΔTPR\|, \|ΔFPR\|) across groups | < 0.10 |
| Equal Opportunity Difference | \|TPR_a - TPR_b\| | < 0.10 |
| Calibration Error Difference | \|CE_a - CE_b\| | < 0.05 |

---

## Quickstart

```bash
pip install -r requirements.txt

python cli.py download     # Download and cache Adult dataset
python cli.py train        # Train all 3 classifiers, store results
python cli.py audit        # Run fairness metrics across all subgroups
python cli.py significance # Run statistical significance tests
python cli.py report       # Print full bias report
python cli.py charts       # Generate matplotlib charts → reports/output/
```

---

## Running Tests

```bash
pytest tests/ -v
```
