-- ML Fairness Auditor — Database Schema
-- Stores dataset metadata, model experiment runs, per-model evaluation
-- metrics, per-subgroup fairness metrics, and statistical test results.

PRAGMA foreign_keys = ON;

-- ── Dataset registry ──────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS datasets (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT    NOT NULL UNIQUE,
    description   TEXT,
    n_samples     INTEGER,
    n_features    INTEGER,
    target_column TEXT,
    source_url    TEXT,
    loaded_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ── Subgroup definitions ──────────────────────────────────────────────────────
-- e.g. attribute='sex', value='Female', size=10771
CREATE TABLE IF NOT EXISTS subgroups (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id    INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    attribute     TEXT    NOT NULL,   -- e.g. 'sex', 'race', 'age_group'
    value         TEXT    NOT NULL,   -- e.g. 'Female', 'Black', '18-35'
    split         TEXT    NOT NULL CHECK(split IN ('train','test')),
    size          INTEGER NOT NULL,
    positive_rate REAL,               -- base rate of positive class in subgroup
    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(dataset_id, attribute, value, split)
);

-- ── Experiment runs ───────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS experiments (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id    INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    model_name    TEXT    NOT NULL,   -- 'logistic_regression','random_forest','xgboost'
    hyperparams   TEXT,               -- JSON string of hyperparameters
    random_seed   INTEGER DEFAULT 42,
    run_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ── Overall model evaluation metrics ─────────────────────────────────────────
CREATE TABLE IF NOT EXISTS model_metrics (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id   INTEGER NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    split           TEXT    NOT NULL CHECK(split IN ('train','test')),
    accuracy        REAL,
    precision_score REAL,
    recall          REAL,
    f1              REAL,
    roc_auc         REAL,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ── Per-subgroup predictions ──────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS subgroup_predictions (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id     INTEGER NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    subgroup_id       INTEGER NOT NULL REFERENCES subgroups(id) ON DELETE CASCADE,
    n_samples         INTEGER,
    n_positive_pred   INTEGER,
    n_true_positive   INTEGER,
    n_false_positive  INTEGER,
    n_true_negative   INTEGER,
    n_false_negative  INTEGER,
    predicted_pos_rate REAL,
    tpr               REAL,   -- true positive rate (recall)
    fpr               REAL,   -- false positive rate
    created_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(experiment_id, subgroup_id)
);

-- ── Fairness metrics ──────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS fairness_metrics (
    id                        INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id             INTEGER NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    attribute                 TEXT    NOT NULL,  -- sensitive attribute audited
    metric_name               TEXT    NOT NULL,  -- 'demographic_parity_diff', etc.
    value                     REAL,
    reference_group           TEXT,              -- subgroup used as reference
    comparison_group          TEXT,              -- subgroup being compared
    passes_threshold          INTEGER,           -- 1=pass, 0=fail
    threshold_used            REAL,
    created_at                TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ── Statistical significance results ─────────────────────────────────────────
CREATE TABLE IF NOT EXISTS significance_tests (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id   INTEGER NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    attribute       TEXT    NOT NULL,
    test_name       TEXT    NOT NULL,   -- 'chi_square', 'proportion_z_test'
    statistic       REAL,
    p_value         REAL,
    is_significant  INTEGER,            -- 1 if p < alpha
    alpha           REAL DEFAULT 0.05,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ── Indexes ───────────────────────────────────────────────────────────────────
CREATE INDEX IF NOT EXISTS idx_experiments_dataset  ON experiments(dataset_id);
CREATE INDEX IF NOT EXISTS idx_model_metrics_exp    ON model_metrics(experiment_id);
CREATE INDEX IF NOT EXISTS idx_subgroup_preds_exp   ON subgroup_predictions(experiment_id);
CREATE INDEX IF NOT EXISTS idx_fairness_exp         ON fairness_metrics(experiment_id);
CREATE INDEX IF NOT EXISTS idx_fairness_attribute   ON fairness_metrics(attribute);
CREATE INDEX IF NOT EXISTS idx_significance_exp     ON significance_tests(experiment_id);
