# Domain templates

Use the template that matches the question. Each template adds fields to the extraction schema and questions the synthesis must answer.

## ML benchmark comparison (default)

Extra fields: baselines and whether they were tuned, train/test protocol, variance or seed reporting, compute cost, hyperparameter search budget.
Synthesis must answer: which method wins, on which datasets, by how much, at what cost, and whether the comparison was fair.

## Tabular ML

Extra fields: dataset size and feature types, categorical encoding, missing-value handling, tree baselines (XGBoost, LightGBM, CatBoost) and their tuning, deep models compared.
Synthesis must answer: do deep models beat tuned gradient boosting here, and on what kind of tabular data does the answer flip?

## Scientific ML / PINNs

Extra fields: governing equations or physical constraints used, how constraints enter the loss, collocation or sampling strategy, error against reference solutions, behaviour outside the training regime.
Synthesis must answer: does the physics constraint improve accuracy, data efficiency or extrapolation, and what breaks first when conditions shift?

## Reliability under distribution shift

Extra fields: shift type (covariate, label, domain, temporal), calibration method, uncertainty or conformal method, coverage guarantees and their assumptions, worst-group performance.
Synthesis must answer: what reliability claim is actually supported, under which shift, and which assumption would fail first in deployment?
