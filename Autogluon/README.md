# Bike Sharing Demand Prediction with AutoGluon

Predicting hourly bike rental demand for the Kaggle [Bike Sharing Demand](https://www.kaggle.com/c/bike-sharing-demand) competition, using AutoGluon's tabular AutoML in SageMaker Studio. The project goes through three training runs (raw data, engineered features, hyperparameter tuning) and compares their validation and Kaggle scores.

*Lukasz Korona, Udacity AWS Machine Learning Engineer Nanodegree, April 2023*

## Contents

| File | Description |
|--|--|
| [LukaszKoronaAutogluonProject.ipynb](LukaszKoronaAutogluonProject.ipynb) | Full workflow, with outputs |
| [LukaszKoronaAutogluonProject.html](LukaszKoronaAutogluonProject.html) | Static HTML export of the notebook |
| [LukaszKoronaAutogluonReport.md](LukaszKoronaAutogluonReport.md) | Written report: analysis, decisions and conclusions |
| [img/](img) | Plots used in the report |

## Dataset

The competition data is hourly and covers 2011 and 2012. The training set holds the first 19 days of each month, and the test set holds the rest.

| Split | Rows | Notes |
|--|--|--|
| Train | 10,886 | Includes the target `count`, plus `casual` and `registered` |
| Test | 6,493 | Has no `count`, `casual` or `registered` |

`casual` and `registered` are ignored in training because they are not available at prediction time. The target has a long right tail: its median is 145 and its maximum is 977.

## Approach

All three runs use `TabularPredictor` with the `best_quality` preset, a 600-second time limit and root mean squared error (RMSE) as the metric.

1. **Initial:** raw features, with `datetime` handled automatically by AutoGluon.
2. **Added features:** `datetime` is replaced with `hour`, `day`, `dayofweek` and `month`, and `season` and `weather` become categorical.
3. **Hyperparameter tuning:** the same features, with search spaces for LightGBM, CatBoost and XGBoost.

Hour of day shows the clearest relationship with demand:

![Mean demand by hour](img/hourfeat.jpg)

## Results

| Run | Best model | Validation RMSE | Kaggle score |
|--|--|--|--|
| Initial | `WeightedEnsemble_L3` | 53.14 | 1.79350 |
| Added features | `WeightedEnsemble_L3` | **43.58** | 1.75414 |
| Hyperparameter tuning | `WeightedEnsemble_L3` | 55.94 | **1.70897** |

Lower is better in both columns. AutoGluon reports RMSE as a negative number so that higher is always better, which is why the notebook shows values such as -53.14. Kaggle scores this competition with RMSLE, so the two columns are not on the same scale.

Feature engineering gave the largest validation improvement. Tuning made validation RMSE worse; it restricted AutoGluon to three model families within the same time budget.

## Running the notebook

The original environment was SageMaker Studio on an `ml.t3.medium` instance, with the `Python 3 (MXNet 1.8 Python 3.7 CPU Optimized)` kernel and AutoGluon 0.6.2.

1. Create a Kaggle account, accept the competition rules and generate an API token.
2. Save the token as `~/.kaggle/kaggle.json`. Do not commit it.
3. Run the notebook from top to bottom. The first cells install the dependencies and download the data.

The notebook does not pin the AutoGluon version. Newer releases have changed the search space API (`ag.space`), so install `autogluon==0.6.2` to match the original run.

The submission cells upload predictions to your Kaggle account. Skip them if you only want to train the models.

## Known limitations

- **Test set date features come from the training set.** The feature engineering cell sets `test['hour'] = train['datetime'].dt.hour`, and does the same for `day`, `dayofweek` and `month`. The test rows therefore get the wrong dates, so the Kaggle scores for the second and third runs do not reflect what those models can do. The validation scores are not affected.
- **Short training time.** Several models were cut off or skipped at the 600-second limit.

## Possible improvements

- Derive the test features from `test['datetime']` and resubmit.
- Train on `log1p(count)`, which suits both the skewed target and the RMSLE metric.
- Add a `year` feature and increase the time limit.
