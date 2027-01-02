# Preoperative Prediction of Postoperative ICU Admission or In-Hospital Mortality

*A Comparative Study of Machine Learning and Deep Learning Models*

[Open the notebook][notebook] · [Results](#results) · [Study cohort](#study-cohort) · [Methods](#methods) · [Run the analysis](#run-the-analysis)

This study compares **11 classifiers** on **5,528 elective operations** from [VitalDB][vitaldb]. Each model uses the same 18 preoperative variables to estimate the probability that a patient will spend time in intensive care after surgery, die during the hospital stay, or experience both events. To reproduce the reported results, run all cells of the provided Jupyter notebook (`.ipynb`) sequentially in Google Colab using a CPU runtime.

## Results

**CatBoost** led five-fold cross-validation with a mean AUROC of 0.8510. On the held-out test set, **Extra Trees** ranked first by AUROC (0.8623) and average precision (0.6069). The **multilayer perceptron (MLP)** ranked second by test AUROC (0.8606) and had the lowest Brier score (0.1019). 

Models are ordered by mean cross-validation (CV) AUROC. CV scores summarize the folds used for tuning. Test scores come from 1,101 operations in 1,072 patients held out from tuning.

| Model | CV AUROC ↑ | CV AP ↑ | Test AUROC ↑ | Test AP ↑ | Test Brier ↓ |
|:--|--:|--:|--:|--:|--:|
| CatBoost | **0.8510** | **0.5936** | 0.8587 | 0.6012 | 0.1026 |
| XGBoost | 0.8494 | 0.5902 | 0.8550 | 0.5931 | 0.1027 |
| Extra Trees | 0.8486 | 0.5862 | **0.8623** | **0.6069** | 0.1020 |
| LightGBM | 0.8485 | 0.5872 | 0.8484 | 0.5917 | 0.1040 |
| Random Forest | 0.8478 | 0.5808 | 0.8499 | 0.5881 | 0.1055 |
| HistGradientBoosting | 0.8477 | 0.5826 | 0.8485 | 0.5912 | 0.1041 |
| MLP | 0.8429 | 0.5621 | 0.8606 | 0.5968 | **0.1019** |
| Logistic Regression | 0.8422 | 0.5554 | 0.8570 | 0.5734 | 0.1034 |
| Deep Neural Decision Forest | 0.8243 | 0.5317 | 0.8221 | 0.5493 | 0.1130 |
| Decision Tree | 0.7937 | 0.4700 | 0.7824 | 0.4421 | 0.1225 |
| KNN | 0.6862 | 0.3070 | 0.6612 | 0.3274 | 0.1361 |

**AUROC** (area under the receiver operating characteristic curve) measures how well a model ranks cases with an event above those without one. **AP** (average precision) summarizes the precision–recall curve. The **Brier score** is the mean squared error of the predicted probabilities.

Extra Trees and the MLP differed by just 0.0017 in test AUROC and 0.0001 in Brier score. These differences describe one patient split. The study did not test whether they were statistically significant.

<details>
<summary><strong>Selected hyperparameters for all 11 models</strong></summary>

Optuna selected each configuration by maximizing mean validation AUROC. Values below match the precision reported in Table 2 of the manuscript. The notebook uses the full-precision values from each study's `best_params` when fitting the final models.

| Classifier in the notebook | Selected settings |
|:--|:--|
| `CatBoostClassifier` | `iterations=369`, `depth=6`, `learning_rate=0.022321` |
| `XGBClassifier` | `n_estimators=223`, `max_depth=5`, `learning_rate=0.032483` |
| `ExtraTreesClassifier` | `n_estimators=308`, `max_depth=18`, `min_samples_leaf=2` |
| `LGBMClassifier` | `n_estimators=177`, `num_leaves=13`, `learning_rate=0.025713` |
| `RandomForestClassifier` | `n_estimators=358`, `max_depth=12`, `min_samples_leaf=7` |
| `HistGradientBoostingClassifier` | `max_iter=215`, `max_leaf_nodes=14`, `learning_rate=0.020267` |
| `MLPClassifier` | `alpha=0.043631`, `learning_rate_init=0.000224` |
| `LogisticRegression` | `C=1.617756` |
| `NeuralForestClassifier` | `epochs=46`, `batch_size=64`, `num_trees=12`, `depth=3` |
| `DecisionTreeClassifier` | `max_depth=9`, `min_samples_leaf=48` |
| `KNeighborsClassifier` | `n_neighbors=59`, `weights="distance"` |

</details>

## Study cohort

The [VitalDB clinical information table][cases] contains 6,388 operations and 74 fields from Seoul National University Hospital, South Korea. The notebook excludes 782 emergency operations and 78 more cases with missing American Society of Anesthesiologists (ASA) physical status scores. The final cohort includes **5,528 cases from 5,360 patients**.

| Split | Operations | Unique patients | Cases with an event | Event rate |
|:--|--:|--:|--:|--:|
| Training | 4,427 | 4,288 | 753 | 17.01% |
| Held-out test | 1,101 | 1,072 | 192 | 17.44% |
| **Total** | **5,528** | **5,360** | **945** | **17.09%** |

The following code reproduces the eligibility criteria and binary outcome from the raw table. An operation with both events counts once.

```python
eligible = df_cases.loc[(df_cases["emop"] == 0) & df_cases["asa"].notna()]
target = ((eligible["icu_days"] > 0) | (eligible["death_inhosp"] == 1)).astype(int)
```

**What drives the composite outcome?** Of the 5,606 non-emergency cases before the ASA exclusion, 928 involved ICU admission alone, 18 involved in-hospital death alone, and 10 involved both. ICU admission occurred in **938 of 956 positive cases (98.1%)**. Eleven positive cases lacked an ASA score, leaving 945 for modeling. The study did not evaluate mortality separately.

## Methods

### Preoperative predictors

The 18 variables below are counted **before one-hot encoding**. Identifiers, admission and discharge times, intraoperative measurements, and outcome fields are excluded from the model inputs.

| Group | Count | Notebook columns |
|:--|--:|:--|
| Demographics | 3 | `age`, `sex`, `bmi` |
| Physical status | 1 | `asa` |
| Surgery and anesthesia | 2 | `optype`, `ane_type` |
| Hypertension and diabetes | 2 | `preop_htn`, `preop_dm` |
| Laboratory tests | 10 | `preop_hb`, `preop_plt`, `preop_pt`, `preop_aptt`, `preop_na`, `preop_k`, `preop_gluc`, `preop_alb`, `preop_ast`, `preop_bun` |

The notebook retains BMI and drops height and weight. It codes sex as F = 0 and M = 1, and keeps ASA as a numeric score. Six laboratory variables have more than 90% missing values. The notebook excludes those six along with `preop_alt` and `preop_cr`, which correlate with `preop_ast` and `preop_bun`, respectively.

### Patient-level validation

1. **Split by patient.** `GroupShuffleSplit` assigns 80% of patients to training and 20% to testing using `subjectid` and seed 42. No patient appears in both sets.
2. **Prepare five folds.** `StratifiedGroupKFold` keeps each patient's operations together. Each fold uses its training portion to fit the laboratory median imputer and the one-hot encoder for operation and anesthesia types.
3. **Tune the models.** Optuna runs 100 trials per model on the same five folds. Mean validation AUROC is the sole selection criterion. The notebook also records AP and Brier score.
4. **Evaluate once.** For each selected configuration, the notebook refits preprocessing and retrains the model on all 4,427 training cases before predicting probabilities for the test set.

Only Logistic Regression, the MLP, and the Deep Neural Decision Forest (DNDF) use standardized age, BMI, and laboratory values. Each fold estimates the scaling parameters from its training portion. The other eight models, including k-nearest neighbors (KNN), use the original scales.

<details>
<summary><strong>How the two neural models estimate risk</strong></summary>

**Multilayer perceptron.** The notebook uses scikit-learn's [`MLPClassifier`][mlp] with two hidden layers of 64 and 32 ReLU units. Adam minimizes binary cross-entropy with L2 regularization in mini-batches of 128 cases for up to 200 epochs. The positive-class probability comes from `predict_proba(X)[:, 1]`.

**Deep Neural Decision Forest.** The PyTorch implementation adapts [Kontschieder et al.][dndf] to tabular data. A shared network with 64 and 32 hidden units and 15% dropout after the first layer feeds 12 trees of depth 3. Each tree weights its eight leaf probabilities by the probability of reaching each leaf. The forest averages the 12 tree predictions. Adam jointly updates the network, routing functions, and leaf probabilities.

</details>

## Run the analysis

**To inspect the saved results**, open the [notebook][notebook] and jump to Section 16 for validation scores, Section 17 for plots, or Section 18 for test metrics and selected hyperparameters. No training is required to read the saved outputs.

**To rerun the experiment**, clone the repository and start JupyterLab in a Python 3 environment.

```bash
git clone https://github.com/AIC-Lab-FUHCM/A-Comparative-Study-of-ML-and-DL-for-postoperative-prediction.git icu-risk
cd icu-risk
python -m pip install jupyterlab numpy pandas matplotlib seaborn "scikit-learn>=1.2" torch xgboost catboost lightgbm optuna
python -m jupyterlab
```

Open the `.ipynb` file and run the cells in order. The first code cell downloads the clinical table, so internet access is required. No waveform files or separate local CSV are needed.

For a quick check, set `N_TRIALS = 1` in Section 15 before running the tuning cell. Restore `N_TRIALS = 100` for the full experiment, which performs 5,500 cross-validation fits and 11 final fits. A one-trial run will produce different results.

After Section 18, the following checks confirm the cohort dimensions and patient split for the reported run.

```python
assert X_train.shape == (4427, 18) and X_test.shape == (1101, 18)
assert set(groups_train).isdisjoint(groups_test)
assert (y_train.sum(), y_test.sum()) == (753, 192)
assert len(test_summary) == 11
display(test_summary.round(4))
```

## Limitations

- The data come from one hospital. The label does not distinguish planned from unplanned ICU stays. Clinical use would require external and prospective validation.
- The notebook uses the full cohort to examine missingness and correlations before splitting patients. The held-out cases therefore inform feature selection.
- The repository does not pin all dependency versions or archive the input table. Reruns may differ from the saved results.

## Authors and references

Ho Quoc Huy, Vu Duc Thuan, Dong Bao Han, Tran Quoc Viet, and Huynh Cong Viet Ngu

- Lee et al. [VitalDB, a high-fidelity multi-parameter vital signs database in surgical patients][vitaldb]. *Scientific Data* (2022).
- Kontschieder et al. [Deep Neural Decision Forests][dndf]. *ICCV* (2015).
- Akiba et al. [Optuna: A Next-generation Hyperparameter Optimization Framework](https://doi.org/10.1145/3292500.3330701). *KDD* (2019).

[notebook]: ./Preoperative%20Prediction%20of%20Postoperative%20ICU%20Admission%20or%20In-Hospital%20Mortality%20A%20Comparative%20Study%20of%20Machine%20Learning%20and%20Deep%20Learning%20Models.ipynb
[vitaldb]: https://doi.org/10.1038/s41597-022-01411-5
[cases]: https://api.vitaldb.net/cases
[mlp]: https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html
[dndf]: https://doi.org/10.1109/ICCV.2015.172
