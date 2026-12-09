# ETAI - COMPAS Recidivism Prediction

**Maria Inês Lopes dos Santos, 20231630**

## Project Overview

This project develops a predictive pipeline for **two-year recidivism** using ProPublica's COMPAS dataset and extends the pipeline to a second classification task using the Adult Income dataset.

The COMPAS dataset comes from the data used in ProPublica's 2016 investigation into COMPAS, a risk-assessment algorithm used in the US criminal justice system to help inform decisions such as bail and sentencing.

The project started from a simple baseline pipeline provided for the practical classes. It has been progressively improved throughout the semester by addressing weaknesses in the original preprocessing, validation, model selection, and evaluation procedures.

In Week 9, the pipeline was extended beyond COMPAS using **Option A: the Adult Income dataset**. This required separating dataset-specific configurations and entry points from the shared modelling workflow, allowing the same pipeline modules to be reused across different datasets.

The main goal is not only to build predictive models, but also to make the pipeline **reliable, reproducible, reusable, and easier to evaluate for both predictive performance and fairness**.

## Project Structure

```text
.
├── .gitignore
├── config.yaml                  # COMPAS configuration
├── config_adult.yaml            # Adult Income configuration
├── main.py                      # COMPAS entry point
├── main_adult.py                # Adult Income entry point
├── requirements.txt             # Python dependencies
├── week9_confirmation.ipynb     # Mini analysis of the new dataset 
│
├── Classes/
│   ├── W3_Notebooks/
│   ├── W4_Notebooks/
│   ├── W5_Notebooks/
│   ├── W6_Notebooks/
│   ├── W8_Notebooks/
│   └── W9_Notebooks/
│
├── data/
│   ├── compas_two_year_recidivism.csv
│   ├── adult_train.csv
│   ├── adult_new.csv
│   └── README.md                # Dataset description and data dictionary
│
├── results/                     # COMPAS experiment reports
├── results_adult/               # Adult experiment reports and predictions
│   └── adult_predictions.csv
│
├── src/
│   ├── __init__.py
│   ├── data.py                  # Data loading
│   ├── data_diagnostics.py      # Data quality checks
│   ├── evaluate.py              # Cross-validation and fairness evaluation
│   ├── explain.py               # SHAP and LIME explainability
│   ├── model.py                 # Model construction
│   ├── pipeline.py              # Shared modelling and evaluation workflow
│   ├── predict.py               # Predictions for new, unlabelled data
│   ├── preprocessing.py         # Cleaning, feature engineering and preprocessing
│   ├── results.py               # Saving experiment reports and scores
│   └── tuning.py                # Hyperparameter tuning and nested CV
│
└── venv/                        # Local virtual environment (ignored by Git)

```

The project now uses separate configuration files and entry points for each dataset, while keeping the modelling, preprocessing, evaluation, and prediction logic in shared modules under src/.

## Pipeline Progress

The pipeline is being improved incrementally throughout the practical classes.

| Week  | Focus                           | Main changes                                                                                                                                                                                                                                             |
| ----- | ------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **2** | Introduction and baseline         | Created the initial end-to-end pipeline, including data loading, basic preprocessing, train/test split, Logistic Regression baseline, accuracy evaluation, train/test comparison, and an initial fairness check using false-positive rates by race.      |
| **3** | EDA, preprocessing and validation | Added data diagnostics, improved missing-value handling, domain-rule checks, duplicate removal, category standardisation, leak-safe preprocessing, redundant-feature removal, empirical preprocessing selection, and 5-fold stratified cross-validation. |
| **4** | Model comparison and validation | Changed the selected scaler from Robust Scaling to Standard Scaling, evaluated Decision Tree, Random Forest, Logistic Regression and a Dummy baseline using the same 5-fold stratified cross-validation procedure, and extended the fairness analysis to out-of-fold predictions across the full development set. |
| **5 and 6** | Feature engineering, ensemble models and hyperparameter tuning | Added engineered features, expanded the model comparison to include AdaBoost, implemented Optuna-based hyperparameter tuning and nested cross-validation, and compared predictive performance and fairness across tuned models. |
| **7** | Model comparison, nested tuning and model selection | Expanded the comparison to include Naive Bayes, Gradient Boosting and HistGradientBoosting, alongside the previously evaluated models. Used ROC-AUC as the primary selection metric, compared untuned and tuned performance using nested cross-validation where tuning is available, and included a Dummy Classifier floor as a baseline. Continued to keep the test set locked during model selection. |
| **8** | XGBoost and feature selection | Added XGBoost and a voting-based feature selector. Compared tuned XGBoost models with and without feature selection using nested cross-validation and a corrected paired test. Feature selection retained 3 of the 12 available features with very similar validation performance. |
| **9** | Beyond COMPAS: Adult Income and reusable pipeline | Extended the pipeline to a second dataset using a separate configuration and entry point. Generalised the fairness report, handled Adult-specific missing values and feature decisions, and generated predictions for 2,000 unlabelled observations. |
| **10** | Configurable imputation and model persistence | Added configurable numerical imputation strategies (Median, KNN, Iterative and Random Forest), compared their performance using 5-fold cross-validation and corrected paired tests, selected Median, and implemented model saving and prediction on new unlabelled data. |
| **11** | Anomaly detection and predictive performance | Added configurable Isolation Forest and Local Outlier Factor anomaly scoring inside the preprocessing pipeline. Compared both methods with a no-anomaly baseline using identical five-fold cross-validation, corrected paired tests and out-of-fold anomaly analysis. Found no predictive improvement from adding anomaly scores, although Isolation Forest identified a small group with a higher reoffending rate. |
| **13** | Model explainability | Added SHAP and LIME to the COMPAS pipeline, compared global feature importance, explained high- and low-probability individuals, and evaluated LIME fidelity. |


### Week 2 - Baseline

The initial pipeline was deliberately simple and provided a starting point for the project.

It included:

* A single train/test split.
* Basic preprocessing using `dropna()` and one-hot encoding.
* Logistic Regression as the baseline model.
* Train and test accuracy comparison to identify possible overfitting.
* A basic fairness analysis comparing the model's false-positive rate by race with COMPAS.
* Automatic saving of results to the `results/` directory.

### Week 3 - EDA, Preprocessing and Validation

The pipeline was substantially improved based on the findings from the EDA.

The main changes were:

* Diagnosed missingness using statistical tests.
* Checked for invalid values using domain rules.
* Identified and removed duplicate rows.
* Standardised inconsistent categorical values.
* Added missingness indicators where missingness was informative.
* Replaced the previous `dropna()` approach with explicit imputation.
* Moved preprocessing into a leak-safe pipeline applied after the train/test split.
* Identified and removed redundant features using correlation and VIF.
* Empirically compared different encoder/scaler combinations.
* Added 5-fold stratified cross-validation to assess model stability.

### Week 4 - Model Comparison and Cross-Validation

Week 4 extended the evaluation beyond a single model and made cross-validation the main basis for comparing the candidate models.

The main changes were:

* Changed the selected scaler from Robust Scaling to Standard Scaling.
* Evaluated four models using the same preprocessing and validation procedure: Decision Tree, Random Forest, Logistic Regression, and Dummy Classifier baseline
* Used 5-fold stratified cross-validation with accuracy as the main comparison metric.
* Reported the mean and standard deviation of training and validation accuracy across folds.
* Calculated the mean train-validation gap to assess possible overfitting.
* Generated out-of-fold predictions for the complete development set.
* Extended the fairness analysis to the out-of-fold predictions rather than relying on a single train/test split.
* Kept the test set locked and unevaluated during model selection.

This change makes the model comparison less dependent on the particular rows that happen to appear in a single validation split.

### Weeks 5 and 6 - Feature Engineering, Ensemble Models and Hyperparameter Tuning

This stage focused on improving the predictive pipeline through feature engineering, ensemble learning and systematic hyperparameter optimisation.

The main changes were:

* Feature engineering: Added juvenile_total_count, representing the combined juvenile offence counts, and prior_juvenile_overlap, indicating whether prior offences and juvenile offences are both present. The engineered features were incorporated into the existing preprocessing pipeline.

* Ensemble models: Expanded the model factory to support Random Forest and AdaBoost alongside Logistic Regression and the existing baseline models.

* Hyperparameter tuning: Integrated Optuna to search for promising model configurations using the development set.

* Nested cross-validation: Added an outer five-fold evaluation procedure with three-fold inner cross-validation and ten Optuna trials per outer fold. This helps estimate the generalisation performance of the tuning procedure while reducing the optimism associated with selecting the best configuration from a hyperparameter search.

### Week 7 - Hyperparameter Optimisation and Model Evaluation

In Week 7, I expanded the model comparison by introducing additional classification algorithms and evaluating their performance using ROC-AUC as the primary model-selection metric.

The main developments were:

* Expanded model comparison: Added Naive Bayes, Gradient Boosting and HistGradientBoosting to the existing set of models, which already included Logistic Regression, Decision Tree, Random Forest and AdaBoost. A Dummy Classifier was retained as a baseline for comparison.

* Gradient Boosting optimisation: Used Optuna to search for promising Gradient Boosting hyperparameter configurations and compared the tuned model's performance with its untuned version.

* ROC-AUC-based evaluation: Adopted ROC-AUC as the primary model-selection metric and expanded the comparison to include accuracy, balanced accuracy, precision, recall, F1-score, F2-score and Average Precision.

* Generalisation and overfitting analysis: Examined the differences between training and validation performance to identify models that may be overfitting. This highlighted the larger train-validation gaps observed for Decision Tree and Random Forest.

ROC-AUC was selected as the primary model selection metric because the task is to predict two-year recidivism, and ROC-AUC measures how well a model distinguishes between the two outcome classes across classification thresholds. This allows candidate models to be compared without relying exclusively on a fixed threshold such as 0.5.

### Week 8 - XGBoost and Feature Selection

Week 8 focused on introducing XGBoost and investigating whether feature selection could reduce model complexity without substantially affecting predictive performance.

The main developments were:

- XGBoost: Added XGBoost to the model factory and integrated it into the existing preprocessing, evaluation and hyperparameter-tuning pipeline.

- Feature selection: Implemented a voting-based selector combining Random Forest, Gradient Boosting and Logistic Regression to identify relevant features.

- Model comparison: Ran two tuned XGBoost experiments using the same nested cross-validation procedure: one with feature selection enabled and one without it. Both experiments used five outer folds, three inner folds and ten Optuna trials per outer fold.

The feature-selection experiment retained 3 of the 12 features: numeric__age, numeric__priors_count and categorical__age_cat.

| Metric | XGBoost with selection | XGBoost without selection |
|---|---:|---:|
| Nested CV ROC-AUC | 0.725 ± 0.013 | 0.726 ± 0.013 |
| Accuracy | 68.1% | 67.9% |
| Balanced accuracy | 67.1% | 66.9% |
| F1-score | 0.613 | 0.614 |
| Average Precision | 0.685 | 0.685 |
| Mean train-validation gap | +0.006 | +0.010 |
| Features retained | 3 of 12 | 12 of 12 |

A corrected paired test comparing the five outer folds (test/train ratio = 0.25) found a mean ROC-AUC difference of −0.0012, with feature selection winning 2 out of 5 folds. The result was not statistically significant (t = −0.389, p = 0.7174), indicating no evidence of a performance difference between the configurations. However, this does not prove equivalence, and the test used rounded fold scores.

Overall, feature selection reduced the features from 12 to 3 while maintaining comparable predictive performance. Although the model without selection achieved a marginally higher ROC-AUC (0.726 vs. 0.725), the selection model had a slightly smaller train-validation gap. Therefore, feature selection is preferred for its greater simplicity without a meaningful loss in performance.

### Week 9 - Beyond COMPAS: Adult Income Dataset

Week 9 extended the project beyond the COMPAS dataset by implementing **Option A: Adult Income**.

The objective was to demonstrate that the existing pipeline could be reused for a different classification task without duplicating the modelling and evaluation code.

The main developments were:

- Separate configuration: Created config_adult.yaml to define the Adult dataset path, target, sensitive attribute, preprocessing choices, model parameters and output locations.

- Separate entry point: Created main_adult.py to run the Adult experiment independently of COMPAS.

- Shared pipeline: Moved the common modelling and evaluation workflow into src/pipeline.py, which receives the path to the dataset-specific configuration.

- Reusable prediction functionality: Added src/predict.py to generate predictions for a new dataset without requiring target labels.

- Generalised fairness evaluation: Updated the fairness report so that it can evaluate a sensitive attribute even when a dataset does not contain the original COMPAS score_text variable.

- Adult-specific preprocessing: Handled placeholder values, missing observations, redundant columns and dataset-specific feature decisions.

- Prediction generation: Generated and validated predictions for all 2,000 rows in adult_new.csv.

The new architecture allows each dataset to have its own configuration and entry point while reusing the same shared preprocessing, model-building, evaluation and prediction modules.

#### Data Preparation and Feature Decisions

Target and identifier: 

- income_over_50k is the prediction target.

- id is retained for the final prediction output but excluded from model features.

- fnlwgt is excluded because it represents a census sampling weight rather than an individual characteristic intended for this prediction task.

Sensitive attributes:

- race is used as the sensitive attribute for fairness analysis and is excluded from the model features.

- sex remains a model feature and is included in the categorical preprocessing.

Redundant feature:

- education is removed because education_num provides a numerical representation of educational level. Keeping both would introduce redundant information.

Categorical missing values:

- The ? placeholder in workclass, occupation and native_country is converted into missing data.

- Missing values are imputed using the configured categorical imputation strategy.

- Missingness indicators are added for workclass and occupation, because their missingness patterns were found to overlap and may contain information.

- native_country is imputed without an additional missingness indicator.

Numeric missing values and validity checks:

- The configured numeric features are handled through numerical imputation.

- Domain validity rules are configured for age, hours_per_week, capital_gain and capital_loss.

- The value 99999 in capital_gain is retained because it is a valid top-coded value in the dataset, rather than being treated as missing.

#### Feature Selection Status

Feature selection is disabled for the Adult experiment. The model therefore uses the configured source features rather than selecting a smaller subset through the Week 8 voting-based selector.

The Adult configuration contains 36 source features: 23 numerical and 13 categorical.

The anonymised variables v01 to v25 are retained rather than being removed manually.

The final transformed feature matrix may contain additional columns due to categorical encoding and missingness indicators.

#### WHat Broke, Why, ahd How It Was Fixed

Adapting the pipeline to a new dataset revealed that some parts of the original implementation were too closely tied to COMPAS-specific variables.

| Issue | Why it happened | Fix |
|---|---|---|
| Fairness report expected `score_text` | The original fairness comparison was designed around the COMPAS score and its categories. Adult does not contain this variable. | Generalised `fairness_report()` to always calculate the model's FPR by the configured sensitive attribute, and only compare with COMPAS when `score_text` is available. |
| Dataset-specific columns and preprocessing | COMPAS and Adult have different target variables, sensitive attributes, numeric and categorical features, and missing-value patterns. | Moved dataset-specific settings into separate YAML configurations while keeping the preprocessing and modelling workflow shared. |
| Different output files and experiment results | Running multiple datasets through the same default output paths could mix reports and scoreboard entries. | Added separate output directories and scoreboard paths for Adult and COMPAS. |
| New unlabelled prediction dataset | `adult_new.csv` does not contain the target variable, so it cannot be evaluated like the labelled training dataset. | Added `src/predict.py` to apply the same cleaning and feature preparation steps and generate probabilities and class predictions without requiring target labels. |
| Duplicate handling during prediction | Removing duplicate observations from prediction data would cause some input rows to receive no prediction. | Kept duplicate removal in the training workflow but preserved every input row during prediction. |

These changes made the pipeline more reusable and allowed the Adult experiment to run without changing the original COMPAS configuration or duplicating the modelling workflow.

#### Model Evaluation and Results

The Adult model was evaluated using five-fold stratified cross-validation on the development set.

The labelled dataset was divided into:

- 4,800 development observations, used for cross-validation and model fitting.

- 1,200 locked test observations, kept separate and not used during model selection or evaluation.

The primary selection metric was ROC-AUC.

The XGBoost model used the following configured hyperparameters:

| Parameter | Value |
|---|---:|
| Number of estimators | 300 |
| Learning rate | 0.05 |
| Maximum depth | 4 |
| Random state | 42 |

Hyperparameter tuning was disabled for this experiment. The model was evaluated using its configured default parameters.

The Dummy Classifier provided a no-model reference point.

| Run | Model | Evaluation | ROC-AUC | Accuracy | F1-score (class 1) |
|---|---|---|---:|---:|---:|
| No-model baseline | Dummy Classifier | 5-fold CV | 0.500 | 0.760 | 0.000 |
| Adult baseline | XGBoost | 5-fold CV | **0.908 ± 0.018** | **0.861 ± 0.017** | **0.671 ± 0.045** |

The XGBoost model exceeded all three target metrics:

| Target metric | Required score | Adult result | Status |
|---|---:|---:|---|
| ROC-AUC | ≥ 0.900 | **0.908** | Achieved |
| Accuracy | ≥ 0.855 | **0.861** | Achieved |
| F1-score (class 1) | ≥ 0.660 | **0.671** | Achieved |

Additional cross-validation results:

| Metric | Mean | Standard deviation |
|---|---:|---:|
| Balanced accuracy | 0.770 | 0.028 |
| Precision | 0.771 | 0.042 |
| Recall | 0.595 | 0.051 |
| F1-score | 0.671 | 0.045 |
| F2-score | 0.623 | 0.049 |
| ROC-AUC | 0.908 | 0.018 |
| Average Precision | 0.791 | 0.030 |

The out-of-fold confusion matrix at a classification threshold of 0.5 was:

| Actual class | Predicted 0 | Predicted 1 |
|---|---:|---:|
| 0 | 3,448 | 203 |
| 1 | 465 | 684 |

The model identifies the negative class more successfully than the positive class. In particular, the recall for class 1 is 0.595, meaning that some observations with income above $50,000 are still classified as negative at the selected threshold.

The mean train-validation ROC-AUC gap was +0.068, suggesting some overfitting. Nevertheless, the validation results were sufficiently strong to meet all three target metrics without additional tuning.

#### Fairness Analysis

Fairness was evaluated using the false-positive rate (FPR) across racial groups, based on out-of-fold predictions on the Adult development set.

The FPR measures the proportion of actual negative observations incorrectly predicted as positive.

The model's FPR at a threshold of 0.5 was:

| Race group | False-positive rate | Number of actual negatives |
|---|---:|---:|
| Amer-Indian-Eskimo | 0.03 | 38 |
| Asian-Pac-Islander | 0.10 | 107 |
| Black | 0.03 | 387 |
| Other | 0.00 | 39 |
| White | 0.06 | 3,080 |

These results show variation in false-positive rates across racial groups. However, the group sizes are very different, and the estimates for smaller groups are less reliable.

This is a descriptive fairness check rather than a complete fairness audit. It does not establish that the model is fair overall, and further analysis would be needed to assess other measures such as false-negative rates, recall, calibration and predictive performance across groups.

#### Prediction on adult_new.csv

After evaluation, the XGBoost pipeline was refitted using all 4,800 development observations.

The fitted model was then applied to adult_new.csv, which contains 2,000 unlabelled observations.

The output contains all 2,000 input observations:

| Prediction | Number of observations | Percentage |
|---|---:|---:|
| 0 - Income ≤ $50K | 1,634 | 81.7% |
| 1 - Income > $50K | 366 | 18.3% |
| **Total** | **2,000** | **100%** |

The generated file is results_adult/adult_predictions.csv. It contains the original id, the predicted probability and the predicted class for each observation.

#### Hardest Assumption and What Led to the Traget Scores

The hardest assumption was deciding how to interpret the Adult dataset's variables without introducing unnecessary information or removing potentially useful features. In particular, fnlwgt is a census sampling weight rather than a personal characteristic, education overlaps with education_num, and race was reserved for fairness analysis while sex remained a model feature. Keeping the anonymised variables and handling missingness explicitly allowed the model to use the available information without relying on arbitrary feature removal. The configured XGBoost model, together with target encoding, standard scaling and the imputation strategy, achieved ROC-AUC of 0.908, accuracy of 0.861 and class 1 F1-score of 0.671, meeting all three target scores without hyperparameter tuning.

### Week 10 - Configurable Imputation and Model Persistence

Week 10 was implemented using the **Adult Income dataset**, building on the reusable pipeline developed in Week 9. The imputation experiments and the model persistence and prediction workflow were therefore tested through `main_adult.py` and `config_adult.yaml`, rather than through the original COMPAS entry point. This allowed the new functionality to be validated in the second dataset supported by the project.

The main focus was making numerical imputation configurable, comparing alternative strategies, and extending the pipeline to save fitted models and generate predictions on new, unlabelled datasets.

#### Missing-value imputation

Four numerical imputation strategies were evaluated: Median, KNN, Iterative and Random Forest. All experiments used the same XGBoost model, five-fold stratified cross-validation, and ROC-AUC as the primary selection metric. The same dataset, model hyperparameters and validation procedure were maintained across experiments to make the comparison consistent.

The results were:

| Imputation strategy | Mean ROC-AUC | Standard deviation |
|---|---:|---:|
| **Median** | **0.908** | 0.018 |
| KNN | 0.907 | 0.018 |
| Iterative | 0.906 | 0.019 |
| Random Forest | 0.907 | 0.019 |

Median achieved the highest mean ROC-AUC, although the differences between the four strategies were very small.

Corrected paired tests were performed to compare the fold-level ROC-AUC scores. None of the pairwise comparisons reached statistical significance at the 5% level (all p-values > 0.05). These results should be interpreted as approximate because the available fold scores were rounded to three decimal places.

Overall, Median was selected because it achieved the highest average ROC-AUC while being simpler and computationally more efficient than the alternative strategies. The results did not provide sufficient statistical evidence to establish that it was superior to the other imputers.

#### Saving and predicting on new data

The pipeline now saves the fitted model to the path configured through `output.model_path`. The `models/` directory is excluded from Git using `.gitignore`.

The new prediction module, `src/predict.py`, loads the saved pipeline and applies the same preprocessing steps to new unlabelled data.

For the Adult Income dataset, predictions were generated using:

```bash
python -m src.predict data/adult_new.csv predictions.csv
```

The command generates predictions using the saved pipeline and writes them to `predictions.csv`.

The output contains:

- `id`: the original identifier of each observation.
- `probability`: the predicted probability of belonging to class 1.
- `prediction`: the predicted class using the configured classification threshold.

The prediction workflow was tested on all 2,000 observations in `adult_new.csv`, confirming that every input row receives a prediction.

The pipeline also generates `results_adult/adult_predictions.csv` when run through `main_adult.py`.

### Week 11 - Anomaly Detection and Predictive Performance

Week 11 investigated whether anomaly detection could provide additional predictive information for the COMPAS two-year recidivism task.

#### Hypothesis

My initial hypothesis was that adding an anomaly score would have a limited effect on predictive performance.

Individuals who reoffend are not necessarily statistical outliers. Although recidivism may be associated with characteristics such as age and prior criminal history, these characteristics do not necessarily make an individual unusual compared with the rest of the dataset.

Anomaly detection can identify observations with unusual combinations of features, but being an outlier does not automatically imply a higher likelihood of reoffending.

I therefore expected that anomaly scores might identify some groups with different reoffending rates without necessarily improving the model's overall ability to distinguish between individuals who reoffend and those who do not.

#### Experimental Design

Three configurations were compared:

- **None:** No anomaly detection was applied.
- **Isolation Forest:** Added an anomaly score using Isolation Forest.
- **Local Outlier Factor (LOF):** Added an anomaly score using Local Outlier Factor with 20 neighbours.

The anomaly detector was integrated into the preprocessing pipeline. This ensured that it was fitted only on the training portion of each cross-validation fold, avoiding information leakage from validation observations.

All three experiments used the same:

- XGBoost model and hyperparameters.
- Five-fold stratified cross-validation, with shuffling and random state 42.
- Preprocessing configuration, including target encoding and standard scaling.
- Development dataset of 5,771 observations.
- Locked test set of 1,443 observations, which remained unused.
- ROC-AUC as the primary selection metric.

Hyperparameter tuning and feature selection were disabled. The only experimental variable was the anomaly detection method.

The XGBoost model used 300 estimators, a learning rate of 0.05, maximum depth of 4 and random state 42.

#### Predictive Performance

The results were:

| Anomaly method | Mean ROC-AUC | Standard deviation |
|---|---:|---:|
| **None** | **0.722647** | 0.017792 |
| Isolation Forest | 0.716768 | 0.016226 |
| Local Outlier Factor | 0.719103 | 0.014091 |

The configuration without anomaly detection achieved the highest mean ROC-AUC. Both anomaly detection methods produced slightly lower average performance.

To assess whether these differences were consistent across folds, corrected paired t-tests were performed using the five fold-level ROC-AUC scores. The test/train ratio was 0.25, corresponding to the validation-to-training size ratio in five-fold cross-validation.

| Comparison (A − B) | Mean ROC-AUC difference | A wins | t-statistic | p-value |
|---|---:|---:|---:|---:|
| None − Isolation Forest | +0.005879 | 5/5 | 5.109 | **0.0069** |
| None − LOF | +0.003544 | 4/5 | 1.115 | 0.3273 |
| Isolation Forest − LOF | −0.002335 | 1/5 | −0.911 | 0.4137 |

The comparison between no anomaly detection and Isolation Forest was statistically significant at the 5% level (p = 0.0069). The configuration without anomaly detection achieved a higher ROC-AUC in all five folds.

The other two comparisons were not statistically significant. Therefore, there was insufficient evidence to conclude that the differences between those configurations reflected a consistent performance difference.

These tests are based on only five folds and should be interpreted cautiously. The reported p-values are not adjusted for multiple comparisons. The fold scores used in the calculations were taken to six decimal places.

#### Reoffending Rate Among the Most Unusual Individuals

In addition to predictive performance, I investigated whether the individuals identified as most unusual had a different reoffending rate.

For each anomaly detection method, out-of-fold anomaly scores were collected. Each individual was scored using a detector fitted on the corresponding training folds, rather than on that individual's validation fold.

The top 5% of individuals with the highest anomaly scores were then compared with the remaining 95%.

| Anomaly method | Top 5% most unusual | Remaining 95% | Difference |
|---|---:|---:|---:|
| Isolation Forest | **71.3%** | 43.7% | +27.6 percentage points |
| Local Outlier Factor | **53.6%** | 44.6% | +9.0 percentage points |

Isolation Forest identified a group of 289 individuals with a reoffending rate of 71.3%, compared with 43.7% among the remaining 5,482 individuals.

LOF also identified a group with a higher reoffending rate, although the difference was smaller: 53.6% compared with 44.6%.

These results suggest that unusual combinations of characteristics may be associated with different reoffending rates. However, this is an exploratory association, not evidence that being an outlier causes reoffending or that anomaly detection provides a reliable individual risk assessment.

The anomaly scores were generated by different fold-specific detectors, so their scales may vary between folds. The pooled ranking across folds should therefore also be interpreted as exploratory.

#### Conclusion

The results partially supported the initial hypothesis.

Adding anomaly detection did not improve overall predictive performance. The configuration without anomaly detection achieved the highest mean ROC-AUC (0.722647), and its advantage over Isolation Forest was statistically significant in the corrected paired comparison. The difference compared with LOF was not statistically significant.

Nevertheless, the anomaly analysis revealed an interesting distinction between the two methods. Isolation Forest identified a small group with a substantially higher reoffending rate, whereas LOF showed a more modest difference.

This illustrates that anomaly detection may help identify unusual subgroups without necessarily improving the predictive performance of a classification model.

Overall, anomaly detection was not retained as a default component of the COMPAS pipeline. The default configuration remains `none`, while Isolation Forest and LOF remain available as optional methods for further experimentation.

### Week 13 - Model Explainability (SHAP and LIME)

Week 13 extended the COMPAS pipeline with explainability techniques to understand which features influence the model's predictions, both globally and for individual observations.

Two methods were implemented:

* SHAP: Measures each feature's contribution to the model output and provides global and individual explanations.

* LIME: Approximates the model locally using a simpler interpretable model to explain individual predictions.

#### Implementation

The main changes were:

- Created src/explain.py to implement the explainability analysis.

- Added an explain section to config.yaml to configure the analysis.

- Integrated explainability into the COMPAS pipeline, executed through main.py.

- Added shap, lime and matplotlib to requirements.txt.

- Generated feature-importance plots, individual SHAP and LIME explanations, and CSV reports.

The analysis used the development set, keeping the locked test set untouched.

The explainability results were saved in `results/explain_20261209_123125/`, including:

- `permutation_importance.png` and `permutation_importance.csv`
- `shap_importance.png` and `shap_importance.csv`
- `shap_summary.png`
- `shap_high.png` and `shap_low.png`
- `lime_high.png` and `lime_low.png`
- `individual_predictions.csv`
- `lime_fidelity.csv`

#### Global Feature Importance

The three most important features according to permutation importance were:

| Rank | Feature        | Mean importance |
|------|----------------|----------------:|
| 1    | `priors_count` |        0.159711 |
| 2    | `age`          |        0.057263 |
| 3    | `age_cat`      |        0.019706 |

The three most important features according to mean absolute SHAP values were:

| Rank | Feature       | Mean absolute SHAP |
|------|---------------|-------------------:|
| 1    | priors_count  | 0.617455           |
| 2    | age           | 0.360049           |
| 3    | age_cat       | 0.129071           |

#### Do the rankings agree?

Yes. Both methods identify the same three features in exactly the same order: priors_count, age and age_cat.

This suggests that prior criminal history and age-related information are the main features influencing the model's predictions.

The numerical values are not directly comparable: permutation importance measures the decrease in ROC-AUC after shuffling a feature, whereas SHAP measures its contribution to the model output. SHAP also includes transformed features, such as anomaly_score, which can lead to differences beyond the top three.

#### Individual Explanations

Two individuals were selected from the development set: the one with the highest and the one with the lowest predicted probability of recidivism.

##### High-probability individual – COMPAS ID 659

<badge color="warning">98.42% predicted probability</badge>

| Main SHAP feature    | Contribution | Effect on model output |
|----------------------|-------------:|------------------------|
| Age                  |       +2.957 | Pushes towards recidivism |
| Age category         |       +0.503 | Pushes towards recidivism |
| Anomaly score        |       +0.489 | Pushes towards recidivism |
| Juvenile other count |       +0.262 | Pushes towards recidivism |
| Prior convictions    |       -0.245 | Pushes away from recidivism |

Age was the strongest contributor, pushing the prediction towards recidivism. Age category, anomaly score and juvenile other count also contributed positively.

LIME similarly highlighted younger age-related features as increasing the prediction. This broadly agrees with SHAP on the direction of the prior-conviction contribution for this individual, although the two methods use different explanation scales and approaches.

In plain language, the model assigned this individual a very high probability mainly due to the contribution of age and related features.

LIME identified age-related conditions as important positive contributors: age <= 25 had a weight of +0.1599 and age_cat=Less than 25 had a weight of +0.0904. The prior-conviction interval (0 < priors_count <= 2) had a negative weight of −0.1625. This broadly agrees with SHAP on the importance of age, although the prior-conviction contribution differs in direction from the overall interpretation of the individual's SHAP contributions.

##### Low-probability individual – COMPAS ID 4968

<badge color="success">6.89% predicted probability</badge>

| Main SHAP feature | Contribution | Effect on model output |
|-------------------|-------------:|------------------------|
| Age               |       -1.368 | Pushes away from recidivism |
| Prior convictions |       -0.450 | Pushes away from recidivism |
| Age category      |       -0.220 | Pushes away from recidivism |
| Anomaly score     |       -0.169 | Pushes away from recidivism |
| Charge degree     |       -0.133 | Pushes away from recidivism |

Age was again the strongest contributor, but this time it pushed the prediction away from recidivism. Prior convictions and the other listed features also contributed negatively.

LIME also identified older age-related features and the prior-conviction interval as decreasing the prediction.

In plain language, the model assigned this individual a low probability mainly because age and prior-conviction-related information pushed its prediction towards the non-recidivism class.

LIME assigned negative weights to age > 42 (−0.1442), age_cat=Greater than 45 (−0.0451) and the prior-conviction interval (−0.1671). These features therefore pushed the local LIME prediction downwards. This broadly agrees with SHAP on the negative contribution of age-related features and prior convictions. However, charge degree had a positive LIME weight (+0.0435), whereas its SHAP contribution was negative (−0.1332).

#### Do SHAP and LIME Agree?

The methods show partial agreement. Both highlight age-related features as important, and they agree on the negative contribution of age-related features and prior convictions for the low-probability individual.

However, some individual feature contributions differ. For the high-probability individual, the prior-conviction interval has a negative LIME weight, while the corresponding SHAP contribution is also negative, although the interpretation of the broader prior-conviction feature should be treated cautiously. For the low-probability individual, charge degree has a negative SHAP contribution but a positive LIME contribution.

These differences are expected because SHAP and LIME use different approaches and explanation scales. Furthermore, LIME's low fidelity scores limit confidence in its local explanations.

#### Is LIME's Fidelity High Enough to Trust?

The LIME fidelity scores were:

| Individual       | Fidelity (R²) |
|------------------|--------------:|
| High probability |        0.2643 |
| Low probability  |        0.2355 |

Both scores are low, indicating that the local surrogate models reproduce the original model's predictions poorly.

Therefore, LIME's fidelity is not high enough to confidently trust these individual explanations. They should be treated as exploratory rather than reliable representations of the original model.

SHAP provides a more consistent feature-attribution explanation in this analysis. Its values explain the model's raw output (log-odds), not probability percentage points: positive values push towards class 1 and negative values push away from it.

#### Conclusion

Week 13 added model explainability to the COMPAS pipeline. Permutation importance and SHAP agreed on the three most important features: priors_count, age and age_cat.

For the two selected individuals, SHAP and LIME showed partial agreement, particularly regarding age-related features. However, the low LIME fidelity scores (0.2643 and 0.2355) mean that its explanations cannot be considered sufficiently reliable.

Overall, explainability improved understanding of the model's behaviour, but these explanations describe the model's predictions, not the causes of recidivism or an individual's actual future behaviour.

## Preprocessing

The preprocessing decisions were based on the EDA performed in:

* `Practical/W3/notebooks/01_eda_introduction.ipynb`
* `Practical/W3/notebooks/02_preprocessing.ipynb`

### Missing and Invalid Values

| Column(s)                                              | Issue                                     | Treatment                                 |
| ------------------------------------------------------ | ----------------------------------------- | ----------------------------------------- |
| `age`                                                  | ~2% missing                               | Median imputation                         |
| `juv_fel_count`                                        | ~3% missing                               | Median imputation                         |
| `priors_count`                                         | ~7% missing, including placeholder values | Median imputation + missingness indicator |
| `c_charge_degree`                                      | ~3.2% missing                             | Mode imputation + missingness indicator   |
| `race`                                                 | ~1% missing / placeholder values          | Mode imputation                           |
| `sex`                                                  | ~1.5% missing / placeholder values        | Mode imputation                           |
| `age`, `decile_score`, `juv_fel_count`, `priors_count` | Invalid or out-of-range values            | Converted to `NaN` before imputation      |

Missingness in `priors_count` and `c_charge_degree` was treated differently because the EDA indicated that it was associated with other variables, particularly `age_cat`. Missingness indicators were therefore added for these columns.

### Categorical Values

Inconsistent category values caused by differences in casing, whitespace, or abbreviations were standardised so that each category has a consistent representation.

### Duplicate Rows

The dataset contained **72 exact duplicate rows**, all associated with repeated IDs.

These duplicates were removed while keeping the first occurrence.

### Redundant Features

The following features were removed because they contained information already represented by other variables:

* `prior_offenses`
* `age_in_months`
* `juvenile_total`

The redundancy was identified using correlation analysis and VIF. In particular, `juvenile_total` was identified as an exact sum of other variables through the multicollinearity analysis.

### Feature Engineering

Two features were added:

* juvenile_total_count: the sum of juv_fel_count, juv_misd_count and juv_other_count, preserving missingness when the required component values are incomplete.

* prior_juvenile_overlap: an indicator of whether an individual has both a positive prior-offence count and at least one recorded juvenile offence, while preserving missingness when the required information is unavailable.

These features were designed to represent combined juvenile offending history and the overlap between juvenile and prior offences. Their contribution should be assessed through validation rather than assumed to improve predictive performance.

## Encoder and Scaler Selection

Different preprocessing combinations were compared empirically using Logistic Regression.

The experiment evaluated:

* **4 encoders:** one-hot, ordinal, count, and target encoding.
* **4 scalers:** none, standard, min-max, and robust scaling.
* **15 repeated train/test splits.**

The combinations were compared using mean accuracy across the repeated splits.

The best-performing combination in this experiment was:

**Target Encoding + Standard Scaling**

However, the paired comparison with the runner-up showed that the difference was within the variation observed across the repeated splits. Therefore, the selected preprocessing combination should not be interpreted as definitively superior.

During Week 4, the scaler used in the pipeline was changed from Robust Scaling to Standard Scaling. The results below allow the effect of this change to be assessed together with the updated cross-validation procedure.

## Hyperparameter Tuning and Validation

Optuna was used to search the hyperparameter spaces defined in the dataset-specific configuration files.

For the COMPAS experiments, nested cross-validation used five outer folds, three inner folds and ten optimisation trials per outer fold. The outer validation folds provided the main estimate of generalisation performance, while the best Optuna score was treated as a tuning result rather than an unbiased performance estimate.

After nested cross-validation, a separate search on the complete development set selected the configuration used to refit the final model. The locked test set was not used in either optimisation procedure.

For the Week 9 Adult experiment, tuning was disabled because the configured XGBoost model already met all three target metrics.

## Models and Validation

The pipeline supports several models through a common preprocessing and evaluation workflow:

* Logistic Regression
* Decision Tree
* Random Forest
* AdaBoost
* Naive Bayes
* Gradient Boosting
* HistGradientBoosting
* Dummy Classifier baseline
* XGBoost

The Dummy Classifier provides a reference point for interpreting predictive performance.

The pipeline uses stratified cross-validation to preserve the approximate class proportions across folds. During hyperparameter tuning, nested cross-validation separates the inner optimisation procedure from the outer performance evaluation.

The reported metrics include:

* Training and validation accuracy for each fold
* Mean and standard deviation of training and validation accuracy
* Mean train–validation gap
* Out-of-fold precision, recall and F1-scores
* Out-of-fold accuracy and balanced accuracy
* ROC-AUC and average precision
* False-positive rates by sensitive groups
* Optuna's selected hyperparameters and best inner cross-validation score, when tuning is enabled
* Nested cross-validation results, when tuning is enabled

For COMPAS, the development set contains 5,771 rows and the separate test set contains 1,443 rows.

For Adult Income, the development set contains 4,800 rows and the separate test set contains 1,200 rows.

The test sets remain locked during model selection.

## Results

### Week 2 - Baseline Results

Two baseline models were evaluated:

| Model               | Test Accuracy | Train–Test Gap |
| ------------------- | ------------: | -------------: |
| Logistic Regression |     **67.8%** |       **0.1%** |
| Decision Tree       |         66.8% |           1.2% |

The models had similar performance on the test set.

The Decision Tree had higher recall for class 1:

* Decision Tree: **0.65**
* Logistic Regression: **0.60**

The F1-scores were also similar:

* Class 0: Logistic Regression **0.72**, Decision Tree **0.69**
* Class 1: Logistic Regression **0.63**, Decision Tree **0.64**

For the main African-American group, the false-positive rates were:

* Logistic Regression: **0.33**
* Decision Tree: **0.39**
* COMPAS: **0.44**

These results were based on the specific configurations tested and should not be interpreted as the maximum performance achievable by either model, since no hyperparameter search was performed at this stage.

### Week 3 - Improved Pipeline

With the improved preprocessing pipeline, the Decision Tree achieved:

* **66.5% test accuracy**
* **65.0% balanced accuracy**
* **0.706 test ROC-AUC**

Using 5-fold stratified cross-validation:

* **67.8% mean accuracy**
  SD = **1.3%**
* **0.716 mean ROC-AUC**
  SD = **1.3%**

### Week 2 vs. Week 3

The Week 3 Decision Tree achieved a very similar test accuracy to the Week 2 Decision Tree:

| Metric            | Week 2 | Week 3 |
| ----------------- | -----: | -----: |
| Test Accuracy     |  66.8% |  66.5% |
| Balanced Accuracy |      — |  65.0% |
| Test ROC-AUC      |      — |  0.706 |
| CV Mean Accuracy  |      — |  67.8% |
| CV Accuracy SD    |      — |   1.3% |
| CV Mean ROC-AUC   |      — |  0.716 |
| CV ROC-AUC SD     |      — |   1.3% |

The small difference in test accuracy suggests that the new preprocessing did not produce a clear improvement in accuracy on this particular test split.

However, Week 3 represents an important methodological improvement. The pipeline now handles missing and invalid data more carefully, avoids preprocessing leakage, removes redundant features, and uses cross-validation to assess model stability.

Therefore, the main progress from Week 2 to Week 3 is **the quality and reliability of the pipeline and validation process**, rather than a substantial increase in predictive accuracy.

### Week 4 - Model Comparison

Week 4 uses 5-fold stratified cross-validation with accuracy as the main metric. The same validation procedure was applied to all four candidate models.

| Model | Mean Train Accuracy | Train SD | Mean Validation Accuracy | Validation SD | Mean Gap |
|---|---:|---:|---:|---:|---:|
| Decision Tree | 68.4% | 0.5% | 67.4% | 1.8% | +1.0% |
| Random Forest | 69.0% | 0.5% | 68.0% | 1.5% | +1.0% |
| Logistic Regression | 67.5% | 0.3% | 67.2% | 1.3% | +0.3% |
| Dummy Classifier | 54.9% | 0.0% | 54.9% | 0.0% | 0.0% |

The three trained models have similar classification behaviour. In particular, all three identify class 0 more successfully than class 1, with class 1 recall ranging from 0.51 to 0.54.

The Dummy Classifier illustrates why accuracy alone should not be interpreted without considering the class distribution: although it obtains 54.9% accuracy, it predicts only class 0 and therefore has 0.00 recall for class 1.
 
### Week 3 vs Week 4

The Decision Tree provides the most direct comparison between the two weeks:

| Metric | Week 3 | Week 4 |
|---|---|---|
| CV Mean Accuracy | **67.8%** | **67.4%** |
| CV Accuracy SD | 1.3% | 1.8% |
| Validation Procedure | 5-fold stratified CV | 5-fold stratified CV |
| Scaler | Previous configuration | **Standard Scaling** |
| Models Evaluated | Decision Tree | DT, RF, LR, Dummy |

The Week 4 Decision Tree did not improve mean cross-validation accuracy, decreasing slightly from 67.8% to 67.4%. Therefore, Standard Scaling should not be described as an accuracy improvement.

Instead, Week 4 provides a more systematic comparison of four models using the same 5-fold stratified cross-validation procedure. The Random Forest achieved the highest mean validation accuracy at 68.0%, but the differences between the Decision Tree, Logistic Regression, and Random Forest were small.

Overall, Week 4 suggests that predictive accuracy remained around 67–68%. The main improvement was the more reliable and fair evaluation using 5-fold cross-validation and Out-of-Fold predictions, showing that the baseline results were stable rather than dependent on a single data split.

### Weeks 5 and 6 - Tuned MOdel Comparison

The three candidate models were evaluated using the same five-fold outer cross-validation procedure, with three inner folds and ten Optuna trials per outer fold.

| Metric | Logistic Regression | Random Forest | AdaBoost |
|---|---:|---:|---:|
| Initial five-fold CV accuracy | 67.2% | 67.3% | 68.2% |
| Nested CV accuracy | 67.1% | 67.8% | 68.2% |
| Nested CV accuracy SD | 1.5% | 1.4% | 1.5% |
| Mean train–validation gap | +0.4% | +1.7% | +0.3% |
| Out-of-fold class 1 F1-score | 0.57 | 0.61 | 0.61 |
| Out-of-fold macro F1-score | 0.65 | 0.67 | 0.67 |

The initial CV scores are from the configured model before tuning, while the nested CV results estimate the performance of the tuning procedure. The initial and nested CV results should therefore be interpreted as different stages of evaluation.

The searches on the complete development set selected the following configurations:

- **Logistic Regression:** `C ≈ 0.636`
- **Random Forest:** 332 estimators, maximum depth 10, minimum samples split 16, minimum samples leaf 1, and `max_features="sqrt"`.
- **AdaBoost:** 144 estimators, learning rate approximately 0.797, and base decision-tree depth 3.

These configurations were selected by maximising the inner cross-validation accuracy in the corresponding Optuna searches. Their best scores are not substitutes for the nested cross-validation estimates.

AdaBoost emerged as the strongest candidate in this experiment, offering the best overall balance between predictive performance and generalisation. Random Forest achieved comparable performance but exhibited a larger train–validation gap, while Logistic Regression provided a simpler alternative with relatively stable generalisation but slightly weaker predictive performance.

Overall, the results suggest that ensemble methods are promising for this task, with AdaBoost emerging as the leading candidate. However, the performance differences between models are modest, and the test set has not yet been evaluated. 

### Week 4 vs Weeks 5 and 6

Week 4's Random Forest achieved approximately 68.0% mean validation accuracy using standard five-fold cross-validation. In Week 6, feature engineering was introduced by adding juvenile_total_count and prior_juvenile_overlap, alongside Optuna-based hyperparameter tuning and nested cross-validation. The tuned Random Forest achieved 67.8% nested CV accuracy, while AdaBoost achieved 68.2%.

The Week 4 and Week 6 figures use different evaluation procedures, so these differences should not be interpreted as perfectly controlled improvements attributable to feature engineering or hyperparameter tuning alone. Nevertheless, Week 6 represents an important methodological improvement by combining feature engineering, ensemble models, systematic hyperparameter optimisation and nested cross-validation to support a more robust model comparison.

### Week 7

This week focused on comparing the models using ROC-AUC as the primary selection metric. Unlike accuracy, ROC-AUC evaluates how well a model distinguishes between the two classes across different classification thresholds, making it useful when assessing performance on an imbalanced dataset.

| Model | Mean ROC-AUC | Standard Deviation | Accuracy | F1-score | Average Precision |
|---|---:|---:|---:|---:|---:|
| AdaBoost | **0.727** | 0.014 | 0.682 | 0.611 | 0.687 |
| Gradient Boosting | **0.727** | 0.014 | 0.679 | 0.607 | 0.689 |
| Logistic Regression | 0.718 | 0.014 | 0.672 | 0.579 | 0.673 |
| HistGradientBoosting | 0.717 | 0.019 | 0.666 | 0.596 | 0.678 |
| Naive Bayes | 0.685 | 0.011 | 0.621 | 0.400 | 0.634 |
| Random Forest | 0.679 | 0.021 | 0.641 | 0.589 | 0.633 |
| Decision Tree | 0.602 | 0.012 | 0.604 | 0.531 | 0.531 |
| Dummy Classifier | 0.500 | 0.000 | 0.549 | 0.000 | — |

Evaluation note: The Week 7 table summarises the available cross-validation outputs. Although the pipeline is configured for nested cross-validation, the available reports do not establish a separate nested-CV estimate for every model. The explicitly reported nested-CV ROC-AUC for Gradient Boosting was approximately 0.727 ± 0.014. Tuned and untuned scores should only be compared when both values come from the corresponding evaluation procedure.

- **AdaBoost and Gradient Boosting achieved the strongest ROC-AUC results**, both reaching approximately 0.727. AdaBoost also achieved the highest accuracy (68.2%) and F1-score (0.611), while Gradient Boosting achieved the highest Average Precision (0.689). Their results are very similar, so neither model demonstrates a clear overall advantage across every metric.

- Logistic Regression achieved a ROC-AUC of 0.718, placing it close to the two boosting models. It also obtained an F1-score of 0.579 and Average Precision of 0.673, making it a competitive alternative with a simpler model structure.

- HistGradientBoosting achieved a ROC-AUC of 0.717, also close to Logistic Regression. However, its cross-validation standard deviation was slightly higher at 0.019, indicating more variation across folds than the leading models.

- Naive Bayes and Random Forest achieved lower ROC-AUC scores of 0.685 and 0.679, respectively. Although Random Forest obtained a higher F1-score than Naive Bayes, its relatively large train-validation gap of 0.122 suggests substantial overfitting. Decision Tree performed considerably worse than the leading models, with a ROC-AUC of 0.602 and a train-validation gap of 0.112, also indicating overfitting.

- The Dummy Classifier achieved a ROC-AUC of 0.500, corresponding to random discrimination. Its accuracy of 54.9% illustrates why accuracy alone can be misleading on an imbalanced dataset.

### Week 7 vs Weeks 5 and 6

Earlier experiments focused mainly on accuracy and the comparison between simpler models and tree-based approaches. Week 7 places greater emphasis on ROC-AUC as the model selection metric and compares a broader set of algorithms.

The results show that boosting methods, particularly AdaBoost and Gradient Boosting, are the strongest candidates in the current comparison. Logistic Regression remains competitive, while the Decision Tree and Random Forest results suggest that model complexity does not necessarily translate into better generalisation.

Direct numerical comparisons with previous weeks should be interpreted carefully because earlier summaries primarily reported accuracy, whereas this week's main ranking uses ROC-AUC. These metrics measure different aspects of performance.

Overall, AdaBoost and Gradient Boosting were the leading models in Week 7, with mean ROC-AUC scores of approximately 0.727. AdaBoost achieved the highest accuracy and F1-score, while Gradient Boosting obtained the highest Average Precision. Logistic Regression and HistGradientBoosting were close alternatives, whereas Naive Bayes, Random Forest, and Decision Tree showed weaker discrimination.

ROC-AUC remains the primary criterion for selecting a candidate model, but the final decision should also consider precision, recall, F1-score, cross-validation variability, overfitting, and fairness. The locked test set has not been evaluated, so these results should be treated as development-stage estimates rather than final test performance.

### Week 8 vs Week 7

Week 7's explicitly reported nested-CV result for Gradient Boosting was approximately 0.727 ± 0.014 ROC-AUC. In Week 8, tuned XGBoost achieved 0.725 ± 0.013 with feature selection and 0.726 ± 0.013 without feature selection.

| Model and evaluation stage | Mean ROC-AUC | Standard deviation |
|---|---:|---:|
| Week 7 - Gradient Boosting (nested CV) | 0.727 | 0.014 |
| Week 8 - XGBoost with feature selection (nested CV) | 0.725 | 0.013 |
| Week 8 - XGBoost without feature selection (nested CV) | 0.726 | 0.013 |

The Week 8 XGBoost results are very close to the Week 7 Gradient Boosting result, with differences of only 0.001–0.002 ROC-AUC. The standard deviations are also similar, suggesting comparable variation across the outer folds. These results do not show a clear predictive improvement over Week 7, although XGBoost provides another competitive boosting model and the feature-selection experiment demonstrates that a much smaller feature set can retain similar performance. This comparison should be interpreted cautiously: it compares different algorithms evaluated in different weekly experiments, rather than a single controlled experiment in which only the model was changed.

### Week 9 - Adult Income Results

The Adult Income experiment achieved the following results using XGBoost and five-fold stratified cross-validation:

| Metric | Mean | Standard deviation |
|---|---:|---:|
| ROC-AUC | 0.908 | 0.018 |
| Accuracy | 0.861 | 0.017 |
| Balanced accuracy | 0.770 | 0.028 |
| Precision | 0.771 | 0.042 |
| Recall | 0.595 | 0.051 |
| F1-score | 0.671 | 0.045 |
| F2-score | 0.623 | 0.049 |
| Average Precision | 0.791 | 0.030 |

The model achieved all three target scores: ROC-AUC of at least 0.90, accuracy of at least 0.855, and class 1 F1-score of at least 0.66.

Unlike the COMPAS experiments in previous weeks, the Adult experiment did not require hyperparameter tuning to reach the specified targets.

## Fairness Analysis

Fairness is assessed by comparing the false-positive rate (FPR) across racial groups.

The FPR measures the proportion of individuals who did not experience the positive outcome but were predicted as positive. It is one useful measure of potential disparities in classification, although it does not capture every dimension of fairness.

For COMPAS, the fairness report compares the model with COMPAS's own score where the original score_text variable is available.

For Adult Income, the fairness report evaluates the model's FPR by race. Since Adult does not contain the original COMPAS score, no comparison with COMPAS's score is made.

The Adult results showed variation in false-positive rates across racial groups, with values ranging from 0.00 to 0.10 in the development-set out-of-fold predictions.

Fairness should not be judged using FPR alone. The analysis must also consider recall, precision, group sample sizes and other potential sources of disparity. Estimates for groups with fewer observations are less reliable. The fairness results are therefore descriptive and should not be interpreted as proof that any model is fair overall.

## Running the Pipeline

### 1. Create the environment

#### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

#### Windows — PowerShell

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

If PowerShell blocks the activation script:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

#### Windows — Command Prompt

```cmd
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
```

The virtual environment only needs to be created and configured once.

### 2. Run COMPAS

With the environment active:

```text
python main.py
```

This runs the COMPAS experiment using config.yaml.

### 3. Run Adult Income

With the environment active:

```text
python main_adult.py
```

This runs the Adult Income experiment using config_adult.yaml.

The pipeline will:

1. Load the configured dataset.

2. Clean and preprocess the data.

3. Split the data into development and locked test sets.

4. Perform stratified cross-validation on the development set.

5. Run hyperparameter tuning if enabled in the configuration.

6. Generate out-of-fold classification and fairness reports.

7. Refit the selected pipeline on all development rows.

8. Generate predictions for new data if a prediction file is configured.

9. Save the scoreboard and full experiment report.

#### macOS / Linux

```bash
source venv/bin/activate
python main.py
```

#### Windows

```powershell
venv\Scripts\activate
python main.py
```

## Troubleshooting

### PowerShell execution policy

If PowerShell blocks the virtual-environment activation script, the following command can be used for the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

For a persistent user-level setting:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

If this is blocked by a school or organisation policy, Git Bash or Command Prompt can be used instead.

### Windows file permissions

If Python or the terminal cannot read or write files inside `Documents`, `Desktop`, or `Pictures`, check:

* **Windows Security → Virus & threat protection → Manage ransomware protection → Controlled folder access**
* **Settings → Privacy & security → File system**

Alternatively, move the project to another directory where the current user has full read/write access.

## Saving and Comparing Results

Each pipeline run is automatically saved as a timestamped file.

The COMPAS reports are stored in:

```text
results/
```

The Adult reports are stored in:

```text
results_adult/
```

The scoreboard paths are configured independently:

- COMPAS: results/runs.csv

- Adult Income: results_adult/runs.csv

This makes it possible to compare experiments without mixing results from different datasets.

Generated reports and scoreboards are experiment outputs rather than source code. Their tracking status is controlled by .gitignore.

The Adult prediction file, results_adult/adult_predictions.csv, is a required project output and should be included in the repository.

## GitHub Workflow

From the project root, with the virtual environment active:

```bash
git add .
git commit -m "Short description of changes"
git push
```

If GitHub asks for a password when using HTTPS, GitHub no longer accepts the normal account password for Git authentication. A Personal Access Token (PAT) or SSH authentication can be used instead.


## Dataset

For the COMPAS dataset description, problem definition, and complete data dictionary, see:

```text
data/README.md
```

The Adult Income task and its expected workflow are documented in the Week 9 practical notebook:

```text
Classes/W9_Notebooks/09_beyond_compas.ipynb
```

The Adult training and prediction datasets are:

```text
data/adult_train.csv
data/adult_new.csv
```

## Project Status

**Current stage: Week 13 - Model Explainability**

The project has progressed from a simple baseline to a more comprehensive predictive pipeline incorporating:

* Data diagnostics and domain-based validity checks.

* Missing-value handling, missingness indicators and category standardisation.

* Duplicate removal and redundant-feature analysis.

* Leak-safe preprocessing and empirical encoder/scaler selection.

* Engineered juvenile-offence features for COMPAS.

* Multiple candidate models, including Logistic Regression, Decision Tree, Random Forest, AdaBoost, Naive Bayes, Gradient Boosting, HistGradientBoosting and XGBoost.

* A Dummy Classifier reference baseline.

* Stratified cross-validation and Optuna-based hyperparameter optimisation.

* Nested cross-validation for the explicitly evaluated tuning experiments.

* Out-of-fold classification and fairness evaluation.

* Dataset-specific configuration files and entry points.

* A shared modelling and evaluation workflow.

* Prediction generation for new unlabelled datasets.

* Timestamped experiment reports and separate scoreboards.

* Configurable numerical imputation strategies (Median, KNN, Iterative and Random Forest).

* Corrected paired statistical comparisons between imputation strategies.

* Saving fitted pipelines for later reuse.

* Prediction on new unlabelled datasets using the saved pipeline.

* Validation that all input rows are preserved during prediction.

* Configurable anomaly scoring using Isolation Forest and Local Outlier Factor.

* Leak-safe anomaly detection fitted separately within each training fold.

* Corrected paired statistical comparisons between anomaly detection configurations.

* Out-of-fold anomaly analysis comparing reoffending rates among the top 5% most unusual individuals.

* Global feature importance using permutation importance and SHAP.

* Individual prediction explanations using SHAP and LIME.

* LIME fidelity evaluation to assess the reliability of local explanations.

For COMPAS, the leading reported Week 7 models were AdaBoost and Gradient Boosting, with ROC-AUC values of approximately 0.727. In Week 8, XGBoost achieved nested-CV ROC-AUC values of 0.725 with feature selection and 0.726 without feature selection. The selector reduced the feature set from 12 to 3, and the corrected paired test found no statistically significant difference between the two configurations based on the rounded outer-fold scores (p = 0.7174).

In Week 9, the pipeline was extended to Adult Income using a separate configuration and entry point. The XGBoost model achieved ROC-AUC of 0.908, accuracy of 0.861 and class 1 F1-score of 0.671, meeting all three target scores. Predictions were generated and validated for all 2,000 observations in adult_new.csv.

The project now demonstrates that the same core pipeline can be reused across different datasets while keeping dataset-specific assumptions, preprocessing decisions, evaluation settings and outputs separate.

In Week 10, numerical imputation became configurable and four strategies were compared using cross-validation and corrected paired tests. Median was selected based on its slightly higher average ROC-AUC and lower computational complexity. The pipeline was also extended to save fitted models and generate predictions on new unlabelled data, preserving all 2,000 input observations in the Adult prediction experiment.

In Week 11, anomaly detection was evaluated on COMPAS using Isolation Forest and Local Outlier Factor. Neither method improved predictive performance over the configuration without anomaly detection. The no-anomaly configuration achieved the highest mean ROC-AUC (0.722647), with a statistically significant advantage over Isolation Forest (corrected paired test, p = 0.0069). However, Isolation Forest identified a top 5% group with a reoffending rate of 71.3%, compared with 43.7% among the remaining individuals. These findings suggest that anomaly detection can reveal potentially interesting subgroups without necessarily improving overall classification performance. The default COMPAS configuration therefore remains set to no anomaly detection.

In Week 13, SHAP and LIME were integrated into the COMPAS pipeline. Permutation importance and SHAP identified `priors_count`, `age` and `age_cat` as the three most important features, in the same order. Individual explanations were generated for one high-probability and one low-probability observation. Although SHAP and LIME showed partial agreement, LIME fidelity was low (R² = 0.2643 and 0.2355), limiting the reliability of its local explanations.