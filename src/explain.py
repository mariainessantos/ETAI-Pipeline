
"""
Explainability for the COMPAS classification pipeline.

Generates:
- Permutation feature importance on the original input features.
- Global SHAP feature importance and summary plots.
- Individual SHAP waterfall plots for high- and low-risk predictions.
- Individual LIME explanations and local surrogate fidelity scores.

All explanations use development data. The locked test set is not used.
"""

import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from lime.lime_tabular import LimeTabularExplainer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split


def _sample_development_data(X, y, max_samples, random_state):
    """Take a reproducible, stratified sample of development observations."""

    if max_samples is None or len(X) <= max_samples:
        return X.copy(), y.copy()

    X_sample, _, y_sample, _ = train_test_split(
        X,
        y,
        train_size=max_samples,
        random_state=random_state,
        stratify=y
    )

    return X_sample, y_sample


def _dense_array(X):
    """Convert sparse or dense transformed data into a NumPy array."""

    if hasattr(X, "toarray"):
        X = X.toarray()

    return np.asarray(X)


def _class_one_values(values):
    """Extract SHAP values for class 1 across SHAP output formats."""

    if isinstance(values, list):
        return np.asarray(values[1])

    values = np.asarray(values)

    if values.ndim == 3:
        return values[:, :, 1]

    return values


def _class_one_base_value(base_values):
    """Extract the class 1 expected value."""

    values = np.asarray(base_values)

    if values.ndim == 0:
        return float(values)

    return float(values.reshape(-1)[-1])


def _prepare_lime_data(X, random_state):
    """
    Encode original input features into a numeric matrix for LIME.

    Categorical values are represented by integer codes and decoded again
    before being passed to the fitted pipeline. Missing categorical values
    are restored as NaN so the pipeline's own imputer handles them.
    """

    X = X.copy()
    feature_names = list(X.columns)

    categorical_columns = [
        col for col in feature_names
        if not pd.api.types.is_numeric_dtype(X[col])
    ]

    categorical_indices = []
    categorical_names = {}
    category_maps = {}

    encoded = np.zeros((len(X), len(feature_names)), dtype=float)

    missing_category = "__MISSING__"

    for index, col in enumerate(feature_names):

        if col in categorical_columns:

            values = X[col].fillna(missing_category).astype(str)

            categories = sorted(values.unique().tolist())
            category_to_code = {
                category: code
                for code, category in enumerate(categories)
            }

            encoded[:, index] = values.map(category_to_code).to_numpy()

            categorical_indices.append(index)
            categorical_names[index] = categories
            category_maps[col] = categories

        else:

            values = pd.to_numeric(X[col], errors="coerce")

            median = values.median()

            if pd.isna(median):
                median = 0.0

            encoded[:, index] = values.fillna(median).to_numpy()

    def decode_lime_data(samples):
        """Convert LIME's perturbed numeric matrix back to model inputs."""

        samples = np.asarray(samples)

        if samples.ndim == 1:
            samples = samples.reshape(1, -1)

        decoded = {}

        for index, col in enumerate(feature_names):

            if col in category_maps:

                categories = category_maps[col]
                codes = np.rint(samples[:, index]).astype(int)
                codes = np.clip(codes, 0, len(categories) - 1)

                values = [
                    np.nan if categories[code] == missing_category
                    else categories[code]
                    for code in codes
                ]

                decoded[col] = values

            else:
                decoded[col] = samples[:, index].astype(float)

        return pd.DataFrame(decoded, columns=feature_names)

    return (
        encoded,
        feature_names,
        categorical_indices,
        categorical_names,
        decode_lime_data
    )


def run_explainability(
    pipeline,
    X_dev,
    y_dev,
    config,
    run_id,
    output_dir="results",
    id_column="id",
    extras_dev=None,
):
    """
    Generate global and individual explanations for a fitted pipeline.

    Parameters
    ----------
    pipeline:
        Fitted sklearn Pipeline.
    X_dev:
        Original development features, before preprocessing.
    y_dev:
        Development targets.
    config:
        Explainability section from config.yaml.
    run_id:
        Unique pipeline run identifier.
    output_dir:
        Main results directory.
    id_column:
        Original COMPAS identifier, stored separately from model features.
    """

    if not hasattr(pipeline.named_steps["model"], "get_booster"):
        raise TypeError(
            "SHAP implementation currently expects an XGBoost classifier."
        )

    random_state = config.get("random_state", 42)
    max_samples = config.get("max_samples", 1000)
    top_n = config.get("top_n", 15)

    lime_config = config.get("lime", {})
    lime_num_features = lime_config.get("num_features", 8)
    lime_num_samples = lime_config.get("num_samples", 5000)

    explain_dir = os.path.join(
        output_dir,
        f"explain_{run_id}"
    )

    os.makedirs(explain_dir, exist_ok=True)

    print("\nGenerating explainability results...")
    print(f"  Output directory: {explain_dir}")

    # ---------------------------------------------------------
    # SAMPLE DEVELOPMENT DATA
    # ---------------------------------------------------------

    X_sample, y_sample = _sample_development_data(
        X_dev,
        y_dev,
        max_samples,
        random_state
    )

    # ---------------------------------------------------------
    # 1. PERMUTATION IMPORTANCE
    # ---------------------------------------------------------

    print("  Calculating permutation importance...")

    permutation = permutation_importance(
        pipeline,
        X_sample,
        y_sample,
        scoring="roc_auc",
        n_repeats=5,
        random_state=random_state,
        n_jobs=1
    )

    permutation_df = pd.DataFrame({
        "feature": X_sample.columns,
        "importance_mean": permutation.importances_mean,
        "importance_std": permutation.importances_std
    }).sort_values(
        "importance_mean",
        ascending=False
    )

    permutation_df.to_csv(
        os.path.join(explain_dir, "permutation_importance.csv"),
        index=False
    )

    permutation_plot = permutation_df.head(top_n).sort_values(
        "importance_mean",
        ascending=True
    )

    plt.figure(figsize=(9, 7))

    plt.barh(
        permutation_plot["feature"],
        permutation_plot["importance_mean"],
        xerr=permutation_plot["importance_std"]
    )

    plt.xlabel("Decrease in ROC AUC after permutation")
    plt.title("Permutation Feature Importance")
    plt.tight_layout()

    plt.savefig(
        os.path.join(explain_dir, "permutation_importance.png"),
        dpi=200
    )
    plt.close()

    # ---------------------------------------------------------
    # 2. TRANSFORM DATA EXACTLY AS THE FITTED PIPELINE DOES
    # ---------------------------------------------------------

    print("  Preparing transformed features for SHAP...")

    transformed = pipeline.named_steps["prep"].transform(X_sample)

    feature_names = pipeline.named_steps[
        "prep"
    ].get_feature_names_out()

    if "anomaly" in pipeline.named_steps:

        anomaly_step = pipeline.named_steps["anomaly"]

        # Use transform(), not fit_transform(), because this must
        # reproduce the fitted pipeline's prediction-time behaviour.
        transformed = anomaly_step.transform(transformed)

        feature_names = anomaly_step.get_feature_names_out(
            feature_names
        )

    if "select" in pipeline.named_steps:

        selection_step = pipeline.named_steps["select"]

        transformed = selection_step.transform(transformed)

        feature_names = selection_step.get_feature_names_out(
            feature_names
        )

    transformed = _dense_array(transformed)

    feature_names = [str(name) for name in feature_names]

    transformed_df = pd.DataFrame(
        transformed,
        columns=feature_names,
        index=X_sample.index
    )

    model = pipeline.named_steps["model"]

    # ---------------------------------------------------------
    # 3. GLOBAL SHAP EXPLANATIONS
    # ---------------------------------------------------------

    print("  Calculating SHAP values...")

    background_size = min(100, len(transformed_df))

    background = transformed_df.sample(
        n=background_size,
        random_state=random_state
    )

    explainer = shap.TreeExplainer(
        model,
        data=background,
        feature_perturbation="interventional",
        model_output="raw"
    )

    raw_shap_values = explainer.shap_values(
        transformed_df,
        check_additivity=False
    )

    shap_values = _class_one_values(raw_shap_values)

    shap_importance = np.abs(shap_values).mean(axis=0)

    shap_df = pd.DataFrame({
        "feature": feature_names,
        "mean_absolute_shap": shap_importance
    }).sort_values(
        "mean_absolute_shap",
        ascending=False
    )

    shap_df.to_csv(
        os.path.join(explain_dir, "shap_importance.csv"),
        index=False
    )

    # SHAP global bar plot

    plt.figure()

    shap.summary_plot(
        shap_values,
        transformed_df,
        feature_names=feature_names,
        plot_type="bar",
        max_display=top_n,
        show=False
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(explain_dir, "shap_importance.png"),
        dpi=200,
        bbox_inches="tight"
    )
    plt.close()

    # SHAP beeswarm plot

    plt.figure()

    shap.summary_plot(
        shap_values,
        transformed_df,
        feature_names=feature_names,
        max_display=top_n,
        show=False
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(explain_dir, "shap_summary.png"),
        dpi=200,
        bbox_inches="tight"
    )
    plt.close()

    # ---------------------------------------------------------
    # 4. SELECT HIGH- AND LOW-PROBABILITY INDIVIDUALS
    # ---------------------------------------------------------

    print("  Selecting individual cases...")

    probabilities = pipeline.predict_proba(X_dev)[:, 1]

    high_position = int(np.argmax(probabilities))
    low_position = int(np.argmin(probabilities))

    individuals = {
        "high": high_position,
        "low": low_position
    }

    # ---------------------------------------------------------
    # 5. INDIVIDUAL SHAP AND LIME EXPLANATIONS
    # ---------------------------------------------------------

    print("  Preparing LIME explanations...")

    (
        lime_training_data,
        lime_feature_names,
        categorical_indices,
        categorical_names,
        decode_lime_data
    ) = _prepare_lime_data(X_dev, random_state)

    lime_explainer = LimeTabularExplainer(
        training_data=lime_training_data,
        feature_names=lime_feature_names,
        categorical_features=categorical_indices,
        categorical_names=categorical_names,
        class_names=["No recidivism", "Recidivism"],
        mode="classification",
        discretize_continuous=True,
        random_state=random_state
    )

    def lime_predict_proba(samples):
        original_features = decode_lime_data(samples)
        return pipeline.predict_proba(original_features)

    base_value = _class_one_base_value(explainer.expected_value)

    individual_records = []
    lime_records = []

    for label, position in individuals.items():

        original_row = X_dev.iloc[[position]]

        person_id = None

        if (
            extras_dev is not None
            and id_column
            and id_column in extras_dev.columns
        ):
            person_id = extras_dev.iloc[position][id_column]

        # Obtain the actual prediction for this individual.
        probability = float(probabilities[position])

        # Get the matching transformed representation.
        transformed_row = pipeline.named_steps["prep"].transform(
            original_row
        )

        if "anomaly" in pipeline.named_steps:
            transformed_row = pipeline.named_steps[
                "anomaly"
            ].transform(transformed_row)

        if "select" in pipeline.named_steps:
            transformed_row = pipeline.named_steps[
                "select"
            ].transform(transformed_row)

        transformed_row = _dense_array(transformed_row)[0]

        # Find the matching SHAP row in the sampled dataset.
        # If the individual is not in the sample, calculate it separately.
        if original_row.index[0] in X_sample.index:
            sample_position = X_sample.index.get_loc(original_row.index[0])
            individual_shap = shap_values[sample_position]
        else:
            individual_shap_raw = explainer.shap_values(
                transformed_row.reshape(1, -1),
                check_additivity=False
            )
            individual_shap = _class_one_values(
                individual_shap_raw
            )[0]

        shap_explanation = shap.Explanation(
            values=individual_shap,
            base_values=base_value,
            data=transformed_row,
            feature_names=feature_names
        )

        plt.figure()

        shap.plots.waterfall(
            shap_explanation,
            max_display=top_n,
            show=False
        )

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                explain_dir,
                f"shap_{label}.png"
            ),
            dpi=200,
            bbox_inches="tight"
        )
        plt.close()

        # LIME explanation of the same individual.
        lime_row = lime_training_data[position]

        lime_explanation = lime_explainer.explain_instance(
            data_row=lime_row,
            predict_fn=lime_predict_proba,
            labels=(1,),
            num_features=min(
                lime_num_features,
                len(lime_feature_names)
            ),
            num_samples=lime_num_samples
        )

        lime_score = float(lime_explanation.score)

        lime_weights = lime_explanation.as_list(label=1)

        lime_records.append({
            "case": label,
            "lime_fidelity_r2": lime_score,
            "explanation": str(lime_weights)
        })

        lime_figure = lime_explanation.as_pyplot_figure(label=1)

        lime_figure.tight_layout()

        lime_figure.savefig(
            os.path.join(
                explain_dir,
                f"lime_{label}.png"
            ),
            dpi=200,
            bbox_inches="tight"
        )

        plt.close(lime_figure)

        individual_record = {
            "case": label,
            "compas_id": person_id,
            "development_position": position,
            "predicted_probability": probability,
            "shap_base_value": base_value
        }

        for feature, contribution in zip(feature_names, individual_shap):
            individual_record[f"shap_{feature}"] = float(contribution)

        individual_records.append(individual_record)

        print(
            f"    {label.capitalize()} probability: "
            f"{probability:.3f} | "
            f"LIME fidelity R²: {lime_score:.3f}"
        )

    # ---------------------------------------------------------
    # 6. SAVE INDIVIDUAL RESULTS
    # ---------------------------------------------------------

    individuals_df = pd.DataFrame(individual_records)

    lime_df = pd.DataFrame(lime_records)

    individuals_df.to_csv(
        os.path.join(explain_dir, "individual_predictions.csv"),
        index=False
    )

    lime_df.to_csv(
        os.path.join(explain_dir, "lime_fidelity.csv"),
        index=False
    )

    # ---------------------------------------------------------
    # 7. SAVE SUMMARY
    # ---------------------------------------------------------

    summary_path = os.path.join(
        explain_dir,
        "explainability_summary.txt"
    )

    with open(summary_path, "w", encoding="utf-8") as file:

        file.write("COMPAS EXPLAINABILITY SUMMARY\n")
        file.write("=" * 40 + "\n\n")

        file.write(
            "All explanations use development data. "
            "The locked test set was not used.\n\n"
        )

        file.write("TOP PERMUTATION FEATURES\n")

        for _, row in permutation_df.head(3).iterrows():
            file.write(
                f"- {row['feature']}: "
                f"{row['importance_mean']:.6f}\n"
            )

        file.write("\nTOP SHAP FEATURES\n")

        for _, row in shap_df.head(3).iterrows():
            file.write(
                f"- {row['feature']}: "
                f"{row['mean_absolute_shap']:.6f}\n"
            )

        file.write("\nINDIVIDUAL EXPLANATIONS\n")

        for _, row in individuals_df.iterrows():

            file.write(
                f"\n{row['case'].upper()} probability: "
                f"{row['predicted_probability']:.4f}\n"
            )

        file.write("\nLIME FIDELITY\n")

        for _, row in lime_df.iterrows():

            file.write(
                f"- {row['case']}: "
                f"R² = {row['lime_fidelity_r2']:.4f}\n"
            )

            file.write(
                f"  Explanation: {row['explanation']}\n"
            )

    print("\nExplainability completed.")
    print(f"  Results saved to: {explain_dir}")

    return explain_dir
