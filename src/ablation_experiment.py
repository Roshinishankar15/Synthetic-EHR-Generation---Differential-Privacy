import numpy as np
import pandas as pd
import torch

from preprocessing import (
    build_encounter_table,
    EHRPreprocessor,
    CATEGORICAL_COLUMNS,
    NUMERICAL_COLUMNS,
)

from k_anonymity import EHRKAnonymizer
from dp_gan import DPGAN

from evaluation import (
    numeric_similarity,
    categorical_similarity,
    correlation_difference,
)


# ============================================================
# SETTINGS
# ============================================================

DATASET_FOLDER = "."

K_VALUE = 5
AGE_BIN_WIDTH = 5

EPOCHS = 5
BATCH_SIZE = 64

TARGET_EPSILON = 5.0
DELTA = 1e-5

LAMBDA_CAT = 5.0
LAMBDA_NUM = 1.0

SYNTHETIC_RECORDS = 500

# Actual diagnoses present in the dataset
DIAGNOSIS_WEIGHTS = {
    "Cardiac Arrest": 3.0,
    "Miscarriage in first trimester": 4.0,
}


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# TRAIN ONE ABLATION MODEL
# ============================================================

def run_experiment(
    name,
    real_data,
    use_k,
    use_dp,
    use_utility,
    use_diagnosis_weighting,
    seed,
):

    print("\n" + "=" * 70)
    print(f"RUNNING: {name}")
    print("=" * 70)

    set_seed(seed)

    # --------------------------------------------------------
    # 1. k-ANONYMITY
    # --------------------------------------------------------

    if use_k:

        print("\nApplying k-anonymity...")

        anonymizer = EHRKAnonymizer(
            k=K_VALUE,
            quasi_identifiers=[
                "AGE",
                "GENDER",
                "RACE",
                "ETHNICITY",
                "MARITAL",
            ],
            sensitive_attribute="CONDITION",
            age_bin_width=AGE_BIN_WIDTH,
            auto_generalize=True,
        )

        train_df, k_report = anonymizer.fit_transform(real_data)

        achieved_k = k_report.achieved_k
        retention = k_report.retention_percent

        print(f"Achieved k: {achieved_k}")
        print(f"AGE bin width: {k_report.age_bin_width}")
        print(f"Retention: {retention:.2f}%")

    else:

        print("\nSkipping k-anonymity.")

        train_df = real_data.copy()

        achieved_k = None
        retention = 100.0


    # --------------------------------------------------------
    # 2. PREPROCESSING
    # --------------------------------------------------------

    print("\nPreprocessing data...")

    prep = EHRPreprocessor()

    X = prep.fit_transform(train_df)

    print(f"Categorical dimensions: {prep.categorical_dim}")
    print(f"Numerical dimensions: {prep.numerical_dim}")


    # --------------------------------------------------------
    # 3. DIAGNOSIS WEIGHTS
    # --------------------------------------------------------

    condition_weights = None
    condition_head_index = None

    if use_diagnosis_weighting:

        print("\nUsing diagnosis priority weighting.")

        if "CONDITION" in prep.cat_cols:

            condition_head_index = prep.cat_cols.index(
                "CONDITION"
            )

            categories = list(
                prep.encoder.categories_[condition_head_index]
            )

            condition_weights = [
                float(
                    DIAGNOSIS_WEIGHTS.get(
                        str(category),
                        1.0
                    )
                )
                for category in categories
            ]

            print("Priority diagnoses:")

            for diagnosis, weight in DIAGNOSIS_WEIGHTS.items():
                print(
                    f"  {diagnosis}: weight={weight}"
                )

    else:

        print("\nDiagnosis weighting disabled.")


    # --------------------------------------------------------
    # 4. UTILITY LOSS
    # --------------------------------------------------------

    if use_utility:

        lambda_cat = LAMBDA_CAT
        lambda_num = LAMBDA_NUM

        print("\nUtility loss enabled.")

    else:

        lambda_cat = 0.0
        lambda_num = 0.0

        print("\nUtility loss disabled.")


    # --------------------------------------------------------
    # 5. CREATE MODEL
    # --------------------------------------------------------

    model = DPGAN(
        category_sizes=prep.category_sizes,
        numerical_dim=prep.numerical_dim,
        lambda_cat=lambda_cat,
        lambda_num=lambda_num,
        condition_weights=condition_weights,
        condition_head_index=condition_head_index,
    )


    # --------------------------------------------------------
    # 6. TRAIN
    # --------------------------------------------------------

    print("\nTraining model...")

    def callback(
        epoch,
        total_epochs,
        d_loss,
        g_loss,
        cat_loss,
        num_loss,
    ):

        print(
            f"Epoch {epoch}/{total_epochs} | "
            f"D={d_loss:.4f} | "
            f"G={g_loss:.4f} | "
            f"Cat={cat_loss:.6f} | "
            f"Num={num_loss:.6f}"
        )


    epsilon = model.fit(
        X,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        target_epsilon=TARGET_EPSILON,
        delta=DELTA,
        progress_callback=callback,
        use_dp=use_dp,
    )


    # --------------------------------------------------------
    # 7. GENERATE SYNTHETIC DATA
    # --------------------------------------------------------

    print("\nGenerating synthetic records...")

    cat_probs, num_values = model.sample_components(
        SYNTHETIC_RECORDS
    )

    synthetic = prep.inverse_generated(
        cat_probs,
        num_values
    )


    # --------------------------------------------------------
    # 8. EVALUATION
    # --------------------------------------------------------

    numerical_columns = [
        c
        for c in NUMERICAL_COLUMNS
        if c in real_data.columns
        and c in synthetic.columns
    ]

    categorical_columns = [
        c
        for c in CATEGORICAL_COLUMNS
        if c in real_data.columns
        and c in synthetic.columns
    ]


    numeric_report = numeric_similarity(
        real_data,
        synthetic,
        numerical_columns
    )

    categorical_report = categorical_similarity(
        real_data,
        synthetic,
        categorical_columns
    )

    correlation = correlation_difference(
        real_data,
        synthetic,
        numerical_columns
    )


    # --------------------------------------------------------
    # 9. SUMMARY METRICS
    # --------------------------------------------------------

    mean_wasserstein = (
        numeric_report["wasserstein_distance"]
        .mean()
    )

    mean_tvd = (
        categorical_report["total_variation_distance"]
        .mean()
    )


    result = {

        "Experiment": name,

        "k_Anonymity": use_k,

        "DP_SGD": use_dp,

        "Utility_Loss": use_utility,

        "Diagnosis_Weighting": use_diagnosis_weighting,

        "Achieved_k": achieved_k,

        "Retention_%": retention,

        "Achieved_Epsilon": (
            epsilon
            if use_dp
            else None
        ),

        "Mean_Wasserstein": mean_wasserstein,

        "Mean_TVD": mean_tvd,

        "Correlation_Difference": correlation,

    }


    print("\nRESULT")

    print(
        f"Mean Wasserstein: "
        f"{mean_wasserstein:.4f}"
    )

    print(
        f"Mean TVD: "
        f"{mean_tvd:.4f}"
    )

    print(
        f"Correlation difference: "
        f"{correlation:.4f}"
    )

    if use_dp:

        print(
            f"Achieved epsilon: "
            f"{epsilon:.4f}"
        )

    else:

        print(
            "Achieved epsilon: N/A"
        )


    return result


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("SYNTHETIC EHR ABLATION STUDY")
    print("=" * 70)

    print("\nLoading Synthea data...")

    real_data = build_encounter_table(
        DATASET_FOLDER
    )

    print(
        f"Original records: "
        f"{len(real_data):,}"
    )


    experiments = [

        (
            "A - Baseline GAN",
            False,
            False,
            False,
            False,
        ),

        (
            "B - GAN + k-Anonymity",
            True,
            False,
            False,
            False,
        ),

        (
            "C - GAN + DP-SGD",
            False,
            True,
            False,
            False,
        ),

        (
            "D - DP-GAN + Utility Loss",
            False,
            True,
            True,
            False,
        ),

        (
            "E - Proposed Model",
            True,
            True,
            True,
            True,
        ),

    ]


    all_results = []


    for i, (
        name,
        use_k,
        use_dp,
        use_utility,
        use_weighting,
    ) in enumerate(experiments):

        result = run_experiment(

            name=name,

            real_data=real_data,

            use_k=use_k,

            use_dp=use_dp,

            use_utility=use_utility,

            use_diagnosis_weighting=use_weighting,

            seed=100 + i,

        )

        all_results.append(result)


    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    results_df = pd.DataFrame(
        all_results
    )

    results_df.to_csv(
        "ablation_results.csv",
        index=False
    )


    print("\n" + "=" * 70)
    print("ABLATION STUDY COMPLETE")
    print("=" * 70)

    print(
        results_df.to_string(
            index=False
        )
    )

    print(
        "\nSaved as:"
        "\n  ablation_results.csv"
    )


if __name__ == "__main__":
    main()