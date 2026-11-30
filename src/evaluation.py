
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance


def numeric_similarity(
    real,
    synthetic,
    columns
):
    rows = []

    for col in columns:

        real_values = pd.to_numeric(
            real[col],
            errors="coerce"
        ).dropna()

        synthetic_values = pd.to_numeric(
            synthetic[col],
            errors="coerce"
        ).dropna()

        if len(real_values) and len(synthetic_values):

            rows.append({

                "feature":
                    col,

                "wasserstein_distance":
                    float(
                        wasserstein_distance(
                            real_values,
                            synthetic_values
                        )
                    ),

                "real_mean":
                    float(
                        real_values.mean()
                    ),

                "synthetic_mean":
                    float(
                        synthetic_values.mean()
                    ),

                "real_std":
                    float(
                        real_values.std()
                    ),

                "synthetic_std":
                    float(
                        synthetic_values.std()
                    )
            })

    return pd.DataFrame(rows)


def categorical_similarity(
    real,
    synthetic,
    columns
):
    rows = []

    for col in columns:

        real_distribution = (
            real[col]
            .astype(str)
            .value_counts(
                normalize=True
            )
        )

        synthetic_distribution = (
            synthetic[col]
            .astype(str)
            .value_counts(
                normalize=True
            )
        )

        categories = (
            set(real_distribution.index)
            |
            set(synthetic_distribution.index)
        )

        tv_distance = 0.5 * sum(
            abs(
                real_distribution.get(
                    category,
                    0.0
                )
                -
                synthetic_distribution.get(
                    category,
                    0.0
                )
            )
            for category in categories
        )

        rows.append({

            "feature":
                col,

            "total_variation_distance":
                float(tv_distance)
        })

    return pd.DataFrame(rows)


def correlation_difference(
    real,
    synthetic,
    columns
):

    if len(columns) < 2:
        return 0.0

    real_corr = (
        real[columns]
        .apply(
            pd.to_numeric,
            errors="coerce"
        )
        .corr()
        .fillna(0)
    )

    synthetic_corr = (
        synthetic[columns]
        .apply(
            pd.to_numeric,
            errors="coerce"
        )
        .corr()
        .fillna(0)
    )

    return float(
        np.mean(
            np.abs(
                real_corr.values
                -
                synthetic_corr.values
            )
        )
    )
