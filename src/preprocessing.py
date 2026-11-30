
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL_COLUMNS = [
    "GENDER", "RACE", "ETHNICITY", "MARITAL",
    "ENCOUNTERCLASS", "CONDITION", "MEDICATION",
    "PROCEDURE", "OBSERVATION"
]

NUMERICAL_COLUMNS = [
    "AGE", "TOTAL_CLAIM_COST", "VALUE_NUM"
]


def _read(path):
    return pd.read_csv(path, low_memory=False)


def _first_description(frame):
    if "DESCRIPTION" not in frame.columns:
        return "Unknown"
    values = frame["DESCRIPTION"].dropna().astype(str)
    return values.iloc[0] if not values.empty else "Unknown"


def _patient_first_description(df, output_name):
    if df.empty:
        return pd.DataFrame(columns=["PATIENT", output_name])

    rows = []
    for patient, group in df.groupby("PATIENT", sort=False):
        rows.append((patient, _first_description(group)))

    return pd.DataFrame(
        rows,
        columns=["PATIENT", output_name]
    )


def build_encounter_table(data_dir):
    data_dir = Path(data_dir)

    patients = _read(data_dir / "patients.csv")
    encounters = _read(data_dir / "encounters.csv")
    conditions = _read(data_dir / "conditions.csv")
    medications = _read(data_dir / "medications.csv")
    procedures = _read(data_dir / "procedures.csv")
    observations = _read(data_dir / "observations.csv")

    # Patient demographics
    p = patients.copy()
    p["BIRTHDATE"] = pd.to_datetime(
        p.get("BIRTHDATE"),
        errors="coerce"
    )

    p["AGE"] = (
        (pd.Timestamp.today() - p["BIRTHDATE"]).dt.days
        / 365.25
    ).clip(0, 110).fillna(0).round(1)

    p = p[
        [
            c for c in [
                "Id",
                "GENDER",
                "RACE",
                "ETHNICITY",
                "MARITAL",
                "AGE"
            ]
            if c in p.columns
        ]
    ].copy()

    # Encounters
    e = encounters.copy()

    e["TOTAL_CLAIM_COST"] = pd.to_numeric(
        e.get("TOTAL_CLAIM_COST", 0),
        errors="coerce"
    ).fillna(0)

    e = e[
        [
            c for c in [
                "PATIENT",
                "ENCOUNTERCLASS",
                "DESCRIPTION",
                "TOTAL_CLAIM_COST"
            ]
            if c in e.columns
        ]
    ].copy()

    # Clinical categorical tables
    cond = _patient_first_description(
        conditions,
        "CONDITION"
    )

    med = _patient_first_description(
        medications,
        "MEDICATION"
    )

    proc = _patient_first_description(
        procedures,
        "PROCEDURE"
    )

    # Observations
    obs = observations.copy()

    obs["VALUE_NUM"] = pd.to_numeric(
        obs.get("VALUE"),
        errors="coerce"
    )

    if "DESCRIPTION" not in obs.columns:
        obs["DESCRIPTION"] = "Unknown"

    obs["DESCRIPTION"] = (
        obs["DESCRIPTION"]
        .fillna("Unknown")
        .astype(str)
    )

    obs = obs.dropna(
        subset=["VALUE_NUM"]
    )

    if obs.empty:
        obs_summary = pd.DataFrame(
            columns=[
                "PATIENT",
                "OBSERVATION",
                "VALUE_NUM"
            ]
        )
    else:
        obs_summary = (
            obs.sort_values("PATIENT")
            .groupby(
                "PATIENT",
                sort=False
            )
            .agg(
                OBSERVATION=("DESCRIPTION", "first"),
                VALUE_NUM=("VALUE_NUM", "median")
            )
            .reset_index()
        )

    # Integrate tables
    out = e.merge(
        p,
        left_on="PATIENT",
        right_on="Id",
        how="left"
    )

    for table in [
        cond,
        med,
        proc,
        obs_summary
    ]:
        out = out.merge(
            table,
            on="PATIENT",
            how="left"
        )

    if "Id" in out.columns:
        out = out.drop(
            columns=["Id"]
        )

    # Categorical cleanup
    for c in CATEGORICAL_COLUMNS:
        if c not in out.columns:
            out[c] = "Unknown"

        out[c] = (
            out[c]
            .fillna("Unknown")
            .astype(str)
            .replace("", "Unknown")
        )

    # Numeric cleanup
    for c in NUMERICAL_COLUMNS:
        if c not in out.columns:
            out[c] = 0.0

    out["AGE"] = pd.to_numeric(
        out["AGE"],
        errors="coerce"
    ).fillna(0).clip(0, 110)

    out["TOTAL_CLAIM_COST"] = pd.to_numeric(
        out["TOTAL_CLAIM_COST"],
        errors="coerce"
    ).fillna(0).clip(lower=0)

    value_median = pd.to_numeric(
        out["VALUE_NUM"],
        errors="coerce"
    ).median()

    if pd.isna(value_median):
        value_median = 0.0

    out["VALUE_NUM"] = pd.to_numeric(
        out["VALUE_NUM"],
        errors="coerce"
    ).fillna(value_median)

    return out[
        CATEGORICAL_COLUMNS + NUMERICAL_COLUMNS
    ].copy()


class EHRPreprocessor:

    def __init__(self):
        self.cat_cols = list(
            CATEGORICAL_COLUMNS
        )

        self.num_cols = list(
            NUMERICAL_COLUMNS
        )

        try:
            self.encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        except TypeError:
            self.encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse=False
            )

        self.scaler = StandardScaler()

        self.category_sizes = []

    def fit_transform(self, df):

        X_cat = self.encoder.fit_transform(
            df[self.cat_cols]
        ).astype(np.float32)

        X_num = self.scaler.fit_transform(
            df[self.num_cols]
        ).astype(np.float32)

        self.category_sizes = [
            len(categories)
            for categories
            in self.encoder.categories_
        ]

        return np.hstack(
            [X_cat, X_num]
        ).astype(np.float32)

    @property
    def categorical_dim(self):
        return int(
            sum(self.category_sizes)
        )

    @property
    def numerical_dim(self):
        return len(self.num_cols)

    @property
    def output_dim(self):
        return (
            self.categorical_dim
            + self.numerical_dim
        )

    def inverse_generated(
        self,
        categorical_probabilities,
        numerical_values
    ):
        result = {}

        for col, probs, categories in zip(
            self.cat_cols,
            categorical_probabilities,
            self.encoder.categories_
        ):
            indices = np.argmax(
                probs,
                axis=1
            )

            result[col] = np.asarray(
                categories
            )[indices]

        numeric = self.scaler.inverse_transform(
            numerical_values
        )

        for i, col in enumerate(
            self.num_cols
        ):
            result[col] = numeric[:, i]

        result = pd.DataFrame(result)

        result["AGE"] = (
            pd.to_numeric(
                result["AGE"],
                errors="coerce"
            )
            .clip(0, 110)
            .round(1)
        )

        result["TOTAL_CLAIM_COST"] = (
            pd.to_numeric(
                result["TOTAL_CLAIM_COST"],
                errors="coerce"
            )
            .clip(lower=0)
            .round(2)
        )

        result["VALUE_NUM"] = pd.to_numeric(
            result["VALUE_NUM"],
            errors="coerce"
        )

        return result
