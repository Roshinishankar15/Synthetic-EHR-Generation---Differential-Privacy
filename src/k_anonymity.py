from dataclasses import dataclass, asdict
from typing import List, Dict, Tuple
import pandas as pd
import numpy as np


@dataclass
class KAnonymityReport:
    requested_k: int
    achieved_k: int
    age_bin_width: int
    quasi_identifiers: List[str]
    rows_before: int
    rows_after: int
    rows_suppressed: int
    retention_percent: float

    def to_dict(self) -> Dict:
        return asdict(self)


class EHRKAnonymizer:
    """
    Practical k-anonymity preprocessing for the integrated EHR table.

    Quasi-identifiers are demographic attributes. AGE is generalized into
    intervals and represented by the interval midpoint for model training.
    Equivalence classes with fewer than k records are suppressed.

    This is a k-anonymity preprocessing layer; it is not a substitute for
    the DP-SGD privacy mechanism used during GAN training.
    """

    DEFAULT_QI = [
        "AGE", "GENDER", "RACE", "ETHNICITY", "MARITAL"
    ]

    DEFAULT_AGE_WIDTHS = [1, 2, 5, 10, 20, 30, 40, 50]

    def __init__(
        self,
        k: int = 5,
        quasi_identifiers: List[str] | None = None,
        sensitive_attribute: str = "CONDITION",
        age_bin_width: int = 5,
        auto_generalize: bool = True,
    ):
        if k < 2:
            raise ValueError("k must be at least 2.")
        if age_bin_width < 1:
            raise ValueError("age_bin_width must be at least 1.")

        self.k = int(k)
        self.quasi_identifiers = list(quasi_identifiers or self.DEFAULT_QI)
        self.sensitive_attribute = sensitive_attribute
        self.age_bin_width = int(age_bin_width)
        self.auto_generalize = bool(auto_generalize)
        self.report: KAnonymityReport | None = None

    @staticmethod
    def _age_midpoint(series: pd.Series, width: int) -> pd.Series:
        age = pd.to_numeric(series, errors="coerce").fillna(0).clip(0, 110)
        lower = np.floor(age / width) * width
        upper = np.minimum(lower + width - 1, 110)
        return ((lower + upper) / 2.0).round(1)

    def _group_counts(self, df: pd.DataFrame) -> pd.Series:
        return df.groupby(self.quasi_identifiers, dropna=False, sort=False).size()

    def _prepare(self, df: pd.DataFrame, width: int) -> pd.DataFrame:
        out = df.copy()
        out["AGE"] = self._age_midpoint(out["AGE"], width)
        for col in self.quasi_identifiers:
            if col == "AGE":
                continue
            out[col] = out[col].fillna("Unknown").astype(str)
        return out

    def fit_transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, KAnonymityReport]:
        missing = [c for c in self.quasi_identifiers if c not in df.columns]
        if missing:
            raise ValueError(f"Missing quasi-identifier columns: {missing}")

        original = df.copy()
        rows_before = len(original)

        widths = [self.age_bin_width]
        if self.auto_generalize:
            widths = []
            for w in [self.age_bin_width] + self.DEFAULT_AGE_WIDTHS:
                if w not in widths:
                    widths.append(w)

        selected = None
        selected_width = widths[-1]

        for width in widths:
            candidate = self._prepare(original, width)
            counts = self._group_counts(candidate)
            if len(counts) == 0:
                selected = candidate
                selected_width = width
                break
            if int(counts.min()) >= self.k:
                selected = candidate
                selected_width = width
                break
            selected = candidate
            selected_width = width

        # Suppress only the remaining equivalence classes below k.
        counts = self._group_counts(selected)
        keep_mask = selected[self.quasi_identifiers].merge(
            counts.rename("_count").reset_index(),
            on=self.quasi_identifiers,
            how="left",
        )["_count"].to_numpy() >= self.k

        anonymized = selected.loc[keep_mask].reset_index(drop=True)
        rows_after = len(anonymized)
        suppressed = rows_before - rows_after

        if rows_after:
            achieved_k = int(self._group_counts(anonymized).min())
        else:
            achieved_k = 0

        retention = (rows_after / rows_before * 100.0) if rows_before else 0.0

        self.age_bin_width = int(selected_width)
        self.report = KAnonymityReport(
            requested_k=self.k,
            achieved_k=achieved_k,
            age_bin_width=self.age_bin_width,
            quasi_identifiers=list(self.quasi_identifiers),
            rows_before=rows_before,
            rows_after=rows_after,
            rows_suppressed=suppressed,
            retention_percent=retention,
        )

        if rows_after < self.k:
            raise ValueError(
                f"k={self.k} cannot be satisfied with the available data. "
                "Reduce k or use a larger dataset."
            )

        return anonymized, self.report

    def check(self, df: pd.DataFrame) -> KAnonymityReport:
        """Check k-anonymity of an already generalized/released dataframe."""
        missing = [c for c in self.quasi_identifiers if c not in df.columns]
        if missing:
            raise ValueError(f"Missing quasi-identifier columns: {missing}")

        checked = self._prepare(df, self.age_bin_width)
        counts = self._group_counts(checked)
        achieved = int(counts.min()) if len(counts) else 0
        rows = len(checked)
        below = int((counts < self.k).sum()) if len(counts) else 0
        suppressed = int(counts[counts < self.k].sum()) if len(counts) else 0
        return KAnonymityReport(
            requested_k=self.k,
            achieved_k=achieved,
            age_bin_width=self.age_bin_width,
            quasi_identifiers=list(self.quasi_identifiers),
            rows_before=rows,
            rows_after=rows - suppressed,
            rows_suppressed=suppressed,
            retention_percent=((rows - suppressed) / rows * 100.0) if rows else 0.0,
        )
