import sys
from pathlib import Path

import pandas as pd
import streamlit as st

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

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

MODEL_DIR = ROOT / "saved_model"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "dp_gan_k5_disease_weighted_model.pkl"

REQUIRED_FILES = [
    "patients.csv",
    "encounters.csv",
    "conditions.csv",
    "medications.csv",
    "procedures.csv",
    "observations.csv",
]

DEFAULT_QI = ["AGE", "GENDER", "RACE", "ETHNICITY", "MARITAL"]
SENSITIVE_ATTRIBUTE = "CONDITION"

st.set_page_config(
    page_title="Synthetic EHR with k-Anonymity + Differential Privacy",
    page_icon="🔐",
    layout="wide",
)

st.title("🔐 Synthetic EHR Generation with k-Anonymity + Differential Privacy")
st.markdown(
    """
    **Final privacy-aware pipeline**

    `Synthea → EHR Integration → k-Anonymity → Mixed-Type Preprocessing → DP-GAN/DP-SGD → Synthetic EHR → Utility Evaluation`

    The k-anonymity layer is applied to the integrated training data before model training. 
    The discriminator is then trained with Opacus DP-SGD.
    """
)

if "real_data" not in st.session_state:
    st.session_state.real_data = None
if "anonymized_data" not in st.session_state:
    st.session_state.anonymized_data = None
if "k_report" not in st.session_state:
    st.session_state.k_report = None
if "cardinality" not in st.session_state:
    st.session_state.cardinality = None
if "model" not in st.session_state:
    st.session_state.model = None
if "preprocessor" not in st.session_state:
    st.session_state.preprocessor = None
if "model_loaded" not in st.session_state:
    st.session_state.model_loaded = False
if "achieved_epsilon" not in st.session_state:
    st.session_state.achieved_epsilon = None
if "delta" not in st.session_state:
    st.session_state.delta = None
if "training_info" not in st.session_state:
    st.session_state.training_info = None
if "synthetic_data" not in st.session_state:
    st.session_state.synthetic_data = None
if "numerical_report" not in st.session_state:
    st.session_state.numerical_report = None
if "categorical_report" not in st.session_state:
    st.session_state.categorical_report = None
if "correlation_difference" not in st.session_state:
    st.session_state.correlation_difference = None
if "disease_weights" not in st.session_state:
    st.session_state.disease_weights = {}


def validate_folder(folder: Path):
    if not folder.exists() or not folder.is_dir():
        return ["<dataset folder not found>"]
    return [f for f in REQUIRED_FILES if not (folder / f).exists()]


def load_model_into_session():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Saved model not found: {MODEL_PATH}")
    model, prep, bundle = DPGAN.load_bundle(MODEL_PATH)
    st.session_state.model = model
    st.session_state.preprocessor = prep
    st.session_state.model_loaded = True
    st.session_state.achieved_epsilon = bundle.get("epsilon")
    st.session_state.delta = bundle.get("delta")
    st.session_state.training_info = bundle.get("metadata", {})
    return bundle


def build_condition_weights(preprocessor, priority_map):
    """Create a class-weight vector aligned with the CONDITION encoder."""
    if "CONDITION" not in preprocessor.cat_cols:
        return None, None

    condition_index = preprocessor.cat_cols.index("CONDITION")
    categories = list(preprocessor.encoder.categories_[condition_index])
    weights = [float(priority_map.get(str(category), 1.0)) for category in categories]
    return weights, condition_index


# ============================================================
# 1. DATASET
# ============================================================
st.header("1. Synthea Dataset")
st.info(
    "Enter the folder containing patients.csv, encounters.csv, conditions.csv, "
    "medications.csv, procedures.csv and observations.csv."
)

data_dir = st.text_input("Dataset Folder", value=str(ROOT))
folder = Path(data_dir).expanduser()
missing = validate_folder(folder)

if missing:
    st.warning("Missing required files: " + ", ".join(missing))
else:
    st.success(f"✓ Dataset ready: {len(list(folder.glob('*.csv')))} CSV files detected.")

analyze = st.button("🔍 Analyze Dataset", use_container_width=True)
if analyze:
    if missing:
        st.error("Please select a valid Synthea folder first.")
    else:
        try:
            with st.spinner("Integrating Synthea tables..."):
                real = build_encounter_table(folder)
            st.session_state.real_data = real
            rows = []
            for col in CATEGORICAL_COLUMNS:
                vc = real[col].value_counts()
                rows.append({
                    "Feature": col,
                    "Unique Values": int(real[col].nunique()),
                    "Most Common Value": str(vc.index[0]) if len(vc) else "Unknown",
                    "Most Common Count": int(vc.iloc[0]) if len(vc) else 0,
                })
            st.session_state.cardinality = pd.DataFrame(rows)
            st.success(f"✓ Integrated {len(real):,} records.")
        except Exception as exc:
            st.error("Dataset analysis failed.")
            st.exception(exc)

if st.session_state.cardinality is not None:
    st.subheader("📊 Categorical Feature Cardinality")
    st.dataframe(st.session_state.cardinality, use_container_width=True, hide_index=True)

st.divider()

# ============================================================
# 2. K-ANONYMITY SETTINGS
# ============================================================
st.header("2. k-Anonymity Privacy Layer")
st.write(
    "This layer protects the selected quasi-identifiers before GAN training. "
    "AGE is generalized into age intervals; small equivalence classes are suppressed."
)

c1, c2, c3 = st.columns(3)
with c1:
    k_value = st.selectbox("k value", [3, 5, 10, 15, 20], index=1)
with c2:
    age_width = st.selectbox("Initial AGE interval (years)", [1, 2, 5, 10, 20, 30], index=2)
with c3:
    st.metric("Sensitive attribute", SENSITIVE_ATTRIBUTE)

st.caption(
    "Quasi-identifiers: AGE, GENDER, RACE, ETHNICITY and MARITAL. "
    "CONDITION is treated as the sensitive attribute and is not used to form equivalence classes."
)

if st.button("🔐 Apply k-Anonymity to Training Data", use_container_width=True):
    if missing:
        st.error("Please select a valid Synthea folder first.")
    else:
        try:
            with st.spinner(f"Applying k={k_value} anonymity..."):
                real = build_encounter_table(folder)
                anonymizer = EHRKAnonymizer(
                    k=int(k_value),
                    quasi_identifiers=DEFAULT_QI,
                    sensitive_attribute=SENSITIVE_ATTRIBUTE,
                    age_bin_width=int(age_width),
                    auto_generalize=True,
                )
                anon, report = anonymizer.fit_transform(real)
            st.session_state.real_data = real
            st.session_state.anonymized_data = anon
            st.session_state.k_report = report
            st.success(
                f"✓ k-anonymity applied. Achieved k={report.achieved_k}; "
                f"retained {report.retention_percent:.2f}% of rows."
            )
        except Exception as exc:
            st.error("k-anonymity preprocessing failed.")
            st.exception(exc)

if st.session_state.k_report is not None:
    rep = st.session_state.k_report
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Requested k", rep.requested_k)
    m2.metric("Achieved k", rep.achieved_k)
    m3.metric("AGE bin width", f"{rep.age_bin_width} years")
    m4.metric("Retention", f"{rep.retention_percent:.2f}%")

    st.dataframe(pd.DataFrame([rep.to_dict()]), use_container_width=True, hide_index=True)

    if st.session_state.anonymized_data is not None:
        st.download_button(
            "⬇️ Download k-Anonymized Training Data",
            st.session_state.anonymized_data.to_csv(index=False).encode("utf-8"),
            "k_anonymized_training_data.csv",
            "text/csv",
            on_click="ignore",
        )

st.divider()

# ============================================================
# 3. DISEASE / DIAGNOSIS PRIORITY WEIGHTING
# ============================================================
st.header("3. Disease / Diagnosis Priority Weighting")
st.write(
    "Assign a different priority weight to each diagnosis. Only diagnoses that "
    "actually exist in the current Synthea dataset are offered. A higher weight "
    "makes a mismatch for that diagnosis contribute more strongly to the generator utility loss."
)

weight_enabled = st.checkbox(
    "Enable diagnosis priority weighting",
    value=True,
    help="Weights affect only the generator utility objective; they do not modify patient records or DP-SGD accounting."
)

if st.session_state.real_data is not None:
    condition_series = st.session_state.real_data["CONDITION"].astype(str)
    condition_options = sorted(condition_series.unique().tolist())
    condition_counts = condition_series.value_counts()
else:
    condition_options = []
    condition_counts = pd.Series(dtype=int)

if weight_enabled and condition_options:
    st.success(
        f"✓ {len(condition_options)} diagnoses found in your dataset. "
        "You can assign a separate weight to each selected diagnosis."
    )

    # Select only conditions that are present in the actual dataset.
    priority_conditions = st.multiselect(
        "Select priority diagnoses",
        options=condition_options,
        default=[],
        help="Every option comes directly from the CONDITION column of the analyzed dataset."
    )

    disease_weights_ui = {c: 1.0 for c in condition_options}

    if priority_conditions:
        st.markdown("**Set individual priority weights:**")
        rows = []
        weight_cols = st.columns(2)
        for i, disease in enumerate(priority_conditions):
            with weight_cols[i % 2]:
                default_weight = float(st.session_state.disease_weights.get(disease, 2.0))
                weight = st.number_input(
                    f"{disease}",
                    min_value=1.0,
                    max_value=5.0,
                    value=min(max(default_weight, 1.0), 5.0),
                    step=0.5,
                    key=f"disease_weight_{disease}",
                    help="1.0 = normal importance; larger values give this diagnosis greater utility priority."
                )
                disease_weights_ui[disease] = float(weight)
                rows.append({
                    "Priority Diagnosis": disease,
                    "Dataset Count": int(condition_counts.get(disease, 0)),
                    "Priority Weight": float(weight),
                })

        preview = pd.DataFrame(rows)
        st.dataframe(preview, use_container_width=True, hide_index=True)
        st.session_state.disease_weights = disease_weights_ui

        # Defensive validation: selected diagnoses must exist in the current dataset.
        invalid = [d for d in priority_conditions if d not in condition_options]
        if invalid:
            st.error("Invalid diagnosis selection detected: " + ", ".join(invalid))
            st.session_state.disease_weights = {c: 1.0 for c in condition_options}

        st.caption(
            "Example: Diabetes = 3.0, Hypertension = 2.0, Asthma = 1.5. "
            "The weighting changes learning importance; it does not artificially increase disease prevalence."
        )
    else:
        st.session_state.disease_weights = {c: 1.0 for c in condition_options}
        st.info("Select one or more diagnoses to assign individual priorities. All unselected diagnoses remain at weight 1.0.")
elif weight_enabled and not condition_options:
    st.info("Analyze or apply k-anonymity to the dataset first to select diagnosis priorities.")
else:
    st.session_state.disease_weights = {}
    st.caption("Diagnosis weighting is disabled; all diagnoses have equal utility weight.")

st.divider()

# ============================================================
 # 4. TRAINING SETTINGS
# ============================================================
st.header("4. DP-GAN Training Settings")
c1, c2, c3 = st.columns(3)
with c1:
    epsilon = st.slider("Target Privacy Budget (ε)", 0.5, 20.0, 5.0, 0.5)
with c2:
    epochs = st.slider("Training Epochs", 1, 100, 5, 1)
with c3:
    batch_size = st.selectbox("Batch Size", [32, 64, 128, 256], index=1)

delta = st.number_input("Delta (δ)", 1e-7, 1e-3, 1e-5, format="%.1e")
lambda_cat = st.slider("Categorical Utility Weight (λcat)", 0.5, 10.0, 5.0, 0.5)
lambda_num = st.slider("Numerical Utility Weight (λnum)", 0.1, 5.0, 1.0, 0.1)

st.caption(
    "Starting values: ε=5 and δ=1e-5. λcat=5 is emphasized because the earlier baseline showed weaker categorical utility; "
    "these are experimental hyperparameters and should be tuned."
)

# ============================================================
# 5. TRAIN / LOAD
# ============================================================
st.divider()
st.header("4. Train Once / Reuse the Saved Generator")

if MODEL_PATH.exists():
    st.success(f"✓ Saved final model found: {MODEL_PATH.name}")

train_col, load_col = st.columns(2)
with train_col:
    train_button = st.button("🧠 Train & Save Final k-Anon + DP-GAN", type="primary", use_container_width=True)
with load_col:
    load_button = st.button("📦 Load Saved Final Model", use_container_width=True)

if load_button:
    try:
        bundle = load_model_into_session()
        meta = bundle.get("metadata", {})
        weighting_text = (
            "enabled" if meta.get("disease_priority_weighting_enabled", False)
            else "disabled"
        )
        st.success(
            "✓ Model loaded. "
            f"Achieved ε={float(bundle.get('epsilon', 0)):.4f}, "
            f"trained with k={meta.get('k', 'unknown')}; "
            f"diagnosis weighting={weighting_text}."
        )
    except Exception as exc:
        st.error("Could not load the saved model.")
        st.exception(exc)

if train_button:
    if missing:
        st.error("Please select a valid Synthea folder first.")
        st.stop()

    try:
        with st.status("Training final privacy-aware DP-GAN...", expanded=True) as status:
            st.write("📂 Integrating Synthea data...")
            real = build_encounter_table(folder)
            st.session_state.real_data = real
            st.write(f"✓ Original records: {len(real):,}")

            st.write(f"🔐 Applying k={k_value} anonymity...")
            anonymizer = EHRKAnonymizer(
                k=int(k_value),
                quasi_identifiers=DEFAULT_QI,
                sensitive_attribute=SENSITIVE_ATTRIBUTE,
                age_bin_width=int(age_width),
                auto_generalize=True,
            )
            train_df, k_report = anonymizer.fit_transform(real)
            st.session_state.anonymized_data = train_df
            st.session_state.k_report = k_report
            st.write(
                f"✓ k={k_report.achieved_k}; AGE generalized to {k_report.age_bin_width}-year intervals; "
                f"retention={k_report.retention_percent:.2f}%"
            )

            st.write("⚙️ Encoding mixed categorical/numerical features...")
            prep = EHRPreprocessor()
            X = prep.fit_transform(train_df)
            st.write(f"✓ Categorical dimensions: {prep.categorical_dim}")
            st.write(f"✓ Numerical dimensions: {prep.numerical_dim}")

            st.write("🔐 Training discriminator with Opacus DP-SGD...")
            condition_weights, condition_head_index = build_condition_weights(
                prep,
                st.session_state.disease_weights if weight_enabled else {}
            )

            model = DPGAN(
                category_sizes=prep.category_sizes,
                numerical_dim=prep.numerical_dim,
                lambda_cat=lambda_cat,
                lambda_num=lambda_num,
                condition_weights=condition_weights,
                condition_head_index=condition_head_index,
            )

            progress = st.progress(0)

            def callback(epoch, total, loss_d, loss_g, cat_loss, num_loss):
                progress.progress(min(epoch / total, 1.0))
                st.write(
                    f"Epoch {epoch}/{total} | D={loss_d:.4f} | G={loss_g:.4f} | "
                    f"Cat Utility={cat_loss:.6f} | Num Utility={num_loss:.6f}"
                )

            achieved = model.fit(
                X,
                epochs=int(epochs),
                batch_size=int(batch_size),
                target_epsilon=float(epsilon),
                delta=float(delta),
                progress_callback=callback,
            )

            metadata = {
                "project_version": "V4_k_anonymity_DP_GAN",
                "k": int(k_value),
                "achieved_k": int(k_report.achieved_k),
                "age_bin_width": int(k_report.age_bin_width),
                "quasi_identifiers": DEFAULT_QI,
                "sensitive_attribute": SENSITIVE_ATTRIBUTE,
                "rows_before_k_anonymity": int(k_report.rows_before),
                "rows_after_k_anonymity": int(k_report.rows_after),
                "retention_percent": float(k_report.retention_percent),
                "epochs": int(epochs),
                "batch_size": int(batch_size),
                "source_records": int(len(real)),
                "training_records": int(len(train_df)),
                "target_epsilon": float(epsilon),
                "delta": float(delta),
                "lambda_cat": float(lambda_cat),
                "lambda_num": float(lambda_num),
                "category_sizes": prep.category_sizes,
                "disease_priority_weighting_enabled": bool(weight_enabled),
                "disease_priority_weights": {
                    str(k): float(v)
                    for k, v in st.session_state.disease_weights.items()
                    if float(v) > 1.0
                },
                "priority_diagnoses": [
                    str(k) for k, v in st.session_state.disease_weights.items()
                    if float(v) > 1.0
                ],
            }

            model.save_bundle(MODEL_PATH, prep, metadata)
            st.session_state.model = model
            st.session_state.preprocessor = prep
            st.session_state.model_loaded = True
            st.session_state.achieved_epsilon = achieved
            st.session_state.delta = float(delta)
            st.session_state.training_info = metadata

            status.update(label="✅ Final model trained and saved!", state="complete")

        st.success(f"Saved to {MODEL_PATH}")
    except Exception as exc:
        st.error("❌ Training failed.")
        st.exception(exc)
        st.stop()

# ============================================================
# 6. GENERATION
# ============================================================
st.divider()
st.header("5. Generate Synthetic EHR")
st.info("Generation reuses the saved generator. Training is not repeated.")

num_samples = st.number_input("Synthetic Records", min_value=100, max_value=50000, value=500, step=100)
generate_button = st.button("🚀 Generate Synthetic EHR", use_container_width=True)

if generate_button:
    try:
        if not st.session_state.model_loaded:
            load_model_into_session()

        model = st.session_state.model
        prep = st.session_state.preprocessor
        with st.spinner("Generating synthetic EHR..."):
            cat_probs, num_values = model.sample_components(int(num_samples))
            synthetic = prep.inverse_generated(cat_probs, num_values)

        real = st.session_state.real_data
        if real is None:
            real = build_encounter_table(folder)
            st.session_state.real_data = real

        numerical_columns = [c for c in NUMERICAL_COLUMNS if c in real.columns and c in synthetic.columns]
        categorical_columns = [c for c in CATEGORICAL_COLUMNS if c in real.columns and c in synthetic.columns]

        num_report = numeric_similarity(real, synthetic, numerical_columns)
        cat_report = categorical_similarity(real, synthetic, categorical_columns)
        corr = correlation_difference(real, synthetic, numerical_columns) if len(numerical_columns) >= 2 else 0.0

        st.session_state.synthetic_data = synthetic
        st.session_state.numerical_report = num_report
        st.session_state.categorical_report = cat_report
        st.session_state.correlation_difference = corr

        synthetic.to_csv(OUTPUT_DIR / "synthetic_ehr.csv", index=False)
        num_report.to_csv(OUTPUT_DIR / "numeric_similarity.csv", index=False)
        cat_report.to_csv(OUTPUT_DIR / "categorical_similarity.csv", index=False)

        privacy_summary = pd.DataFrame([{
            "target_epsilon": epsilon,
            "achieved_epsilon": st.session_state.achieved_epsilon,
            "delta": st.session_state.delta,
            "k": st.session_state.training_info.get("k") if st.session_state.training_info else None,
            "achieved_k": st.session_state.training_info.get("achieved_k") if st.session_state.training_info else None,
            "age_bin_width": st.session_state.training_info.get("age_bin_width") if st.session_state.training_info else None,
            "real_records": len(real),
            "synthetic_records": len(synthetic),
            "correlation_difference": corr,
            "disease_priority_weighting": bool(
                st.session_state.training_info.get(
                    "disease_priority_weighting_enabled", False
                )
            ) if st.session_state.training_info else False,
            "priority_diagnoses": ", ".join(
                st.session_state.training_info.get("priority_diagnoses", [])
            ) if st.session_state.training_info else "",
        }])
        privacy_summary.to_csv(OUTPUT_DIR / "privacy_utility_summary.csv", index=False)
        st.success("✅ Synthetic EHR generated successfully.")
    except Exception as exc:
        st.error("❌ Generation failed.")
        st.exception(exc)

# ============================================================
# 7. RESULTS
# ============================================================
if st.session_state.synthetic_data is not None:
    st.divider()
    st.header("7. Results")
    real = st.session_state.real_data
    synthetic = st.session_state.synthetic_data

    a, b, c, d = st.columns(4)
    a.metric("Real Records", f"{len(real):,}")
    b.metric("Synthetic Records", f"{len(synthetic):,}")
    if st.session_state.achieved_epsilon is not None:
        c.metric("Achieved ε", f"{float(st.session_state.achieved_epsilon):.3f}")
    if st.session_state.k_report is not None:
        d.metric("Achieved k", st.session_state.k_report.achieved_k)

    st.subheader("📄 Synthetic EHR Preview")
    st.dataframe(synthetic.head(50), use_container_width=True, hide_index=True)

    train_meta = st.session_state.training_info or {}
    if train_meta.get("disease_priority_weighting_enabled"):
        priorities = train_meta.get("priority_diagnoses", [])
        st.info(
            "🩺 Diagnosis priority weighting was used during training. "
            f"Priority diagnoses: {', '.join(priorities) if priorities else 'none'}; "
            f"priority weight: {train_meta.get('disease_priority_weight', 1.0):.1f}."
        )
    st.download_button(
        "⬇️ Download Synthetic EHR",
        synthetic.to_csv(index=False).encode("utf-8"),
        "synthetic_ehr.csv",
        "text/csv",
        use_container_width=True,
        on_click="ignore",
    )

    st.divider()
    st.header("8. Utility Evaluation")
    tab1, tab2, tab3 = st.tabs(["📊 Numerical Similarity", "📋 Categorical Similarity", "🔗 Correlation"])

    with tab1:
        report = st.session_state.numerical_report
        st.dataframe(report, use_container_width=True, hide_index=True)
        if not report.empty:
            st.bar_chart(report.set_index("feature")[["real_mean", "synthetic_mean"]])
        st.download_button(
            "⬇️ Download Numerical Report",
            report.to_csv(index=False).encode("utf-8"),
            "numeric_similarity.csv",
            "text/csv",
            on_click="ignore",
        )
        st.caption("Lower Wasserstein distance generally means the numerical distributions are closer.")

    with tab2:
        report = st.session_state.categorical_report
        st.dataframe(report, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download Categorical Report",
            report.to_csv(index=False).encode("utf-8"),
            "categorical_similarity.csv",
            "text/csv",
            on_click="ignore",
        )
        st.caption("Lower Total Variation Distance means the categorical distributions are closer.")

    with tab3:
        st.metric("Mean Absolute Correlation Difference", f"{float(st.session_state.correlation_difference):.4f}")
        st.write("Lower values indicate better preservation of relationships between numerical EHR features.")

    st.divider()
    st.header("9. Privacy Evaluation")
    krep = st.session_state.k_report
    st.info(
        f"**k-anonymity:** requested k={krep.requested_k if krep else 'N/A'}, "
        f"achieved k={krep.achieved_k if krep else 'N/A'}, "
        f"AGE bin={krep.age_bin_width if krep else 'N/A'} years.\n\n"
        f"**Differential Privacy:** target ε={epsilon:.3f}, "
        f"achieved ε={float(st.session_state.achieved_epsilon):.3f}, "
        f"δ={float(st.session_state.delta):.1e}."
        if st.session_state.achieved_epsilon is not None and st.session_state.delta is not None
        else "Privacy metrics will appear after training."
    )
    st.warning(
        "Research note: k-anonymity is the preprocessing layer for the selected quasi-identifiers. "
        "The reported ε is the Opacus accountant result for DP-SGD-protected discriminator training. "
        "A single end-to-end formal DP guarantee for every operation would require complete privacy composition/accounting."
    )

    st.header("10. Saved Files")
    if MODEL_PATH.exists():
        st.download_button(
            "📦 Download Final Model (.pkl)",
            MODEL_PATH.read_bytes(),
            "dp_gan_k5_model.pkl",
            "application/octet-stream",
            on_click="ignore",
        )

    if (OUTPUT_DIR / "privacy_utility_summary.csv").exists():
        st.download_button(
            "⬇️ Download Privacy + Utility Summary",
            (OUTPUT_DIR / "privacy_utility_summary.csv").read_bytes(),
            "privacy_utility_summary.csv",
            "text/csv",
            on_click="ignore",
        )

st.divider()
st.caption(
    "Synthetic Electronic Health Record (EHR) Generation with Differential Privacy Guarantees | "
    "k-Anonymity + Utility-Optimized DP-GAN | Synthea"
)
