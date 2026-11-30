# Synthetic EHR Generation with k-Anonymity + Differential Privacy

## Project title
**Synthetic Electronic Health Record (EHR) Generation with Differential Privacy Guarantees**

## Final project pipeline
```text
Synthea EHR
   ↓
EHR integration
   ↓
k-anonymity preprocessing
   ↓
Mixed categorical/numerical preprocessing
   ↓
Utility-optimized DP-GAN
   ↓
DP-SGD on discriminator (Opacus)
   ↓
Synthetic EHR generation
   ↓
Numerical / categorical / correlation utility evaluation
```

## What was added in this final version
- **k-anonymity preprocessing layer** before GAN training.
- Default **k=5**.
- Quasi-identifiers: `AGE`, `GENDER`, `RACE`, `ETHNICITY`, `MARITAL`.
- Sensitive attribute for documentation: `CONDITION` (not used to form equivalence classes).
- AGE is generalized into intervals and represented by the interval midpoint for model training.
- Small equivalence classes below k are suppressed.
- The app reports requested k, achieved k, age-bin width, rows retained and rows suppressed.
- The DP-GAN still uses **Opacus DP-SGD** for discriminator training.
- The generator keeps separate categorical softmax heads and numerical output head.
- Utility objective includes categorical and numerical distribution losses.
- **Disease/diagnosis priority weighting** can be enabled for the `CONDITION` categorical head. Selected diagnoses receive a higher class-level utility weight, so mismatches in their generated frequencies contribute more strongly to generator utility loss.
- The weighting does not directly alter disease prevalence and is not a privacy mechanism.
- The trained generator is saved as `saved_model/dp_gan_k5_disease_weighted_model.pkl` and can be reused without retraining.
- Download buttons use `on_click="ignore"`, so downloading one file does not clear the other results.

## Important privacy wording
The k-anonymity layer protects the selected quasi-identifiers in the training table. DP-SGD protects the discriminator training mechanism and its privacy budget is accounted for with epsilon and delta. The current implementation should **not** be described as a fully composed end-to-end DP guarantee for every operation, because the generator utility loss directly uses statistics from the k-anonymized training batches.

## Required Synthea files
Place these files in one folder:
- `patients.csv`
- `encounters.csv`
- `conditions.csv`
- `medications.csv`
- `procedures.csv`
- `observations.csv`

## Installation
```bash
pip install -r requirements.txt
```

## Run
```bash
streamlit run src/streamlit_app.py
```

Or double-click `run_project.bat` on Windows.

## Suggested first experiment
- k = 5
- Initial AGE interval = 5 years
- target epsilon = 5
- delta = 1e-5
- epochs = 5 for a smoke test
- batch size = 64
- lambda_cat = 5
- lambda_num = 1
- diagnosis priority weighting = enabled (optional)
- selected priority diagnoses = choose from the dataset; the app starts with three frequent diagnoses as an example
- priority weight = 2.0 as a starting experimental value
- synthetic records = 500

After confirming the pipeline runs, perform the final experiments with several epsilon values (for example 1, 3, 5 and 10) and record utility metrics for the privacy–utility analysis.

## Utility metrics
- **Categorical similarity:** Total Variation Distance (lower is better).
- **Numerical similarity:** Wasserstein distance plus real/synthetic mean and standard deviation (lower distance is better; Wasserstein has no universal 0–1 scale).
- **Correlation:** Mean Absolute Correlation Difference (lower is better).

## Disease Priority-Weighted Utility Optimization

The project supports **multiple diagnosis-specific priority weights** for the `CONDITION` feature.

- The Streamlit interface reads the diagnosis categories directly from the current integrated Synthea dataset.
- Therefore, a diagnosis cannot be selected unless it is present in that dataset.
- Multiple diagnoses can be selected simultaneously.
- Each selected diagnosis can receive its own weight from 1.0 to 5.0.
- Unselected diagnoses use the default weight of 1.0.
- The weights affect only the generator's categorical utility objective for `CONDITION`; they do not modify the source records and do not change DP-SGD privacy accounting.

Example:

`Diabetes = 3.0, Hypertension = 2.0, Asthma = 1.5, all other diagnoses = 1.0`

This is called **Disease Priority-Weighted Utility Optimization** (or **Diagnosis-Aware Utility Loss**). It encourages the generator to preserve the distribution of higher-priority diagnoses more strongly.
