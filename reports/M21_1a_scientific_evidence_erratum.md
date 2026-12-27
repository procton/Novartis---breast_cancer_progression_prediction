# M21.1a — Scientific Evidence Corrections and Provenance Erratum

**Date:** 2026-12-27

**Milestone:** M21.1a

**Status:** PASS — original scientific conclusions remain valid

**M21.1 config SHA-256:** `e9ce7aa5db030d7d75e082df95b9e81e2089999904ebdef83b5bf4b202712259`

**M21.1 experiment fingerprint:** `acdf9e86ba6ad952caffdbc5532980f17fb8572c4ef7e5d1ed3730b441064d38`

## 1. Scope and preservation

- Versioned reporting erratum only; no survival-model fitting, refitting, re-selection or hyperparameter change was performed.
- Historical M21.1 configuration, private checkpoints, scientific reports and hash-locked documentation remain byte-unchanged.
- Corrected reports were reconstructed from checksum-verified M21.1 checkpoints through a new versioned reporting path that explicitly receives the M21.1 config SHA-256 and experiment fingerprint.
- Only two top-level provenance metadata fields differ in corrected reports; every scientific payload value is recursively identical.

## 2. Root cause and corrected identity

- The M21.1 campaign prepared its data context through the historical M21 context loader, so `context.config_sha` and `context.fingerprint` held historical M21 values.
- Most M21.1 report builders received explicit M21.1 identity, but `build_ab_analysis` and `build_reference_core` wrote `context.config_sha` / `context.fingerprint` directly.
- Affected historical reports: `m21_1_ab_complementarity.json`, `m21_1_ab_margin_decomposition.json`, `m21_1_reference_core_pre_survival.json`, `m21_1_reference_reconstruction.json`.
- Corrected versioned reports: `m21_1a_ab_complementarity.json`, `m21_1a_ab_margin_decomposition.json`, `m21_1a_reference_core_pre_survival.json`, `m21_1a_reference_reconstruction.json`.
- Wrong historical M21 config SHA observed in those reports: `3de769e135401355dfd6a63c2677ee9b9c6f7f0ceffb988dc9757b60aeb0c96a`.
- Wrong historical M21 fingerprint observed in those reports: `99d691517abb7aed30a0b9e2fc0f1b32dad546b32e7679fe71d8174d5dad6da0`.
- Correct M21.1 config SHA: `e9ce7aa5db030d7d75e082df95b9e81e2089999904ebdef83b5bf4b202712259`.
- Correct M21.1 fingerprint: `acdf9e86ba6ad952caffdbc5532980f17fb8572c4ef7e5d1ed3730b441064d38`.

### Recursive field-level comparison

| Historical report | Corrected report | Scientific payload identical | All changed fields |
|---|---|---|---|
| `m21_1_ab_complementarity.json` | `m21_1a_ab_complementarity.json` | True | `config_sha256, experiment_fingerprint` |
| `m21_1_ab_margin_decomposition.json` | `m21_1a_ab_margin_decomposition.json` | True | `config_sha256, experiment_fingerprint` |
| `m21_1_reference_core_pre_survival.json` | `m21_1a_reference_core_pre_survival.json` | True | `config_sha256, experiment_fingerprint` |
| `m21_1_reference_reconstruction.json` | `m21_1a_reference_reconstruction.json` | True | `config_sha256, experiment_fingerprint` |

All affected reports had exactly `config_sha256` and `experiment_fingerprint` corrected; all scientific fields were recursively identical. Reports containing intentional nested references to the historical M21 config/fingerprint remain valid and were not modified.

## 3. Equivalent-pair arithmetic audit

Correct attribution reconstructed from canonical `m21_1a_ab_complementarity.json`:

| Comparison | Net equivalent pairs | Recovered | Lost |
|---|---:|---:|---:|
| E00 vs AB | +935.5 | 7725.5 | 6790.0 |
| E01 vs AB | +877.5 | 6768.0 | 5890.5 |
| E03 vs AB | +746.5 | 6946.0 | 6199.5 |
| E07 vs AB | +919.5 | 6792.5 | 5873.0 |
| E08 vs AB | +897.5 | 7065.5 | 6168.0 |

- The M21.1 completion summary incorrectly attributed **+935.5** equivalent pairs versus AB to **E01**.
- Correct attribution: **E00 vs AB = +935.5**, **E01 vs AB = +877.5**, and **E01 vs E00 = -58.0**.
- All other reported equivalent-pair attributions (E03 +746.5, E07 +919.5, E08 +897.5) were independently reconstructed and are correct.
- Future summary tables are generated directly from canonical machine-readable evidence rather than manually transcribed.

## 4. Training-versus-validation standardization audit

- Status: **PASS**; validation leakage detected: **False**.
- Audited folds: **15**, matrices X, Z and W separately.
- Scalers were fitted exclusively on outer-training rows; fresh train-only fits exactly reproduce the stored preprocessor, rare encoder and scaler states.
- Validation rows were transformed with frozen training statistics; validation columns naturally do not have mean zero or standard deviation one.
- Adversarial validation-covariate mutation changed validation transforms while leaving all training preprocessing states and training matrices exactly unchanged.

| Matrix | Train max abs mean | Train max abs std dev from 1 | Validation max abs mean | Validation max abs std dev from 1 | Validation median abs mean | Validation median abs std dev from 1 |
|---|---:|---:|---:|---:|---:|---:|
| X | 4.618e-15 | 4.441e-16 | 0.476199 | 3.938038 | 0.074776 | 0.101402 |
| Z | 4.829e-16 | 4.441e-16 | 0.284286 | 1.310389 | 0.075219 | 0.080844 |
| W | 4.618e-15 | 4.441e-16 | 0.476199 | 3.938038 | 0.075219 | 0.097280 |

The prior M21.1 completion-summary implication that both training and validation columns had mean zero and unit standard deviation within 1e-12 was incorrect. Training columns have these moments by construction; validation columns retain natural distribution shifts under frozen training-fitted scaling. No validation leakage was found.

## 5. Scientific conclusions

- The original M21.1 scientific conclusions remain valid: principal status `M21_1_REGULARIZATION_MECHANISM_PROMISING`; R03, R07 and R08 qualify as individual regularization mechanisms; no ensemble passes Route A or Route B; E00 remains the K03 reference.
- Corrected versioned report SHA-256 values:
  - `m21_1a_ab_complementarity.json`: `6332c96b6822e6dc096ab6cc563e29d9ef2f0bc671a95a69f6afddec701fcb64`
  - `m21_1a_ab_margin_decomposition.json`: `4b8a538dd5a585954fbc3a84d5fbcf19d59c027acc40b0ee6a625e22dec94592`
  - `m21_1a_reference_core_pre_survival.json`: `338f277a9ffa4bde5c231c6f4d9bed00cb90dcf1b24ee5bea0f34abafc902460`
  - `m21_1a_reference_reconstruction.json`: `4d5d48b57cebd1f851307f58515d52f7e48773202143490a148c557d2a35f256`

## 6. Evidence paths

- `reports/M21_1a_scientific_evidence_erratum.md`
- `reports/m21_1a_ab_complementarity.json`
- `reports/m21_1a_ab_margin_decomposition.json`
- `reports/m21_1a_reference_core_pre_survival.json`
- `reports/m21_1a_reference_reconstruction.json`
- `reports/m21_1a_provenance_audit.json`
- `reports/m21_1a_standardization_audit.json`
- `reports/m21_1a_scientific_payload_comparison.json`
- `reports/m21_1a_equivalent_pair_arithmetic_audit.json`
