# Competition specification

Baseline as supplied by the Project Owner, 2026-12-22. Primary source: https://www.kaggle.com/competitions/novartis-breastcancer ; official overview/evaluation, data description, submission instructions and rules supplied in conversation. Recheck current official rules if changed; this summary is not a substitute for them.

## Scientific target
Advanced breast cancer patients receiving Ribociclib-based regimens. Predict relative progression risk from patient history and first 99 treatment days; all included subjects remain under observation past Day 99. PROGRESS=1 is documented progression, 0 is right-censoring. PROGRESSDAY measures days since baseline to event or censoring; all >99. Modeling residual time PROGRESSDAY-99 is permitted by the mathematical landmark formulation and leaves time order/ties unchanged. Use original PROGRESSDAY for official metric. The output is a relative risk score, not a calibrated probability or predicted survival day. Interpretation is conditional on the landmark population.

## Data and score
Train: 1,146 STUDYTYPE=2 observational registry patients, 295 columns including ID, 2 targets. Test: 293 columns; 6 synthetic schema placeholders interactively (3 per study) replaced on rerun by ~920 patients (~574 registry, ~346 interventional trial). Eight supplementary tables per split. No labeled trial patients in train.
- Separate Harrell C-indices for STUDYTYPE 1 and 2, averaged equally. For each, use lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS). Higher score better. Higher prediction earlier progression. Only comparable pairs count; risk ties contribute 0.5; tied observed event times are excluded; equal-time observed event/censor pair is comparable. Use the reference library to settle edge conventions.
- Public/private split 35%/65%, both stratified by study; private leaderboard determines ranking. Local registry CV cannot measure the combined score.

## Submission
Notebook-only; internet disabled during scoring; CPU or GPU <=9h. File named submission.csv in appropriate working output location, UTF-8, exactly USUBJID,prediction, one row per test ID with finite numeric non-boolean risk. Row order is aligned by evaluator; IDs must match exactly. Dynamic file loading, no hardcoded counts/IDs.
- Start 2026-12-17; entry/team-merger deadline 2027-03-11; final deadline 2027-03-18, deadlines 23:59 UTC.
- Max 3 submissions/day, 2 final submissions, team size 5. Prize pool $50,000 (top 7); eligibility conditions apply.
- Data competition-use only. Private repo use confirmed by owner; do not infer additional data-sharing permissions. No de-anonymization, forbidden private sharing, manual test labels or unfair exploitation.
- Freely and publicly available external resources/pretrained models allowed subject to full rules, accessibility, licensing and reasonableness. Review sponsor internal business use compatibility. No external assets before approval.
- Winners must supply reproducible training/inference code, environment, methods and required licenses. Non-exclusive sponsor license; competition-specific terms supersede mandatory general open-source obligation. Identify third-party terms and materials.
