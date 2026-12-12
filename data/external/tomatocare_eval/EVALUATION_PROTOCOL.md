# External evaluation protocol

## Freeze and document before inference

1. Collect images independently of PlantVillage and Caltech-101, verify source
   and usage rights, and obtain labels without consulting TomatoCare outputs.
2. Keep uncertain or unverified examples in `uncertain_or_unverified/`; exclude
   them from supervised metrics until labels are resolved.
3. Run `python -m src.validate_external_dataset` and archive its stdout with
   the evaluation record. Resolve invalid paths, corrupt files, duplicates,
   unsupported formats, and missing required labels before inference.
4. Record checkpoint SHA-256 values, calibration configuration hash, class
   ordering, preprocessing/version, evaluation date, image counts, source and
   species counts, label adjudication, and software versions.
5. Freeze the existing production calibration and thresholds before looking at
   external model results. Do not tune thresholds or select models on this set.

## Detector evaluation

Use all verified `tomato_leaf`, `non_tomato_leaf`, and `non_leaf` rows. Apply the
existing configured detector decision boundaries without adjustment. Report a
three-decision confusion table with actual groups as rows (`tomato_leaf`,
`non_tomato_leaf`, `non_leaf`) and decisions as columns (`rejected`,
`uncertain`, `accepted`). Also report:

- False acceptance: non-tomato leaves and non-leaf objects accepted as tomato.
  Report separately by actual group, species/category, and source.
- Tomato false rejection: verified tomato leaves rejected by the detector.
- Uncertainty rate for each actual group.
- Accepted coverage (`accepted / all verified samples`) and decided coverage
  (`(accepted + rejected) / all verified samples`), with denominators stated.
- Counts and rates, with confidence intervals where sample sizes permit.

Do not fold uncertain decisions into rejection or acceptance without showing
the separate uncertain count.

## Disease and selective evaluation

Use verified tomato leaves with a reviewed label among the ten configured
disease classes. Report two views:

1. **Classifier conditional performance:** disease model accuracy, macro F1,
   and per-class precision, recall, F1, support, and confusion matrix on all
   verified tomato images, independent of detector decisions.
2. **End-to-end/selective performance:** among ground-truth tomato leaves,
   show detector accepted, rejected, and uncertain counts. For disease metrics,
   evaluate the accepted detector subset; then apply the frozen disease
   confidence cutoff and report accepted selective accuracy/error, coverage,
   withheld count, and per-class accepted/withheld counts. State whether
   coverage is relative to all verified tomato leaves or only detector-accepted
   leaves. Provide a disease confusion matrix for accepted predictions and
   withheld counts separately.

Keep the raw top-class score, calibrated score, predicted class, and ground
truth in a per-sample audit table stored with access controls appropriate to the
data license. Report source/species/class stratification so aggregate metrics
do not conceal weak subgroups. Do not treat `uncertain` ground truth as a
negative label.

## Interpretation

External results estimate performance only for the collected sources,
labeling protocol, devices, and conditions. They are not universal safety
guarantees. Report small subgroup supports and avoid interpreting zero observed
errors as zero risk. If the fixed configuration performs poorly, document the
finding and plan a separate model-development/calibration dataset; do not
silently adjust this evaluation set's thresholds and report the same set as an
independent test afterward.
