# TomatoCare FastAPI contracts

These contracts mirror `src/api/schemas.py` and the routes in
`src/api/main.py`. The Flutter app uses `/health`, `/ready`, `/v1/predict`, and
conditionally `/v1/gradcam` for accepted disease results.

The backend root URL is configured separately for each Flutter build. Append
the route paths below to that base URL.

## `GET /health`

Always returns HTTP 200 while the app can answer. A ready response is:

```json
{
  "status": "ok",
  "models_loaded": true,
  "loaded_models": ["tomato_leaf_detector", "disease_classifier"]
}
```

If model initialization failed, `/health` still returns HTTP 200, with
`status: "not_ready"`, `models_loaded: false`, and an empty `loaded_models`
array. Use `/ready` to decide whether to route application traffic.

## `GET /ready`

Returns HTTP 200 with the same `HealthResponse` shape as `/health` only after
both models and inference admission are initialized. Otherwise it returns
HTTP 503:

```json
{"error":{"code":"service_not_ready","message":"Models are not ready."}}
```

## `POST /v1/predict`

Send `multipart/form-data` with one file field named `file`. Supported decoded
formats are JPEG, PNG, WEBP, and BMP. The file limit is 10 MiB; image width and
height must each be at most 4096, with at most 16,000,000 pixels.

The HTTP 200 response is a `PredictResponse`:

| Field | JSON type | Meaning |
|---|---|---|
| `tomato_leaf_detection` | object `{label: string, probabilities: map<string, number>}` | Binary detector result and raw softmax probabilities. |
| `tomato_leaf_detection_status` | `accepted \| rejected \| uncertain` | Calibrated detector decision. |
| `tomato_leaf_detection_reason_code`, `tomato_leaf_detection_message` | string | Stable reason identifier and user-facing explanation. |
| `tomato_leaf_detection_raw_score` | number | Raw tomato-leaf probability. |
| `tomato_leaf_detection_calibrated_probabilities` | map<string, number> | Temperature-scaled detector probabilities. |
| `tomato_leaf_detection_calibrated_score` | number | Calibrated tomato-leaf probability. |
| `disease_classification_status` | `performed \| skipped_not_tomato_leaf \| skipped_uncertain_tomato_leaf` | Whether the classifier ran. |
| `disease_classification_performed` | boolean | Whether disease inference ran. |
| `disease_classification` | prediction object or null | Class label and raw probabilities; null when skipped. |
| `disease_prediction_status` | `not_run \| accepted \| uncertain` | Classifier confidence decision. |
| `disease_classification_reason_code`, `disease_classification_message` | string | Stable reason identifier and explanation. |
| `disease_classification_raw_score` | number or null | Raw probability of the predicted disease class. |
| `disease_classification_calibrated_probabilities` | map<string, number> or null | Temperature-scaled disease probabilities. |
| `disease_classification_calibrated_score` | number or null | Calibrated probability of the predicted class. |
| `disease_classification_confidence_threshold` | number or null | Configured disease acceptance threshold. |
| `disease_prediction_is_tentative` | boolean | True when the performed disease result is uncertain. |

When the detector rejects or is uncertain, disease classification is skipped:
the disease prediction status is `not_run`, score/probability/threshold fields
are null, and the tentative flag is false. An `accepted` disease status means
the configured confidence threshold was met; it is not a correctness guarantee.

## `POST /v1/gradcam`

The Flutter app requests this endpoint only when `/v1/predict` returned an
accepted tomato-leaf detector decision and an accepted disease decision. It
revalidates the selected file before upload. The multipart field is `file`,
with the same image limits as `/v1/predict`. The response is a
`GradCAMResponse`:

| Field | JSON type | Meaning |
|---|---|---|
| `status` | `generated \| skipped_not_tomato_leaf \| skipped_uncertain_tomato_leaf` | Whether the detector accepted the image and Grad-CAM was generated. |
| `tomato_leaf_detection` and `tomato_leaf_detection_*` | Same fields as prediction | Detector label, raw/calibrated probabilities, score, decision, and explanation. |
| `disease_classification_performed` | boolean | Whether disease inference ran. |
| `predicted_class` | string or null | Predicted disease class when the detector accepted. |
| `model_score` | number or null | Raw predicted-class probability. |
| `calibrated_model_score` | number or null | Temperature-scaled predicted-class probability. |
| `image_width`, `image_height` | integer | Decoded input dimensions. |
| `overlay_png_base64` | base64 string or null | PNG overlay when generated; null when detector inference is skipped. |
| `disease_prediction_status` | `not_run \| accepted \| uncertain` | Disease confidence decision. |
| `disease_classification_reason_code`, `disease_classification_message` | string | Stable reason identifier and explanation. |
| `disease_classification_raw_probabilities` | map<string, number> or null | Raw disease probabilities. |
| `disease_classification_calibrated_probabilities` | map<string, number> or null | Calibrated disease probabilities. |
| `disease_classification_confidence_threshold` | number or null | Configured acceptance threshold. |
| `disease_prediction_is_tentative` | boolean | True for an uncertain disease result. |
| `visualization_interpretation` | `confirmed_prediction \| tentative_prediction \| not_generated` | Whether the overlay explains an accepted, uncertain, or skipped result. |

Grad-CAM is generated only when detector status is `accepted`. The overlay
shows model activation; it does not establish a diagnosis.

## Error envelope

Errors use this shape and do not include internal tracebacks or paths:

```json
{"error":{"code":"...","message":"..."}}
```

Relevant HTTP statuses include 400 (invalid/empty image or request), 413
(request, file, or decoded image limits), 415 (unsupported image format), 422
(request validation), 503 (not ready or inference capacity full), and 500
(sanitized unexpected server error). Error codes include `invalid_image`,
`file_too_large`, `image_dimensions_too_large`,
`image_pixel_limit_exceeded`, `unsupported_image_format`,
`validation_error`, `service_not_ready`, `inference_capacity_full`, and
`internal_error`.
