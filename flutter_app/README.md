# TomatoCare AI Flutter app

Flutter frontend for TomatoCare AI on Android/iOS. It supports camera/gallery
selection, validates images locally, checks backend health/readiness, submits
images to the FastAPI prediction endpoint, and presents typed prediction
results. Grad-CAM display is not implemented.

## SDK and packages

Created with Flutter 3.41.6 and Dart 3.11.4. The project requires Dart
`^3.11.4`. Runtime packages include `http: ^1.7.0` for injectable HTTP
requests and multipart upload, `image_picker` for camera/gallery access, and
`permission_handler` for camera permission handling. `flutter_test` and
`flutter_lints` are development dependencies. The HTTP package supports the
project's Dart SDK constraint.

## Run locally

From this directory:

```bash
flutter pub get
flutter run \
  --dart-define=APP_ENV=development \
  --dart-define=API_BASE_URL=http://10.0.2.2:8000
```

Start the backend in a separate terminal. The default Android emulator backend
URL is `http://10.0.2.2:8000`, which routes to port 8000 on the development
machine. Follow the [backend deployment instructions](../README.md#fastapi-backend-deployment)
to install model artifacts and start Uvicorn. The Android debug manifest
permits local cleartext HTTP; release builds do not.

## Backend URL configuration

The URL is never a deployment constant in source. Set it at build/run time with
`--dart-define=API_BASE_URL=...`. Environment selection uses
`--dart-define=APP_ENV=development` or `production`.

- **Android emulator:** defaults to `http://10.0.2.2:8000`. Override with
  `--dart-define=API_BASE_URL=http://10.0.2.2:8000` if desired.
- **Physical Android device:** connect the device and development machine to
  the same trusted network. Start Uvicorn bound to `0.0.0.0:8000`, allow the
  port through the machine's firewall, and use the machine's LAN address, for
  example `--dart-define=API_BASE_URL=http://192.168.1.25:8000`. Replace that
  example with the actual address. The debug app permits HTTP only for local
  development.
- **Deployed server:** provide the HTTPS API origin at build time and set the
  production environment. Production builds reject a missing URL and reject
  non-HTTPS URLs:

  ```bash
  flutter build appbundle --release \
    --dart-define=APP_ENV=production \
    --dart-define=API_BASE_URL=https://your-api-host.example
  ```

For an iOS simulator or physical iOS device, set `API_BASE_URL` to an address
reachable from that device. iOS App Transport Security requires HTTPS for
non-local insecure HTTP; this setup does not add a broad ATS exception.

The configuration is defined in `lib/config/`. `APP_ENV` defaults to
development; production has no fallback URL. `API_BASE_URL` overrides the
development host or supplies the required production host.

## API integration

`HttpApiService` uses the configured base URL and provides separate 8-second
connection and 90-second response timeouts. On launch, the screen checks
`/health` and then `/ready`; it distinguishes an unreachable service, a
reachable service whose models are still starting, and a ready service. The
prediction action stays disabled until readiness succeeds.

Before upload, the selected image is revalidated. One multipart file is sent
using the backend's exact field name `file` to `POST /v1/predict`. The screen
shows validation, upload, and inference states and prevents duplicate
submissions. HTTP errors are converted to short user-facing guidance; raw
backend messages and internal diagnostics are not displayed.

The result view distinguishes accepted, rejected, and uncertain tomato-leaf
detection, as well as accepted, uncertain, and healthy disease results. It
labels raw and calibrated scores separately and says scores do not guarantee
correctness. If the detector rejects or cannot confirm a tomato leaf, the
screen does not show a disease prediction. The Flutter API contract details
are in [`docs/api_contracts.md`](docs/api_contracts.md), matched against
`src/api/schemas.py` and `src/api/main.py`.

## Structure

```text
lib/
  app/        Material app composition
  config/     Development and production URL configuration
  models/     Typed health, error, selected-image, and prediction models
  screens/    Image selection and prediction result pages
  services/   HTTP API client and image picking/validation services
  theme/      Color, typography, component, and spacing tokens
  widgets/    Reusable brand and content cards
docs/
  api_contracts.md  FastAPI routes and response schemas
```

The FastAPI API root, health/readiness behavior, multipart request requirements,
response fields, decision statuses, and error envelope are documented in
[`docs/api_contracts.md`](docs/api_contracts.md).

## Image selection

The current screen supports camera and gallery selection. It accepts JPEG,
PNG, and WEBP based on the file signature, then checks the encoded dimensions
before the preview is decoded: at most 10 MiB, 4096 pixels per side, and 16
million pixels total. Format and dimensions are read from bounded file bytes;
the original photo is not resized or uploaded. The preview uses a downscaled
image cache.

Camera access is requested only when Camera is tapped. A denied request shows
guidance; a permanent denial offers a shortcut to app settings. Android gallery
selection uses the system picker without broad media-storage permission. iOS
camera and photo-library purpose strings are present in `Info.plist`. Android
camera hardware is declared optional so gallery selection remains available on
devices without a camera.

The picker may return temporary cache files. The selected `XFile` is retained
for the current app session and is revalidated immediately before sending it.
Image selection is not persisted across app restarts.
