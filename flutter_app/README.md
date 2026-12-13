# TomatoCare AI Flutter app

Phase 1 foundation for the TomatoCare AI Android/iOS frontend. The current
screen is a themed, responsive placeholder. No HTTP request, image selection,
upload, prediction, or Grad-CAM feature is implemented yet.

## SDK and packages

Created with Flutter 3.41.6 and Dart 3.11.4. The project requires Dart
`^3.11.4`. It has no third-party runtime dependencies; Flutter's Material
widgets provide the UI and API configuration uses Dart compile-time defines.
`flutter_test` is an SDK development dependency and `flutter_lints` is a
development-only lint package.

## Run locally

From this directory:

```bash
flutter pub get
flutter run
```

Start the backend in a separate terminal. The default Android emulator backend
URL is `http://10.0.2.2:8000`, which routes to port 8000 on the development
machine. The Android debug manifest permits local cleartext HTTP; release
builds do not.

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

## Structure

```text
lib/
  app/        Material app composition
  config/     Development and production URL configuration
  models/     Backend health and error envelope models
  screens/    Page-level UI
  services/   API boundary interfaces; no HTTP implementation yet
  theme/      Color, typography, component, and spacing tokens
  widgets/    Reusable brand and content cards
docs/
  api_contracts.md  Existing FastAPI routes and response schemas
```

The FastAPI API root, health/readiness behavior, multipart request requirements,
response fields, decision statuses, and error envelope are documented in
[`docs/api_contracts.md`](docs/api_contracts.md).
