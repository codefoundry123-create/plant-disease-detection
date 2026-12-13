import 'package:flutter/foundation.dart' show TargetPlatform;

const _apiBaseUrlOverride = String.fromEnvironment('API_BASE_URL');

/// Chooses a local development host; Android emulators reach the host machine
/// through 10.0.2.2. Physical devices should pass API_BASE_URL explicitly.
String developmentApiBaseUrl({
  required TargetPlatform platform,
  required bool isWeb,
}) {
  if (_apiBaseUrlOverride.isNotEmpty) {
    return _apiBaseUrlOverride;
  }
  if (isWeb) {
    return 'http://localhost:8000';
  }
  return switch (platform) {
    TargetPlatform.android => 'http://10.0.2.2:8000',
    _ => 'http://127.0.0.1:8000',
  };
}
