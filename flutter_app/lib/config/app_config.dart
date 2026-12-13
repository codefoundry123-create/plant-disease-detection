import 'package:flutter/foundation.dart'
    show TargetPlatform, defaultTargetPlatform, kIsWeb, visibleForTesting;

import 'development_config.dart';
import 'production_config.dart';

const _environmentName = String.fromEnvironment(
  'APP_ENV',
  defaultValue: 'development',
);

enum AppEnvironment { development, production }

class AppConfig {
  const AppConfig._();

  static AppEnvironment get environment => switch (_environmentName) {
    'development' => AppEnvironment.development,
    'production' => AppEnvironment.production,
    _ => throw StateError('APP_ENV must be either development or production.'),
  };

  static Uri get apiBaseUri => apiBaseUriFor(
    environment: environment,
    platform: defaultTargetPlatform,
    isWeb: kIsWeb,
  );

  @visibleForTesting
  static Uri apiBaseUriFor({
    required AppEnvironment environment,
    required TargetPlatform platform,
    required bool isWeb,
  }) {
    final configuredUrl = switch (environment) {
      AppEnvironment.development => developmentApiBaseUrl(
        platform: platform,
        isWeb: isWeb,
      ),
      AppEnvironment.production => productionApiBaseUrl,
    };
    if (configuredUrl.isEmpty) {
      throw StateError(
        'API_BASE_URL is required for production builds. See flutter_app/README.md.',
      );
    }

    final uri = Uri.tryParse(configuredUrl);
    if (uri == null ||
        !{'http', 'https'}.contains(uri.scheme) ||
        (environment == AppEnvironment.production && uri.scheme != 'https') ||
        uri.host.isEmpty ||
        uri.hasQuery ||
        uri.hasFragment) {
      throw StateError(
        'API_BASE_URL must be an absolute base URL without query or fragment; production requires HTTPS.',
      );
    }
    final normalizedPath = uri.path.replaceFirst(RegExp(r'/+$'), '');
    return uri.replace(path: normalizedPath);
  }

  static void validate() {
    // Fail early for an invalid APP_ENV or missing production URL.
    apiBaseUri;
  }
}
