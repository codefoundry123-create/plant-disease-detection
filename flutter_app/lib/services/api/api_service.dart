import '../../models/health_status.dart';

/// Boundary for future health and readiness requests.
///
/// Phase 1 intentionally defines no HTTP implementation and no prediction or
/// image-upload operations. Those arrive only after the architecture review.
abstract interface class ApiService {
  Uri get baseUri;

  Future<HealthStatus> health();

  Future<HealthStatus> readiness();
}
