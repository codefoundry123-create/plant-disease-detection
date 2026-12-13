class HealthStatus {
  const HealthStatus({
    required this.status,
    required this.modelsLoaded,
    required this.loadedModels,
  });

  final String status;
  final bool modelsLoaded;
  final List<String> loadedModels;

  factory HealthStatus.fromJson(Map<String, dynamic> json) {
    final status = json['status'];
    final modelsLoaded = json['models_loaded'];
    final loadedModels = json['loaded_models'];
    if ((status != 'ok' && status != 'not_ready') ||
        modelsLoaded is! bool ||
        loadedModels is! List ||
        loadedModels.any((model) => model is! String)) {
      throw const FormatException('Invalid TomatoCare health response.');
    }
    return HealthStatus(
      status: status as String,
      modelsLoaded: modelsLoaded,
      loadedModels: List<String>.unmodifiable(loadedModels.cast<String>()),
    );
  }
}
