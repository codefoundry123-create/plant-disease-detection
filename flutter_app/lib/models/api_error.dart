class ApiError {
  const ApiError({required this.code, required this.message});

  final String code;
  final String message;

  /// Parses the backend error envelope: {"error":{"code":"...","message":"..."}}.
  factory ApiError.fromJson(Map<String, dynamic> json) {
    final error = json['error'];
    if (error is! Map<String, dynamic> ||
        error['code'] is! String ||
        error['message'] is! String) {
      throw const FormatException('Invalid TomatoCare API error response.');
    }
    return ApiError(
      code: error['code'] as String,
      message: error['message'] as String,
    );
  }
}
