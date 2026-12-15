import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:http/http.dart' as http;
import 'package:http/io_client.dart';

import '../../models/api_error.dart';
import '../../models/health_status.dart';
import '../../models/prediction_response.dart';
import '../../models/selected_image.dart';
import '../image/image_validator.dart';

abstract interface class ApiService {
  Uri get baseUri;

  Future<HealthStatus> health();

  Future<HealthStatus> readiness();

  Future<PredictionResponse> predict(
    SelectedImage image, {
    void Function(PredictionProgress progress)? onProgress,
  });

  Future<GradcamResult> gradcam(
    SelectedImage image,
    PredictionResponse prediction,
  );
}

sealed class GradcamResult {
  const GradcamResult();
}

final class GradcamGenerated extends GradcamResult {
  const GradcamGenerated(this.overlay);

  final Uint8List overlay;
}

enum GradcamSkipReason {
  detectorRejected,
  detectorUncertain,
  predictionIneligible,
}

final class GradcamSkipped extends GradcamResult {
  const GradcamSkipped(this.reason);

  final GradcamSkipReason reason;
}

bool isGradcamEligible(PredictionResponse prediction) =>
    prediction.tomatoLeafDetectionStatus == 'accepted' &&
    prediction.diseasePredictionStatus == 'accepted' &&
    prediction.diseaseClassificationPerformed &&
    prediction.diseaseClassification != null;

Future<Uint8List> decodeGradcamPng(String encoded) async {
  if (encoded.isEmpty || encoded.length > 24 * 1024 * 1024) {
    throw const FormatException('Invalid Grad-CAM image payload.');
  }
  final Uint8List bytes;
  try {
    bytes = base64Decode(base64.normalize(encoded));
  } on FormatException {
    throw const FormatException('Invalid Grad-CAM image payload.');
  }
  const signature = [137, 80, 78, 71, 13, 10, 26, 10];
  if (bytes.length < 33 ||
      !List<int>.generate(
        8,
        (i) => bytes[i],
      ).asMap().entries.every((entry) => entry.value == signature[entry.key]) ||
      String.fromCharCodes(bytes.sublist(12, 16)) != 'IHDR' ||
      String.fromCharCodes(bytes.sublist(bytes.length - 8, bytes.length - 4)) !=
          'IEND') {
    throw const FormatException('Invalid Grad-CAM PNG image.');
  }
  final header = ByteData.sublistView(bytes, 16, 24);
  final width = header.getUint32(0);
  final height = header.getUint32(4);
  if (width == 0 ||
      height == 0 ||
      width > ImageValidator.maxWidth ||
      height > ImageValidator.maxHeight ||
      width * height > ImageValidator.maxPixels) {
    throw const FormatException('Invalid Grad-CAM image dimensions.');
  }
  try {
    final buffer = await ui.ImmutableBuffer.fromUint8List(bytes);
    try {
      final codec = await ui.instantiateImageCodec(bytes);
      try {
        final frame = await codec.getNextFrame();
        if (frame.image.width <= 0 || frame.image.height <= 0) {
          throw const FormatException('Invalid Grad-CAM image dimensions.');
        }
        frame.image.dispose();
      } finally {
        codec.dispose();
      }
    } finally {
      buffer.dispose();
    }
  } on FormatException {
    rethrow;
  } catch (_) {
    throw const FormatException('Invalid Grad-CAM PNG image.');
  }
  return bytes;
}

enum ApiFailureKind { timeout, unavailable, http, malformedResponse }

enum PredictionProgress { validating, uploading, analyzing }

/// A safe, reusable error type. Backend details remain available to code but
/// user-facing copy is selected locally and never includes traceback text.
class ApiException implements Exception {
  const ApiException({required this.kind, this.statusCode, this.code});

  final ApiFailureKind kind;
  final int? statusCode;
  final String? code;

  String get userMessage => switch (kind) {
    ApiFailureKind.timeout =>
      'The server is taking too long to respond. Try again.',
    ApiFailureKind.unavailable =>
      'TomatoCare could not reach the server. Check your connection and try again.',
    ApiFailureKind.malformedResponse =>
      'The server sent an unexpected response. Please try again later.',
    ApiFailureKind.http => switch (statusCode) {
      400 =>
        'We could not use this photo. Choose another clear image and try again.',
      413 => 'This photo is too large for the server. Choose a smaller image.',
      415 =>
        'This photo format is not supported. Choose a JPEG, PNG, or WEBP image.',
      422 =>
        'The photo could not be processed. Choose another image and try again.',
      500 =>
        'The analysis could not be completed right now. Please try again later.',
      503 =>
        code == 'inference_capacity_full'
            ? 'The server is busy right now. Please try again shortly.'
            : 'The server is starting or temporarily unavailable. Try again shortly.',
      _ => 'The request could not be completed. Please try again.',
    },
  };

  @override
  String toString() => 'ApiException($kind, statusCode: $statusCode)';
}

class ApiTimeouts {
  const ApiTimeouts({
    this.connection = const Duration(seconds: 8),
    this.response = const Duration(seconds: 90),
  });

  final Duration connection;
  final Duration response;
}

class HttpApiService implements ApiService {
  HttpApiService({
    required this.baseUri,
    http.Client? client,
    ImageValidator validator = const ImageValidator(),
    this.timeouts = const ApiTimeouts(),
  }) : _client = client ?? _createClient(timeouts),
       _validator = validator;

  @override
  final Uri baseUri;
  final http.Client _client;
  final ImageValidator _validator;
  final ApiTimeouts timeouts;

  static http.Client _createClient(ApiTimeouts timeouts) {
    final platformClient = HttpClient()
      ..connectionTimeout = timeouts.connection;
    return IOClient(platformClient);
  }

  Uri _endpoint(String path) {
    final basePath = baseUri.path.replaceFirst(RegExp(r'/+$'), '');
    return baseUri.replace(path: '$basePath$path');
  }

  @override
  Future<HealthStatus> health() => _getHealth('/health');

  @override
  Future<HealthStatus> readiness() => _getHealth('/ready');

  Future<HealthStatus> _getHealth(String path) async {
    final bytes = await _sendAndRead(http.Request('GET', _endpoint(path)));
    try {
      final json = _decodeObject(bytes);
      return HealthStatus.fromJson(json);
    } on FormatException {
      throw const ApiException(kind: ApiFailureKind.malformedResponse);
    }
  }

  @override
  Future<PredictionResponse> predict(
    SelectedImage image, {
    void Function(PredictionProgress progress)? onProgress,
  }) async {
    // Picker files are temporary and may have changed since selection.
    onProgress?.call(PredictionProgress.validating);
    final validated = await _validator.validate(image.file);
    final request = _ProgressMultipartRequest(
      _endpoint('/v1/predict'),
      onUploadComplete: () => onProgress?.call(PredictionProgress.analyzing),
    );
    try {
      request.files.add(
        await http.MultipartFile.fromPath(
          'file',
          validated.file.path,
          filename: validated.file.name,
        ),
      );
    } on FileSystemException {
      throw const ApiException(kind: ApiFailureKind.unavailable);
    }

    onProgress?.call(PredictionProgress.uploading);
    final bytes = await _sendAndRead(request);
    try {
      return PredictionResponse.fromJson(_decodeObject(bytes));
    } on FormatException {
      throw const ApiException(kind: ApiFailureKind.malformedResponse);
    }
  }

  @override
  Future<GradcamResult> gradcam(
    SelectedImage image,
    PredictionResponse prediction,
  ) async {
    if (!isGradcamEligible(prediction)) {
      return const GradcamSkipped(GradcamSkipReason.predictionIneligible);
    }
    final validated = await _validator.validate(image.file);
    final request = http.MultipartRequest('POST', _endpoint('/v1/gradcam'));
    try {
      request.files.add(
        await http.MultipartFile.fromPath(
          'file',
          validated.file.path,
          filename: validated.file.name,
        ),
      );
    } on FileSystemException {
      throw const ApiException(kind: ApiFailureKind.unavailable);
    }
    final bytes = await _sendAndRead(request);
    try {
      final json = _decodeObject(bytes);
      final status = json['status'];
      final overlay = json['overlay_png_base64'];
      if (status == 'skipped_not_tomato_leaf' ||
          status == 'skipped_uncertain_tomato_leaf') {
        final rejected = status == 'skipped_not_tomato_leaf';
        final expectedDetectorStatus = rejected ? 'rejected' : 'uncertain';
        if (json['tomato_leaf_detection_status'] != expectedDetectorStatus ||
            json['disease_prediction_status'] != 'not_run' ||
            json['disease_classification_performed'] != false ||
            !json.containsKey('overlay_png_base64') ||
            overlay != null) {
          throw const FormatException('Unexpected Grad-CAM skip response.');
        }
        return GradcamSkipped(
          rejected
              ? GradcamSkipReason.detectorRejected
              : GradcamSkipReason.detectorUncertain,
        );
      }
      if (status != 'generated' ||
          overlay is! String ||
          json['tomato_leaf_detection_status'] != 'accepted' ||
          !{'accepted', 'uncertain'}.contains(
            json['disease_prediction_status'],
          ) ||
          json['disease_classification_performed'] != true) {
        throw const FormatException('Unexpected Grad-CAM response.');
      }
      return GradcamGenerated(await decodeGradcamPng(overlay));
    } on FormatException {
      throw const ApiException(kind: ApiFailureKind.malformedResponse);
    }
  }

  Future<List<int>> _sendAndRead(http.BaseRequest request) async {
    try {
      // The client enforces the TCP/TLS connect timeout separately. This
      // response deadline includes upload plus CPU inference before headers.
      final response = await _client.send(request).timeout(timeouts.response);
      final bytes = await response.stream.toBytes().timeout(timeouts.response);
      if (response.statusCode < 200 || response.statusCode >= 300) {
        String? code;
        try {
          code = ApiError.fromJson(_decodeObject(bytes)).code;
        } on FormatException {
          // The status is sufficient to provide safe client-facing guidance.
        }
        throw ApiException(
          kind: ApiFailureKind.http,
          statusCode: response.statusCode,
          code: code,
        );
      }
      return bytes;
    } on ApiException {
      rethrow;
    } on TimeoutException {
      throw const ApiException(kind: ApiFailureKind.timeout);
    } on SocketException {
      throw const ApiException(kind: ApiFailureKind.unavailable);
    } on http.ClientException {
      throw const ApiException(kind: ApiFailureKind.unavailable);
    } on IOException {
      throw const ApiException(kind: ApiFailureKind.unavailable);
    }
  }

  Map<String, dynamic> _decodeObject(List<int> bytes) {
    final decoded = jsonDecode(utf8.decode(bytes));
    if (decoded is! Map<String, dynamic>) {
      throw const FormatException('Expected a JSON object.');
    }
    return decoded;
  }

  void close() => _client.close();
}

class _ProgressMultipartRequest extends http.MultipartRequest {
  _ProgressMultipartRequest(Uri url, {required this.onUploadComplete})
    : super('POST', url);

  final void Function() onUploadComplete;

  @override
  http.ByteStream finalize() {
    final body = super.finalize();
    return http.ByteStream(
      body.transform(
        StreamTransformer<List<int>, List<int>>.fromHandlers(
          handleData: (chunk, sink) => sink.add(chunk),
          handleError: (error, stackTrace, sink) =>
              sink.addError(error, stackTrace),
          handleDone: (sink) {
            onUploadComplete();
            sink.close();
          },
        ),
      ),
    );
  }
}
