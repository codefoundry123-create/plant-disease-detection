import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:image_picker/image_picker.dart';
import 'package:tomatocare_ai/models/prediction_response.dart';
import 'package:tomatocare_ai/models/selected_image.dart';
import 'package:tomatocare_ai/services/api/api_service.dart';
import 'package:tomatocare_ai/services/image/image_validator.dart';

class _MetadataReader implements ImageMetadataReader {
  @override
  Future<ImageDimensions> read(Uint8List encodedImage) async =>
      const ImageDimensions(2, 2);
}

class _MockClient extends http.BaseClient {
  _MockClient(this.handler);

  final Future<http.StreamedResponse> Function(http.BaseRequest request)
  handler;

  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) async {
    await request.finalize().drain<void>();
    return handler(request);
  }
}

http.StreamedResponse _jsonResponse(Object body, {int status = 200}) =>
    http.StreamedResponse(
      Stream<List<int>>.value(utf8.encode(jsonEncode(body))),
      status,
      headers: const {'content-type': 'application/json'},
    );

Map<String, Object?> _health({String status = 'ok', bool loaded = true}) => {
  'status': status,
  'models_loaded': loaded,
  'loaded_models': loaded
      ? ['tomato_leaf_detector', 'disease_classifier']
      : <String>[],
};

Map<String, Object?> _prediction({
  String detectorStatus = 'accepted',
  String diseaseStatus = 'accepted',
  String? label = 'early_blight',
}) {
  final acceptedDetector = detectorStatus == 'accepted';
  // The backend runs classification whenever the detector accepts the leaf.
  // For rejected or uncertain detector decisions it skips classification and
  // all classifier scores and labels must be absent.
  final ranClassifier = acceptedDetector;
  return {
    'tomato_leaf_detection': {
      'label': acceptedDetector ? 'tomato_leaf' : 'not_tomato_leaf',
      'probabilities': {'tomato_leaf': 0.92, 'not_tomato_leaf': 0.08},
    },
    'disease_classification_status': !acceptedDetector
        ? detectorStatus == 'rejected'
              ? 'skipped_not_tomato_leaf'
              : 'skipped_uncertain_tomato_leaf'
        : 'performed',
    'disease_classification_performed': ranClassifier,
    'disease_classification': ranClassifier
        ? {
            'label': label,
            'probabilities': {label!: 0.82, 'healthy': 0.18},
          }
        : null,
    'tomato_leaf_detection_status': detectorStatus,
    'tomato_leaf_detection_reason_code': 'detector_$detectorStatus',
    'tomato_leaf_detection_message': 'Detector status message.',
    'tomato_leaf_detection_raw_score': 0.91,
    'tomato_leaf_detection_calibrated_probabilities': {
      'tomato_leaf': 0.88,
      'not_tomato_leaf': 0.12,
    },
    'tomato_leaf_detection_calibrated_score': 0.88,
    'disease_prediction_status': acceptedDetector ? diseaseStatus : 'not_run',
    'disease_classification_reason_code': 'disease_$diseaseStatus',
    'disease_classification_message': 'Classifier status message.',
    'disease_classification_raw_score': ranClassifier ? 0.82 : null,
    'disease_classification_calibrated_probabilities': ranClassifier
        ? {label!: 0.74, 'healthy': 0.26}
        : null,
    'disease_classification_calibrated_score': ranClassifier ? 0.74 : null,
    'disease_classification_confidence_threshold': ranClassifier ? 0.6 : null,
    'disease_prediction_is_tentative': diseaseStatus == 'uncertain',
  };
}

void main() {
  test('Grad-CAM decoder accepts a PNG and rejects invalid payloads', () async {
    const png =
        'iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEklEQVR4nGPUzbNhYGBgYgADAAovANspB1CaAAAAAElFTkSuQmCC';
    expect((await decodeGradcamPng(png)).take(8), [
      137,
      80,
      78,
      71,
      13,
      10,
      26,
      10,
    ]);
    for (final value in [
      '',
      'not base64',
      base64Encode([1, 2, 3]),
    ]) {
      await expectLater(decodeGradcamPng(value), throwsFormatException);
    }
  });

  test(
    'Grad-CAM eligibility requires accepted detector and disease decisions',
    () {
      PredictionResponse parse(Map<String, Object?> json) =>
          PredictionResponse.fromJson(json);
      expect(isGradcamEligible(parse(_prediction())), isTrue);
      expect(
        isGradcamEligible(parse(_prediction(detectorStatus: 'rejected'))),
        isFalse,
      );
      expect(
        isGradcamEligible(parse(_prediction(detectorStatus: 'uncertain'))),
        isFalse,
      );
      expect(
        isGradcamEligible(parse(_prediction(diseaseStatus: 'uncertain'))),
        isFalse,
      );
    },
  );

  late Directory temporaryDirectory;
  late SelectedImage image;
  late ImageValidator validator;

  setUp(() async {
    temporaryDirectory = await Directory.systemTemp.createTemp(
      'tomatocare-api-',
    );
    final file = File(
      '${temporaryDirectory.path}${Platform.pathSeparator}leaf.png',
    );
    await file.writeAsBytes([137, 80, 78, 71, 13, 10, 26, 10, 1], flush: true);
    validator = ImageValidator(metadataReader: _MetadataReader());
    image = SelectedImage(
      file: XFile(file.path),
      sizeBytes: 9,
      width: 2,
      height: 2,
      format: SupportedImageFormat.png,
    );
  });

  tearDown(() async {
    await temporaryDirectory.delete(recursive: true);
  });

  HttpApiService serviceFor(
    Future<http.StreamedResponse> Function(http.BaseRequest) handler, {
    ApiTimeouts timeouts = const ApiTimeouts(),
  }) => HttpApiService(
    baseUri: Uri.parse('http://localhost:8000/api'),
    client: _MockClient(handler),
    validator: validator,
    timeouts: timeouts,
  );

  test('gradcam posts revalidated image in multipart field file', () async {
    const png =
        'iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEklEQVR4nGPUzbNhYGBgYgADAAovANspB1CaAAAAAElFTkSuQmCC';
    http.BaseRequest? captured;
    final service = serviceFor((request) async {
      captured = request;
      return _jsonResponse({
        'status': 'generated',
        'overlay_png_base64': png,
        'tomato_leaf_detection_status': 'accepted',
        'disease_prediction_status': 'accepted',
        'disease_classification_performed': true,
      });
    });
    final prediction = PredictionResponse.fromJson(_prediction());
    final result = await service.gradcam(image, prediction);
    expect(captured, isA<http.MultipartRequest>());
    expect((captured! as http.MultipartRequest).url.path, '/api/v1/gradcam');
    expect((captured! as http.MultipartRequest).files.single.field, 'file');
    expect(result, isA<GradcamGenerated>());
    expect((result as GradcamGenerated).overlay, isNotEmpty);
    service.close();
  });

  test('Grad-CAM maps both intentional skip responses to typed reasons', () async {
    for (final scenario in [
      (
        status: 'skipped_not_tomato_leaf',
        detector: 'rejected',
        reason: GradcamSkipReason.detectorRejected,
      ),
      (
        status: 'skipped_uncertain_tomato_leaf',
        detector: 'uncertain',
        reason: GradcamSkipReason.detectorUncertain,
      ),
    ]) {
      final service = serviceFor(
        (_) async => _jsonResponse({
          'status': scenario.status,
          'tomato_leaf_detection_status': scenario.detector,
          'disease_prediction_status': 'not_run',
          'disease_classification_performed': false,
          'overlay_png_base64': null,
        }),
      );
      final result = await service.gradcam(
        image,
        PredictionResponse.fromJson(_prediction()),
      );
      expect(result, isA<GradcamSkipped>());
      expect((result as GradcamSkipped).reason, scenario.reason);
      service.close();
    }
  });

  test('ineligible predictions skip the Grad-CAM HTTP request', () async {
    var requestCount = 0;
    final service = serviceFor((_) async {
      requestCount++;
      return _jsonResponse({});
    });
    for (final result in [
      _prediction(detectorStatus: 'rejected'),
      _prediction(detectorStatus: 'uncertain'),
      _prediction(diseaseStatus: 'uncertain'),
    ]) {
      final gradcamResult = await service.gradcam(
        image,
        PredictionResponse.fromJson(result),
      );
      expect(gradcamResult, isA<GradcamSkipped>());
      expect(
        (gradcamResult as GradcamSkipped).reason,
        GradcamSkipReason.predictionIneligible,
      );
    }
    expect(requestCount, 0);
    service.close();
  });

  test('Grad-CAM HTTP and malformed payload failures are safe API errors', () async {
    final prediction = PredictionResponse.fromJson(_prediction());
    final httpFailure = serviceFor(
      (_) async => _jsonResponse({'error': {'code': 'private'}}, status: 503),
    );
    await expectLater(
      httpFailure.gradcam(image, prediction),
      throwsA(isA<ApiException>().having(
        (error) => error.kind,
        'kind',
        ApiFailureKind.http,
      )),
    );
    httpFailure.close();

    for (final body in [
      <String, Object?>{'unexpected': true},
      <String, Object?>{
        'status': 'generated',
        'overlay_png_base64': 'not base64!',
        'tomato_leaf_detection_status': 'accepted',
        'disease_prediction_status': 'accepted',
        'disease_classification_performed': true,
      },
      <String, Object?>{
        'status': 'generated',
        'overlay_png_base64': base64Encode([1, 2, 3]),
        'tomato_leaf_detection_status': 'accepted',
        'disease_prediction_status': 'accepted',
        'disease_classification_performed': true,
      },
    ]) {
      final malformed = serviceFor((_) async => _jsonResponse(body));
      await expectLater(
        malformed.gradcam(image, prediction),
        throwsA(isA<ApiException>().having(
          (error) => error.kind,
          'kind',
          ApiFailureKind.malformedResponse,
        )),
      );
      malformed.close();
    }
  });

  test('Grad-CAM transport failures and timeouts are mapped safely', () async {
    final prediction = PredictionResponse.fromJson(_prediction());
    final unavailable = serviceFor(
      (_) async => throw const SocketException('offline'),
    );
    await expectLater(
      unavailable.gradcam(image, prediction),
      throwsA(isA<ApiException>().having(
        (error) => error.kind,
        'kind',
        ApiFailureKind.unavailable,
      )),
    );
    unavailable.close();

    final hanging = Completer<http.StreamedResponse>();
    final timedOut = serviceFor(
      (_) => hanging.future,
      timeouts: const ApiTimeouts(
        connection: Duration(milliseconds: 10),
        response: Duration(milliseconds: 10),
      ),
    );
    await expectLater(
      timedOut.gradcam(image, prediction),
      throwsA(isA<ApiException>().having(
        (error) => error.kind,
        'kind',
        ApiFailureKind.timeout,
      )),
    );
    timedOut.close();
  });

  test(
    'health and readiness parse the actual backend response fields',
    () async {
      final service = serviceFor((request) async {
        expect(request.url.path, endsWith('/health'));
        return _jsonResponse(_health());
      });
      expect((await service.health()).loadedModels, [
        'tomato_leaf_detector',
        'disease_classifier',
      ]);

      final readinessService = serviceFor((request) async {
        expect(request.url.path, endsWith('/ready'));
        return _jsonResponse(_health());
      });
      expect((await readinessService.readiness()).status, 'ok');
      final startingService = serviceFor(
        (_) async => _jsonResponse(_health(status: 'not_ready', loaded: false)),
      );
      final starting = await startingService.health();
      expect(starting.status, 'not_ready');
      expect(starting.modelsLoaded, isFalse);
      service.close();
      readinessService.close();
      startingService.close();
    },
  );

  test(
    'predict sends one multipart file using the exact `file` field',
    () async {
      http.BaseRequest? captured;
      final progress = <PredictionProgress>[];
      final service = serviceFor((request) async {
        captured = request;
        return _jsonResponse(_prediction());
      });
      final response = await service.predict(image, onProgress: progress.add);
      expect(captured, isA<http.MultipartRequest>());
      expect((captured! as http.MultipartRequest).files, hasLength(1));
      expect((captured! as http.MultipartRequest).files.single.field, 'file');
      expect(response.tomatoLeafDetectionStatus, 'accepted');
      expect(response.diseaseClassification?.label, 'early_blight');
      expect(response.tomatoLeafDetectionRawScore, 0.91);
      expect(response.tomatoLeafDetectionCalibratedScore, 0.88);
      expect(progress, [
        PredictionProgress.validating,
        PredictionProgress.uploading,
        PredictionProgress.analyzing,
      ]);
      service.close();
    },
  );

  test(
    'parses healthy, detector rejected, detector uncertain and disease uncertain states',
    () async {
      for (final input in [
        _prediction(label: 'healthy'),
        _prediction(detectorStatus: 'rejected'),
        _prediction(detectorStatus: 'uncertain'),
        _prediction(diseaseStatus: 'uncertain'),
      ]) {
        final service = serviceFor((_) async => _jsonResponse(input));
        final result = await service.predict(image);
        if (input['tomato_leaf_detection_status'] != 'accepted') {
          expect(result.diseaseClassification, isNull);
          expect(result.diseasePredictionStatus, 'not_run');
        } else if (input['disease_prediction_status'] == 'uncertain') {
          expect(result.diseasePredictionIsTentative, isTrue);
        } else if ((input['disease_classification'] as Map)['label'] ==
            'healthy') {
          expect(result.diseaseClassification?.label, 'healthy');
        }
        service.close();
      }
    },
  );

  test('returns readiness unavailable as a typed HTTP error', () async {
    final service = serviceFor(
      (_) async => _jsonResponse({
        'error': {
          'code': 'service_not_ready',
          'message': 'Models are not ready.',
        },
      }, status: 503),
    );
    await expectLater(
      service.readiness(),
      throwsA(
        isA<ApiException>()
            .having((error) => error.statusCode, 'status', 503)
            .having((error) => error.code, 'code', 'service_not_ready'),
      ),
    );
    service.close();
  });

  test('maps HTTP failures without showing backend messages', () async {
    for (final status in [400, 413, 415, 422, 500, 503]) {
      final service = serviceFor(
        (_) async => _jsonResponse({
          'error': {
            'code': 'private_code',
            'message': 'internal path traceback',
          },
        }, status: status),
      );
      try {
        await service.predict(image);
        fail('Expected HTTP $status to fail.');
      } on ApiException catch (error) {
        expect(error.statusCode, status);
        expect(error.userMessage, isNot(contains('traceback')));
        expect(error.userMessage, isNot(contains('private_code')));
      }
      service.close();
    }
  });

  test('rejects malformed health and prediction responses', () async {
    final malformedHealth = serviceFor(
      (_) async => _jsonResponse({'status': 'ready'}),
    );
    await expectLater(
      malformedHealth.health(),
      throwsA(
        isA<ApiException>().having(
          (error) => error.kind,
          'kind',
          ApiFailureKind.malformedResponse,
        ),
      ),
    );
    malformedHealth.close();

    final malformedPrediction = serviceFor(
      (_) async => _jsonResponse({'unexpected': true}),
    );
    await expectLater(
      malformedPrediction.predict(image),
      throwsA(
        isA<ApiException>().having(
          (error) => error.kind,
          'kind',
          ApiFailureKind.malformedResponse,
        ),
      ),
    );
    malformedPrediction.close();

    final inconsistent = _prediction(detectorStatus: 'rejected')
      ..['disease_classification'] = {
        'label': 'early_blight',
        'probabilities': {'early_blight': 0.8},
      };
    final inconsistentPrediction = serviceFor(
      (_) async => _jsonResponse(inconsistent),
    );
    await expectLater(
      inconsistentPrediction.predict(image),
      throwsA(
        isA<ApiException>().having(
          (error) => error.kind,
          'kind',
          ApiFailureKind.malformedResponse,
        ),
      ),
    );
    inconsistentPrediction.close();
  });

  test('maps connection failure and timeout to safe errors', () async {
    final unavailable = serviceFor(
      (_) async => throw const SocketException('offline'),
    );
    await expectLater(
      unavailable.health(),
      throwsA(
        isA<ApiException>().having(
          (error) => error.kind,
          'kind',
          ApiFailureKind.unavailable,
        ),
      ),
    );
    unavailable.close();

    final hanging = Completer<http.StreamedResponse>();
    final timedOut = serviceFor(
      (_) => hanging.future,
      timeouts: const ApiTimeouts(
        connection: Duration(milliseconds: 10),
        response: Duration(milliseconds: 10),
      ),
    );
    await expectLater(
      timedOut.health(),
      throwsA(
        isA<ApiException>().having(
          (error) => error.kind,
          'kind',
          ApiFailureKind.timeout,
        ),
      ),
    );
    timedOut.close();
  });

  test('revalidates the selected image before making a request', () async {
    var requestCount = 0;
    final service = serviceFor((_) async {
      requestCount++;
      return _jsonResponse(_prediction());
    });
    final file = File(image.file.path);
    await file.writeAsBytes(
      List<int>.filled(ImageValidator.maxFileBytes + 1, 1),
    );
    await expectLater(
      service.predict(image),
      throwsA(isA<ImageSelectionException>()),
    );
    expect(requestCount, 0);
    service.close();
  });
}
