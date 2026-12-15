import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image_picker/image_picker.dart';
import 'package:tomatocare_ai/models/health_status.dart';
import 'package:tomatocare_ai/models/prediction_response.dart';
import 'package:tomatocare_ai/models/selected_image.dart';
import 'package:tomatocare_ai/screens/image_selection_screen.dart';
import 'package:tomatocare_ai/screens/prediction_result_screen.dart';
import 'package:tomatocare_ai/services/api/api_service.dart';
import 'package:tomatocare_ai/services/image/image_selection_service.dart';
import 'package:tomatocare_ai/theme/app_theme.dart';

const _png =
    'iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEklEQVR4nGPUzbNhYGBgYgADAAovANspB1CaAAAAAElFTkSuQmCC';

class _SelectionService implements ImageSelectionService {
  _SelectionService(this.image);
  final SelectedImage image;

  @override
  Future<SelectedImage?> chooseImage(ImageSelectionSource source) async =>
      image;

  @override
  Future<SelectedImage?> recoverInterruptedSelection() async => null;

  @override
  Future<bool> openAppSettings() async => true;
}

class _Api implements ApiService {
  @override
  Uri get baseUri => Uri.parse('http://localhost:8000');
  final response = Completer<PredictionResponse>();
  int calls = 0;
  int gradcamCalls = 0;
  Future<GradcamResult> Function(SelectedImage, PredictionResponse)
  gradcamHandler = (_, _) async => GradcamGenerated(base64Decode(_png));
  @override
  Future<GradcamResult> gradcam(
    SelectedImage image,
    PredictionResponse prediction,
  ) {
    gradcamCalls++;
    return gradcamHandler(image, prediction);
  }

  @override
  Future<HealthStatus> health() async => const HealthStatus(
    status: 'ok',
    modelsLoaded: true,
    loadedModels: ['tomato_leaf_detector', 'disease_classifier'],
  );

  @override
  Future<HealthStatus> readiness() => health();

  @override
  Future<PredictionResponse> predict(
    SelectedImage image, {
    void Function(PredictionProgress progress)? onProgress,
  }) {
    calls++;
    onProgress?.call(PredictionProgress.uploading);
    return response.future;
  }
}

PredictionResponse _acceptedResult() => PredictionResponse.fromJson({
  'tomato_leaf_detection': {
    'label': 'tomato_leaf',
    'probabilities': {'tomato_leaf': 0.91, 'not_tomato_leaf': 0.09},
  },
  'disease_classification_status': 'performed',
  'disease_classification_performed': true,
  'disease_classification': {
    'label': 'early_blight',
    'probabilities': {'early_blight': 0.82},
  },
  'tomato_leaf_detection_status': 'accepted',
  'tomato_leaf_detection_reason_code': 'detector_accepted',
  'tomato_leaf_detection_message': 'Tomato leaf accepted.',
  'tomato_leaf_detection_raw_score': 0.91,
  'tomato_leaf_detection_calibrated_probabilities': {'tomato_leaf': 0.88},
  'tomato_leaf_detection_calibrated_score': 0.88,
  'disease_prediction_status': 'accepted',
  'disease_classification_reason_code': 'disease_accepted',
  'disease_classification_message': 'Prediction accepted.',
  'disease_classification_raw_score': 0.82,
  'disease_classification_calibrated_probabilities': {'early_blight': 0.74},
  'disease_classification_calibrated_score': 0.74,
  'disease_classification_confidence_threshold': 0.6,
  'disease_prediction_is_tentative': false,
});

Future<(Directory, SelectedImage, Uint8List)> _createSelectedImage(
  WidgetTester tester,
) async {
  final directory = (await tester.runAsync(
    () => Directory.systemTemp.createTemp('tomatocare-flow-'),
  ))!;
  final file = File('${directory.path}${Platform.pathSeparator}leaf.png');
  final pngBytes = base64Decode(_png);
  await tester.runAsync(() => file.writeAsBytes(pngBytes));
  return (
    directory,
    SelectedImage(
      file: XFile(file.path),
      sizeBytes: pngBytes.length,
      width: 2,
      height: 2,
      format: SupportedImageFormat.png,
    ),
    pngBytes,
  );
}

Future<void> _openSelectionAndSubmit(
  WidgetTester tester,
  SelectedImage image,
  Uint8List pngBytes,
  _Api api,
) async {
  await tester.pumpWidget(
    MaterialApp(
      theme: AppTheme.light,
      home: ImageSelectionScreen(
        selectionService: _SelectionService(image),
        apiService: api,
        previewImageProvider: (_) => MemoryImage(pngBytes),
      ),
    ),
  );
  await tester.pumpAndSettle(
    const Duration(milliseconds: 100),
    EnginePhase.sendSemanticsUpdate,
    const Duration(seconds: 2),
  );
  await tester.tap(find.text('Gallery'));
  await tester.pumpAndSettle(
    const Duration(milliseconds: 100),
    EnginePhase.sendSemanticsUpdate,
    const Duration(seconds: 2),
  );
  await tester.ensureVisible(find.text('Analyze leaf'));
  await tester.pumpAndSettle(
    const Duration(milliseconds: 100),
    EnginePhase.sendSemanticsUpdate,
    const Duration(seconds: 2),
  );
  await tester.tap(find.text('Analyze leaf'));
  await tester.pump();
}

void main() {
  testWidgets('Grad-CAM retry preserves prediction without rerunning predict', (
    tester,
  ) async {
    final (directory, image, pngBytes) = await _createSelectedImage(tester);
    addTearDown(() => tester.runAsync(() => directory.delete(recursive: true)));
    final firstGradcam = Completer<GradcamResult>();
    final secondGradcam = Completer<GradcamResult>();
    var gradcamAttempt = 0;
    final api = _Api()
      ..gradcamHandler = (_, _) {
        gradcamAttempt++;
        return gradcamAttempt == 1 ? firstGradcam.future : secondGradcam.future;
      };

    await _openSelectionAndSubmit(tester, image, pngBytes, api);
    expect(api.calls, 1);
    expect(find.textContaining('Uploading your photo'), findsOneWidget);

    api.response.complete(_acceptedResult());
    await tester.pump(const Duration(milliseconds: 500));
    await tester.pump(const Duration(milliseconds: 100));
    expect(api.gradcamCalls, 1);
    expect(find.text('Analysis result'), findsOneWidget);
    expect(find.text('early_blight'), findsOneWidget);

    firstGradcam.completeError(Exception('offline'));
    await tester.pump(const Duration(milliseconds: 100));
    await tester.pump(const Duration(milliseconds: 100));
    expect(
      find.text('AI visualization is unavailable. Your disease result is unchanged.'),
      findsOneWidget,
    );
    await tester.tap(find.text('Retry visualization'));
    await tester.pump();
    expect(api.gradcamCalls, 2);
    secondGradcam.complete(GradcamGenerated(Uint8List.fromList(pngBytes)));
    await tester.pump(const Duration(milliseconds: 100));
    await tester.pump(const Duration(milliseconds: 500));

    expect(api.gradcamCalls, 2);
    expect(api.calls, 1);
    expect(find.text('early_blight'), findsOneWidget);
    expect(find.text('Retry visualization'), findsNothing);
    expect(find.text('AI visualization'), findsOneWidget);
  });

  testWidgets('intentional Grad-CAM skips show information without retry', (
    tester,
  ) async {
    for (final scenario in [
      (
        reason: GradcamSkipReason.detectorRejected,
        message:
            'The visualization was skipped because the image was not confirmed as a tomato leaf. Your disease result is unchanged.',
      ),
      (
        reason: GradcamSkipReason.detectorUncertain,
        message:
            'The visualization was skipped because the tomato leaf check was uncertain. Your disease result is unchanged.',
      ),
    ]) {
      final (directory, image, pngBytes) = await _createSelectedImage(tester);
      addTearDown(
        () => tester.runAsync(() => directory.delete(recursive: true)),
      );
      final api = _Api()
        ..gradcamHandler = (_, _) async => GradcamSkipped(scenario.reason);
      await tester.pumpWidget(
        MaterialApp(
          theme: AppTheme.light,
          home: PredictionResultScreen(
            result: _acceptedResult(),
            image: image,
            apiService: api,
            previewImageProvider: MemoryImage(pngBytes),
          ),
        ),
      );
      await tester.pump(const Duration(milliseconds: 100));
      await tester.pump(const Duration(milliseconds: 100));

      expect(find.text(scenario.message), findsOneWidget);
      expect(find.text('early_blight'), findsOneWidget);
      expect(find.text('AI visualization'), findsNothing);
      expect(find.text('Retry visualization'), findsNothing);
      expect(api.gradcamCalls, 1);
      await tester.pumpWidget(const SizedBox.shrink());
    }
  });

  testWidgets('guards duplicate requests and shows successful result', (
    tester,
  ) async {
    final (directory, image, pngBytes) = await _createSelectedImage(tester);
    addTearDown(() => tester.runAsync(() => directory.delete(recursive: true)));
    final api = _Api();
    final pendingGradcam = Completer<GradcamResult>();
    api.gradcamHandler = (_, _) => pendingGradcam.future;
    final selectionScreen = ImageSelectionScreen(
      selectionService: _SelectionService(image),
      apiService: api,
      previewImageProvider: (_) => MemoryImage(pngBytes),
    );
    await tester.pumpWidget(
      MaterialApp(
        theme: AppTheme.light,
        home: selectionScreen,
      ),
    );
    await tester.pumpAndSettle(
      const Duration(milliseconds: 100),
      EnginePhase.sendSemanticsUpdate,
      const Duration(seconds: 2),
    );
    await tester.tap(find.text('Gallery'));
    await tester.pumpAndSettle(
      const Duration(milliseconds: 100),
      EnginePhase.sendSemanticsUpdate,
      const Duration(seconds: 2),
    );
    await tester.ensureVisible(find.text('Analyze leaf'));
    await tester.pumpAndSettle(
      const Duration(milliseconds: 100),
      EnginePhase.sendSemanticsUpdate,
      const Duration(seconds: 2),
    );

    await tester.tap(find.text('Analyze leaf'));
    await tester.pump();
    await tester.tap(find.text('Analyze leaf'), warnIfMissed: false);
    expect(api.calls, 1);
    expect(find.textContaining('Uploading your photo'), findsOneWidget);

    api.response.complete(_acceptedResult());
    await tester.pump(const Duration(milliseconds: 500));
    await tester.pump(const Duration(milliseconds: 100));
    expect(api.gradcamCalls, 1);

    // Rebuilding the result route's parent while the request is pending must
    // not cause the result screen to issue another Grad-CAM request.
    await tester.pumpWidget(
      MaterialApp(theme: AppTheme.light, home: selectionScreen),
    );
    await tester.pump(const Duration(milliseconds: 100));
    expect(api.gradcamCalls, 1);
    expect(api.calls, 1);

    pendingGradcam.complete(
      GradcamGenerated(Uint8List.fromList(pngBytes)),
    );
    await tester.pump(const Duration(milliseconds: 100));
    await tester.pump(const Duration(milliseconds: 500));
    expect(find.text('Analysis result'), findsOneWidget);
    expect(find.text('early_blight'), findsOneWidget);
    expect(find.textContaining('do not guarantee'), findsOneWidget);
    expect(find.text('Original photo'), findsOneWidget);
    expect(find.text('AI visualization'), findsOneWidget);
    expect(find.textContaining('not confirmed disease locations'), findsOneWidget);
    expect(api.gradcamCalls, 1);
  });
}
