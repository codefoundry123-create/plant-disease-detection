import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:tomatocare_ai/models/prediction_response.dart';
import 'package:tomatocare_ai/screens/prediction_result_screen.dart';
import 'package:tomatocare_ai/theme/app_theme.dart';

PredictionResponse _response({
  String detector = 'accepted',
  String disease = 'accepted',
  String label = 'early_blight',
}) => PredictionResponse.fromJson({
  'tomato_leaf_detection': {
    'label': detector == 'accepted' ? 'tomato_leaf' : 'not_tomato_leaf',
    'probabilities': {'tomato_leaf': 0.84, 'not_tomato_leaf': 0.16},
  },
  'disease_classification_status': detector == 'accepted'
      ? 'performed'
      : detector == 'rejected'
      ? 'skipped_not_tomato_leaf'
      : 'skipped_uncertain_tomato_leaf',
  'disease_classification_performed': detector == 'accepted',
  'disease_classification': detector == 'accepted'
      ? {
          'label': label,
          'probabilities': {label: 0.84},
        }
      : null,
  'tomato_leaf_detection_status': detector,
  'tomato_leaf_detection_reason_code': 'detector_$detector',
  'tomato_leaf_detection_message': 'Tomato leaf check message.',
  'tomato_leaf_detection_raw_score': 0.86,
  'tomato_leaf_detection_calibrated_probabilities': {'tomato_leaf': 0.81},
  'tomato_leaf_detection_calibrated_score': 0.81,
  'disease_prediction_status': detector == 'accepted' ? disease : 'not_run',
  'disease_classification_reason_code': 'disease_$disease',
  'disease_classification_message': 'Disease check message.',
  'disease_classification_raw_score': detector == 'accepted' ? 0.84 : null,
  'disease_classification_calibrated_probabilities': detector == 'accepted'
      ? {label: 0.71}
      : null,
  'disease_classification_calibrated_score': detector == 'accepted'
      ? 0.71
      : null,
  'disease_classification_confidence_threshold': detector == 'accepted'
      ? 0.6
      : null,
  'disease_prediction_is_tentative': disease == 'uncertain',
});

void main() {
  Future<void> show(WidgetTester tester, PredictionResponse response) async {
    await tester.pumpWidget(
      MaterialApp(
        theme: AppTheme.light,
        home: PredictionResultScreen(result: response),
      ),
    );
    await tester.pumpAndSettle();
  }

  testWidgets('never presents a disease result after detector rejection', (
    tester,
  ) async {
    await show(tester, _response(detector: 'rejected'));
    expect(find.text('This may not be a tomato leaf'), findsOneWidget);
    expect(
      find.text(
        'The disease check was skipped because this image was not accepted as a tomato leaf.',
      ),
      findsOneWidget,
    );
    expect(find.text('Disease check'), findsNothing);
    expect(find.text('early_blight'), findsNothing);
  });

  testWidgets('shows detector uncertainty without a disease result', (
    tester,
  ) async {
    await show(tester, _response(detector: 'uncertain'));
    expect(find.text('We could not confirm the leaf'), findsOneWidget);
    expect(find.text('Disease check'), findsNothing);
  });

  testWidgets('labels uncertain disease output as a possible class', (
    tester,
  ) async {
    await show(tester, _response(disease: 'uncertain'));
    expect(find.text('The result is uncertain'), findsOneWidget);
    expect(find.text('Possible result: early_blight'), findsOneWidget);
    expect(find.textContaining('possible class'), findsOneWidget);
  });

  testWidgets('clearly identifies an accepted healthy leaf', (tester) async {
    await show(tester, _response(label: 'healthy'));
    expect(find.text('Healthy tomato leaf'), findsOneWidget);
    expect(find.text('healthy'), findsOneWidget);
  });
}
