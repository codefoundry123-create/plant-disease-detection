/// Typed representation of FastAPI's `/v1/predict` response.
class PredictionResponse {
  const PredictionResponse({
    required this.tomatoLeafDetection,
    required this.diseaseClassificationStatus,
    required this.diseaseClassificationPerformed,
    required this.diseaseClassification,
    required this.tomatoLeafDetectionStatus,
    required this.tomatoLeafDetectionReasonCode,
    required this.tomatoLeafDetectionMessage,
    required this.tomatoLeafDetectionRawScore,
    required this.tomatoLeafDetectionCalibratedProbabilities,
    required this.tomatoLeafDetectionCalibratedScore,
    required this.diseasePredictionStatus,
    required this.diseaseClassificationReasonCode,
    required this.diseaseClassificationMessage,
    required this.diseaseClassificationRawScore,
    required this.diseaseClassificationCalibratedProbabilities,
    required this.diseaseClassificationCalibratedScore,
    required this.diseaseClassificationConfidenceThreshold,
    required this.diseasePredictionIsTentative,
  });

  final ModelPrediction tomatoLeafDetection;
  final String diseaseClassificationStatus;
  final bool diseaseClassificationPerformed;
  final ModelPrediction? diseaseClassification;
  final String tomatoLeafDetectionStatus;
  final String tomatoLeafDetectionReasonCode;
  final String tomatoLeafDetectionMessage;
  final double tomatoLeafDetectionRawScore;
  final Map<String, double> tomatoLeafDetectionCalibratedProbabilities;
  final double tomatoLeafDetectionCalibratedScore;
  final String diseasePredictionStatus;
  final String diseaseClassificationReasonCode;
  final String diseaseClassificationMessage;
  final double? diseaseClassificationRawScore;
  final Map<String, double>? diseaseClassificationCalibratedProbabilities;
  final double? diseaseClassificationCalibratedScore;
  final double? diseaseClassificationConfidenceThreshold;
  final bool diseasePredictionIsTentative;

  factory PredictionResponse.fromJson(Map<String, dynamic> json) {
    final detectorStatus = _string(json, 'tomato_leaf_detection_status');
    final classifierStatus = _string(json, 'disease_classification_status');
    final diseaseStatus = _string(json, 'disease_prediction_status');
    if (!{'accepted', 'rejected', 'uncertain'}.contains(detectorStatus) ||
        !{
          'performed',
          'skipped_not_tomato_leaf',
          'skipped_uncertain_tomato_leaf',
        }.contains(classifierStatus) ||
        !{'not_run', 'accepted', 'uncertain'}.contains(diseaseStatus)) {
      throw const FormatException('Invalid TomatoCare prediction status.');
    }

    final detector = json['tomato_leaf_detection'];
    final disease = json['disease_classification'];
    if (detector is! Map<String, dynamic> ||
        (disease != null && disease is! Map<String, dynamic>)) {
      throw const FormatException('Invalid TomatoCare prediction response.');
    }
    final response = PredictionResponse(
      tomatoLeafDetection: ModelPrediction.fromJson(detector),
      diseaseClassificationStatus: classifierStatus,
      diseaseClassificationPerformed: _bool(
        json,
        'disease_classification_performed',
      ),
      diseaseClassification: disease == null
          ? null
          : ModelPrediction.fromJson(disease as Map<String, dynamic>),
      tomatoLeafDetectionStatus: detectorStatus,
      tomatoLeafDetectionReasonCode: _string(
        json,
        'tomato_leaf_detection_reason_code',
      ),
      tomatoLeafDetectionMessage: _string(
        json,
        'tomato_leaf_detection_message',
      ),
      tomatoLeafDetectionRawScore: _number(
        json,
        'tomato_leaf_detection_raw_score',
      ),
      tomatoLeafDetectionCalibratedProbabilities: _numberMap(
        json,
        'tomato_leaf_detection_calibrated_probabilities',
      ),
      tomatoLeafDetectionCalibratedScore: _number(
        json,
        'tomato_leaf_detection_calibrated_score',
      ),
      diseasePredictionStatus: diseaseStatus,
      diseaseClassificationReasonCode: _string(
        json,
        'disease_classification_reason_code',
      ),
      diseaseClassificationMessage: _string(
        json,
        'disease_classification_message',
      ),
      diseaseClassificationRawScore: _nullableNumber(
        json,
        'disease_classification_raw_score',
      ),
      diseaseClassificationCalibratedProbabilities: _nullableNumberMap(
        json,
        'disease_classification_calibrated_probabilities',
      ),
      diseaseClassificationCalibratedScore: _nullableNumber(
        json,
        'disease_classification_calibrated_score',
      ),
      diseaseClassificationConfidenceThreshold: _nullableNumber(
        json,
        'disease_classification_confidence_threshold',
      ),
      diseasePredictionIsTentative: _bool(
        json,
        'disease_prediction_is_tentative',
      ),
    );
    response._validateDecisionConsistency();
    return response;
  }

  void _validateDecisionConsistency() {
    if (tomatoLeafDetectionStatus != 'accepted') {
      final expectedSkip = tomatoLeafDetectionStatus == 'rejected'
          ? 'skipped_not_tomato_leaf'
          : 'skipped_uncertain_tomato_leaf';
      if (diseaseClassificationStatus != expectedSkip ||
          diseaseClassificationPerformed ||
          diseaseClassification != null ||
          diseasePredictionStatus != 'not_run' ||
          diseaseClassificationRawScore != null ||
          diseaseClassificationCalibratedProbabilities != null ||
          diseaseClassificationCalibratedScore != null ||
          diseaseClassificationConfidenceThreshold != null ||
          diseasePredictionIsTentative) {
        throw const FormatException(
          'Inconsistent TomatoCare decision response.',
        );
      }
      return;
    }

    if (diseaseClassificationStatus != 'performed' ||
        !diseaseClassificationPerformed ||
        diseaseClassification == null ||
        diseasePredictionStatus == 'not_run' ||
        diseaseClassificationRawScore == null ||
        diseaseClassificationCalibratedProbabilities == null ||
        diseaseClassificationCalibratedScore == null ||
        diseaseClassificationConfidenceThreshold == null ||
        diseasePredictionIsTentative !=
            (diseasePredictionStatus == 'uncertain')) {
      throw const FormatException('Inconsistent TomatoCare decision response.');
    }
  }
}

class ModelPrediction {
  const ModelPrediction({required this.label, required this.probabilities});

  final String label;
  final Map<String, double> probabilities;

  factory ModelPrediction.fromJson(Map<String, dynamic> json) =>
      ModelPrediction(
        label: _string(json, 'label'),
        probabilities: _numberMap(json, 'probabilities'),
      );
}

String _string(Map<String, dynamic> json, String key) {
  final value = json[key];
  if (value is! String) throw FormatException('Invalid prediction field: $key');
  return value;
}

bool _bool(Map<String, dynamic> json, String key) {
  final value = json[key];
  if (value is! bool) throw FormatException('Invalid prediction field: $key');
  return value;
}

double _number(Map<String, dynamic> json, String key) {
  final value = json[key];
  if (value is! num || !value.isFinite) {
    throw FormatException('Invalid prediction field: $key');
  }
  return value.toDouble();
}

double? _nullableNumber(Map<String, dynamic> json, String key) {
  final value = json[key];
  if (value == null) return null;
  if (value is! num || !value.isFinite) {
    throw FormatException('Invalid prediction field: $key');
  }
  return value.toDouble();
}

Map<String, double> _numberMap(Map<String, dynamic> json, String key) {
  final value = json[key];
  if (value is! Map<String, dynamic> ||
      value.values.any((score) => score is! num || !score.isFinite)) {
    throw FormatException('Invalid prediction field: $key');
  }
  return Map.unmodifiable(
    value.map((name, score) => MapEntry(name, (score as num).toDouble())),
  );
}

Map<String, double>? _nullableNumberMap(Map<String, dynamic> json, String key) {
  if (json[key] == null) return null;
  return _numberMap(json, key);
}
