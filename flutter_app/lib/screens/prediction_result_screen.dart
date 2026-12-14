import 'package:flutter/material.dart';

import '../models/prediction_response.dart';
import '../theme/app_theme.dart';

class PredictionResultScreen extends StatelessWidget {
  const PredictionResultScreen({super.key, required this.result});

  final PredictionResponse result;

  @override
  Widget build(BuildContext context) {
    final rejected = result.tomatoLeafDetectionStatus == 'rejected';
    final detectorUncertain = result.tomatoLeafDetectionStatus == 'uncertain';
    final diseaseUncertain = result.diseasePredictionStatus == 'uncertain';
    final healthy =
        result.diseasePredictionStatus == 'accepted' &&
        result.diseaseClassification?.label.toLowerCase() == 'healthy';

    final title = rejected
        ? 'This may not be a tomato leaf'
        : detectorUncertain
        ? 'We could not confirm the leaf'
        : diseaseUncertain
        ? 'The result is uncertain'
        : healthy
        ? 'Healthy tomato leaf'
        : 'Analysis complete';
    final icon = rejected || detectorUncertain
        ? Icons.help_outline_rounded
        : diseaseUncertain
        ? Icons.info_outline_rounded
        : healthy
        ? Icons.eco_outlined
        : Icons.biotech_outlined;

    return Scaffold(
      appBar: AppBar(
        title: const Text('Analysis result'),
        leading: IconButton(
          tooltip: 'Return to photo',
          onPressed: () => Navigator.of(context).pop(),
          icon: const Icon(Icons.arrow_back_rounded),
        ),
      ),
      body: SafeArea(
        child: LayoutBuilder(
          builder: (context, constraints) => Center(
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 720),
              child: SingleChildScrollView(
                padding: EdgeInsets.symmetric(
                  horizontal: constraints.maxWidth >= 600 ? 32 : 20,
                  vertical: 24,
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    Card(
                      child: Padding(
                        padding: const EdgeInsets.all(24),
                        child: Column(
                          children: [
                            Icon(icon, size: 48, color: AppTheme.brandGreen),
                            const SizedBox(height: 12),
                            Text(
                              title,
                              textAlign: TextAlign.center,
                              style: Theme.of(context).textTheme.headlineSmall,
                            ),
                            const SizedBox(height: 8),
                            Text(
                              _summary(
                                rejected,
                                detectorUncertain,
                                diseaseUncertain,
                                healthy,
                              ),
                              textAlign: TextAlign.center,
                              style: Theme.of(context).textTheme.bodyLarge,
                            ),
                          ],
                        ),
                      ),
                    ),
                    const SizedBox(height: 20),
                    _ScoreCard(
                      title: 'Tomato leaf check',
                      label: result.tomatoLeafDetectionStatus == 'accepted'
                          ? 'Tomato leaf accepted'
                          : result.tomatoLeafDetectionStatus == 'rejected'
                          ? 'Tomato leaf rejected'
                          : 'Tomato leaf uncertain',
                      message: result.tomatoLeafDetectionMessage,
                      rawScore: result.tomatoLeafDetectionRawScore,
                      calibratedScore:
                          result.tomatoLeafDetectionCalibratedScore,
                    ),
                    if (result.tomatoLeafDetectionStatus == 'accepted' &&
                        result.diseaseClassificationPerformed &&
                        result.diseaseClassification != null) ...[
                      const SizedBox(height: 12),
                      _ScoreCard(
                        title: 'Disease check',
                        label: diseaseUncertain
                            ? 'Possible result: ${result.diseaseClassification!.label}'
                            : result.diseaseClassification!.label,
                        message: result.diseaseClassificationMessage,
                        rawScore: result.diseaseClassificationRawScore,
                        calibratedScore:
                            result.diseaseClassificationCalibratedScore,
                        threshold:
                            result.diseaseClassificationConfidenceThreshold,
                      ),
                    ],
                    const SizedBox(height: 16),
                    Container(
                      padding: const EdgeInsets.all(16),
                      decoration: BoxDecoration(
                        color: const Color(0xFFEDF3EA),
                        borderRadius: BorderRadius.circular(16),
                      ),
                      child: const Text(
                        'Scores describe the model output. They do not guarantee that a result is correct.',
                      ),
                    ),
                    const SizedBox(height: 20),
                    FilledButton.icon(
                      onPressed: () => Navigator.of(context).pop(),
                      icon: const Icon(Icons.photo_camera_back_outlined),
                      label: const Text('Return to photo'),
                    ),
                  ],
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }

  String _summary(
    bool rejected,
    bool detectorUncertain,
    bool diseaseUncertain,
    bool healthy,
  ) {
    if (rejected) {
      return 'The disease check was skipped because this image was not accepted as a tomato leaf.';
    }
    if (detectorUncertain) {
      return 'The disease check was skipped because the image could not be confirmed as a tomato leaf.';
    }
    if (diseaseUncertain) {
      return 'A possible class is shown below, but the model could not make a confident disease decision.';
    }
    if (healthy) {
      return 'The disease classifier marked this leaf as healthy.';
    }
    if (result.diseasePredictionStatus == 'accepted') {
      return 'The model predicted the class shown below.';
    }
    return 'The detector accepted this tomato leaf, but no disease result was returned.';
  }
}

class _ScoreCard extends StatelessWidget {
  const _ScoreCard({
    required this.title,
    required this.label,
    required this.message,
    required this.rawScore,
    required this.calibratedScore,
    this.threshold,
  });

  final String title;
  final String label;
  final String message;
  final double? rawScore;
  final double? calibratedScore;
  final double? threshold;

  @override
  Widget build(BuildContext context) => Card(
    child: Padding(
      padding: const EdgeInsets.all(20),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(title, style: Theme.of(context).textTheme.titleMedium),
          const SizedBox(height: 8),
          Text(label, style: Theme.of(context).textTheme.titleLarge),
          if (message.isNotEmpty) ...[const SizedBox(height: 4), Text(message)],
          const SizedBox(height: 14),
          if (rawScore != null) _score(context, 'Raw model score', rawScore!),
          if (calibratedScore != null)
            _score(context, 'Calibrated score', calibratedScore!),
          if (threshold != null)
            _score(context, 'Decision threshold', threshold!),
        ],
      ),
    ),
  );

  Widget _score(BuildContext context, String label, double score) => Padding(
    padding: const EdgeInsets.symmetric(vertical: 3),
    child: Row(
      children: [
        Expanded(
          child: Text(label, style: Theme.of(context).textTheme.bodyMedium),
        ),
        Text('${(score * 100).toStringAsFixed(1)}%'),
      ],
    ),
  );
}
