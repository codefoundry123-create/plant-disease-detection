import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';

import '../models/prediction_response.dart';
import '../models/selected_image.dart';
import '../services/api/api_service.dart';
import '../theme/app_theme.dart';

class PredictionResultScreen extends StatefulWidget {
  const PredictionResultScreen({
    super.key,
    required this.result,
    this.image,
    this.apiService,
    this.previewImageProvider,
  });

  final PredictionResponse result;
  final SelectedImage? image;
  final ApiService? apiService;
  final ImageProvider<Object>? previewImageProvider;

  @override
  State<PredictionResultScreen> createState() => _PredictionResultScreenState();
}

class _PredictionResultScreenState extends State<PredictionResultScreen> {
  Uint8List? _overlay;
  bool _loading = false;
  bool _failed = false;
  bool _requested = false;
  GradcamSkipReason? _skipReason;

  @override
  void initState() {
    super.initState();
    _requestGradcam();
  }

  Future<void> _requestGradcam() async {
    if (_requested ||
        _loading ||
        !isGradcamEligible(widget.result) ||
        widget.image == null ||
        widget.apiService == null) {
      return;
    }
    _requested = true;
    setState(() {
      _loading = true;
      _failed = false;
    });
    try {
      final result = await widget.apiService!.gradcam(
        widget.image!,
        widget.result,
      );
      if (mounted) {
        setState(() {
          switch (result) {
            case GradcamGenerated(:final overlay):
              _overlay = overlay;
              _skipReason = null;
            case GradcamSkipped(:final reason):
              _overlay = null;
              _skipReason = reason;
          }
        });
      }
    } catch (_) {
      if (mounted) setState(() => _failed = true);
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final result = widget.result;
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
                    if (widget.image != null) ...[
                      _ImageComparison(
                        image: widget.image!,
                        original: widget.previewImageProvider,
                        overlay: _overlay,
                      ),
                      if (_loading)
                        const Padding(
                          padding: EdgeInsets.all(16),
                          child: Center(child: CircularProgressIndicator()),
                        ),
                      if (_failed)
                        Padding(
                          padding: const EdgeInsets.only(bottom: 16),
                          child: Column(
                            children: [
                              const Text(
                                'AI visualization is unavailable. Your disease result is unchanged.',
                              ),
                              TextButton.icon(
                                onPressed: _retry,
                                icon: const Icon(Icons.refresh),
                                label: const Text('Retry visualization'),
                              ),
                            ],
                          ),
                        ),
                      if (_skipReason case final reason?)
                        Padding(
                          padding: const EdgeInsets.only(bottom: 16),
                          child: Row(
                            mainAxisAlignment: MainAxisAlignment.center,
                            children: [
                              const Icon(Icons.info_outline_rounded),
                              const SizedBox(width: 8),
                              Flexible(child: Text(_skipMessage(reason))),
                            ],
                          ),
                        ),
                    ],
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

  void _retry() {
    _requested = false;
    _skipReason = null;
    _requestGradcam();
  }

  String _skipMessage(GradcamSkipReason reason) => switch (reason) {
    GradcamSkipReason.detectorRejected =>
      'The visualization was skipped because the image was not confirmed as a tomato leaf. Your disease result is unchanged.',
    GradcamSkipReason.detectorUncertain =>
      'The visualization was skipped because the tomato leaf check was uncertain. Your disease result is unchanged.',
    GradcamSkipReason.predictionIneligible =>
      'A visualization is not available for this prediction. Your disease result is unchanged.',
  };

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
    if (widget.result.diseasePredictionStatus == 'accepted') {
      return 'The model predicted the class shown below.';
    }
    return 'The detector accepted this tomato leaf, but no disease result was returned.';
  }
}

class _ImageComparison extends StatelessWidget {
  const _ImageComparison({
    required this.image,
    required this.original,
    required this.overlay,
  });
  final SelectedImage image;
  final ImageProvider<Object>? original;
  final Uint8List? overlay;
  @override
  Widget build(BuildContext context) => LayoutBuilder(
    builder: (context, c) {
      final horizontal = c.maxWidth >= 560;
      Widget panel(String label, Widget child) => Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(label, style: Theme.of(context).textTheme.titleMedium),
          const SizedBox(height: 8),
          ClipRRect(
            borderRadius: BorderRadius.circular(16),
            child: SizedBox(
              width: double.infinity,
              height: horizontal ? 260 : 220,
              child: child,
            ),
          ),
        ],
      );
      final originalPanel = panel(
        'Original photo',
        Image(
          image: ResizeImage(
            original ?? FileImage(File(image.file.path)),
            width: 1000,
          ),
          fit: BoxFit.contain,
        ),
      );
      final panels = <Widget>[originalPanel];
      if (overlay != null) {
        panels.add(
          panel(
            'AI visualization',
            Image.memory(overlay!, fit: BoxFit.contain),
          ),
        );
      }
      return Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          if (horizontal)
            Row(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                for (var index = 0; index < panels.length; index++) ...[
                  if (index > 0) const SizedBox(width: 12),
                  Expanded(child: panels[index]),
                ],
              ],
            )
          else
            Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                for (var index = 0; index < panels.length; index++) ...[
                  if (index > 0) const SizedBox(height: 16),
                  panels[index],
                ],
              ],
            ),
          if (overlay != null)
            const Padding(
              padding: EdgeInsets.only(top: 10),
              child: Text(
                'Highlighted areas indicate image regions that influenced the model prediction; they are not confirmed disease locations.',
              ),
            ),
        ],
      );
    },
  );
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
