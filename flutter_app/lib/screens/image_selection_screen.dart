import 'dart:io';

import 'package:flutter/material.dart';

import '../models/selected_image.dart';
import '../screens/prediction_result_screen.dart';
import '../services/api/api_service.dart';
import '../services/image/image_selection_service.dart';
import '../theme/app_theme.dart';
import '../widgets/brand_mark.dart';

class ImageSelectionScreen extends StatefulWidget {
  const ImageSelectionScreen({
    super.key,
    required this.selectionService,
    this.apiService,
    this.previewImageProvider,
  });

  final ImageSelectionService selectionService;
  final ApiService? apiService;
  final ImageProvider<Object> Function(SelectedImage image)?
  previewImageProvider;

  @override
  State<ImageSelectionScreen> createState() => _ImageSelectionScreenState();
}

class _ImageSelectionScreenState extends State<ImageSelectionScreen> {
  SelectedImage? _selectedImage;
  ImageSelectionException? _selectionError;
  bool _isBusy = false;
  bool _isSubmitting = false;
  PredictionProgress _predictionProgress = PredictionProgress.validating;
  bool _isCheckingBackend = false;
  _BackendState _backendState = _BackendState.checking;
  ApiException? _apiError;

  @override
  void initState() {
    super.initState();
    _recoverInterruptedSelection();
    if (widget.apiService != null) _refreshBackend();
  }

  Future<void> _recoverInterruptedSelection() async {
    try {
      final recovered = await widget.selectionService
          .recoverInterruptedSelection();
      if (!mounted || recovered == null) return;
      setState(() => _selectedImage = recovered);
    } on ImageSelectionException catch (error) {
      if (mounted) setState(() => _selectionError = error);
    } catch (_) {
      if (mounted) {
        setState(() {
          _selectionError = const ImageSelectionException(
            ImageSelectionIssue.pickerUnavailable,
          );
        });
      }
    }
  }

  Future<void> _choose(ImageSelectionSource source) async {
    if (_isBusy || _isSubmitting) return;
    setState(() {
      _isBusy = true;
      _selectionError = null;
    });
    try {
      final selected = await widget.selectionService.chooseImage(source);
      if (!mounted || selected == null) return;
      setState(() => _selectedImage = selected);
    } on ImageSelectionException catch (error) {
      if (mounted) setState(() => _selectionError = error);
    } catch (_) {
      if (mounted) {
        setState(() {
          _selectionError = const ImageSelectionException(
            ImageSelectionIssue.pickerUnavailable,
          );
        });
      }
    } finally {
      if (mounted) setState(() => _isBusy = false);
    }
  }

  Future<void> _refreshBackend() async {
    final service = widget.apiService;
    if (service == null || _isCheckingBackend) return;
    setState(() {
      _isCheckingBackend = true;
      _apiError = null;
      _backendState = _BackendState.checking;
    });
    try {
      final health = await service.health();
      if (health.status != 'ok' || !health.modelsLoaded) {
        if (mounted) setState(() => _backendState = _BackendState.starting);
        return;
      }
      final readiness = await service.readiness();
      if (mounted) {
        setState(
          () =>
              _backendState = readiness.status == 'ok' && readiness.modelsLoaded
              ? _BackendState.ready
              : _BackendState.starting,
        );
      }
    } on ApiException catch (error) {
      if (!mounted) return;
      setState(() {
        _backendState =
            error.statusCode == 503 && error.code == 'service_not_ready'
            ? _BackendState.starting
            : _BackendState.unavailable;
      });
    } catch (_) {
      if (mounted) setState(() => _backendState = _BackendState.unavailable);
    } finally {
      if (mounted) setState(() => _isCheckingBackend = false);
    }
  }

  Future<void> _submitPrediction() async {
    final service = widget.apiService;
    final image = _selectedImage;
    if (_isSubmitting ||
        service == null ||
        image == null ||
        _backendState != _BackendState.ready) {
      return;
    }
    setState(() {
      _isSubmitting = true;
      _predictionProgress = PredictionProgress.validating;
      _apiError = null;
      _selectionError = null;
    });
    try {
      final result = await service.predict(
        image,
        onProgress: (progress) {
          if (mounted) setState(() => _predictionProgress = progress);
        },
      );
      if (!mounted) return;
      await Navigator.of(context).push<void>(
        MaterialPageRoute<void>(
          builder: (_) => PredictionResultScreen(
            result: result,
            image: image,
            apiService: service,
            previewImageProvider: widget.previewImageProvider?.call(image),
          ),
        ),
      );
    } on ApiException catch (error) {
      if (mounted) setState(() => _apiError = error);
    } on ImageSelectionException catch (error) {
      if (mounted) setState(() => _selectionError = error);
    } catch (_) {
      if (mounted) {
        setState(
          () => _apiError = const ApiException(
            kind: ApiFailureKind.malformedResponse,
          ),
        );
      }
    } finally {
      if (mounted) setState(() => _isSubmitting = false);
    }
  }

  Future<void> _openSettings() async {
    try {
      final opened = await widget.selectionService.openAppSettings();
      if (!mounted) return;
      if (!opened) {
        setState(() {
          _selectionError = const ImageSelectionException(
            ImageSelectionIssue.cameraRestricted,
          );
        });
      }
    } catch (_) {
      if (mounted) {
        setState(() {
          _selectionError = const ImageSelectionException(
            ImageSelectionIssue.cameraRestricted,
          );
        });
      }
    }
  }

  void _removeImage() {
    if (_isSubmitting) return;
    setState(() {
      _selectedImage = null;
      _selectionError = null;
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: SafeArea(
        child: LayoutBuilder(
          builder: (context, constraints) {
            final horizontalPadding = constraints.maxWidth >= 600 ? 32.0 : 20.0;
            return Center(
              child: ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 760),
                child: SingleChildScrollView(
                  padding: EdgeInsets.fromLTRB(
                    horizontalPadding,
                    20,
                    horizontalPadding,
                    32,
                  ),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      const BrandMark(),
                      if (widget.apiService != null) ...[
                        const SizedBox(height: AppSpacing.medium),
                        _BackendStatusBanner(
                          state: _backendState,
                          isChecking: _isCheckingBackend,
                          onRetry: _refreshBackend,
                        ),
                      ],
                      const SizedBox(height: AppSpacing.xLarge),
                      Text(
                        'Choose a leaf photo',
                        style: Theme.of(context).textTheme.headlineMedium,
                      ),
                      const SizedBox(height: AppSpacing.xSmall),
                      Text(
                        'Take a new photo or select one from your gallery.',
                        style: Theme.of(context).textTheme.bodyLarge,
                      ),
                      const SizedBox(height: AppSpacing.large),
                      if (_selectedImage == null)
                        const _EmptyImagePlaceholder()
                      else
                        _SelectedImagePreview(
                          image: _selectedImage!,
                          onRemove: _removeImage,
                          imageProvider: widget.previewImageProvider?.call(
                            _selectedImage!,
                          ),
                        ),
                      const SizedBox(height: AppSpacing.medium),
                      if (_isBusy || _isSubmitting) ...[
                        Row(
                          children: [
                            const SizedBox(
                              width: 20,
                              height: 20,
                              child: CircularProgressIndicator(
                                strokeWidth: 2.5,
                              ),
                            ),
                            const SizedBox(width: AppSpacing.small),
                            Expanded(
                              child: Text(
                                _isSubmitting
                                    ? switch (_predictionProgress) {
                                        PredictionProgress.validating =>
                                          'Checking your photo…',
                                        PredictionProgress.uploading =>
                                          'Uploading your photo…',
                                        PredictionProgress.analyzing =>
                                          'Analyzing your photo…',
                                      }
                                    : 'Checking your photo…',
                              ),
                            ),
                          ],
                        ),
                        const SizedBox(height: AppSpacing.medium),
                      ],
                      if (_selectionError case final error?) ...[
                        _SelectionErrorBanner(
                          issue: error.issue,
                          onOpenSettings:
                              error.issue ==
                                  ImageSelectionIssue.cameraPermanentlyDenied
                              ? _openSettings
                              : null,
                        ),
                        const SizedBox(height: AppSpacing.medium),
                      ],
                      if (_apiError case final error?) ...[
                        _ApiErrorBanner(
                          message: error.userMessage,
                          onRetry: _submitPrediction,
                        ),
                        const SizedBox(height: AppSpacing.medium),
                      ],
                      if (_selectedImage != null) ...[
                        if (widget.apiService != null) ...[
                          SizedBox(
                            width: double.infinity,
                            child: FilledButton.icon(
                              onPressed:
                                  _backendState == _BackendState.ready &&
                                      !_isSubmitting &&
                                      !_isBusy
                                  ? _submitPrediction
                                  : null,
                              icon: const Icon(Icons.eco_outlined),
                              label: const Text('Analyze leaf'),
                            ),
                          ),
                          const SizedBox(height: AppSpacing.medium),
                        ],
                        Text(
                          'Choose a different photo',
                          style: Theme.of(context).textTheme.titleMedium,
                        ),
                        const SizedBox(height: AppSpacing.small),
                      ],
                      Row(
                        children: [
                          Expanded(
                            child: Tooltip(
                              message: 'Take a photo with the camera',
                              child: FilledButton.icon(
                                onPressed: _isBusy || _isSubmitting
                                    ? null
                                    : () =>
                                          _choose(ImageSelectionSource.camera),
                                icon: const Icon(Icons.photo_camera_outlined),
                                label: const Text('Camera'),
                              ),
                            ),
                          ),
                          const SizedBox(width: AppSpacing.small),
                          Expanded(
                            child: Tooltip(
                              message: 'Choose a photo from the gallery',
                              child: OutlinedButton.icon(
                                onPressed: _isBusy || _isSubmitting
                                    ? null
                                    : () =>
                                          _choose(ImageSelectionSource.gallery),
                                icon: const Icon(Icons.photo_library_outlined),
                                label: const Text('Gallery'),
                                style: OutlinedButton.styleFrom(
                                  minimumSize: const Size(48, 52),
                                  foregroundColor: AppTheme.brandGreen,
                                  side: const BorderSide(
                                    color: AppTheme.brandGreen,
                                  ),
                                  shape: RoundedRectangleBorder(
                                    borderRadius: BorderRadius.circular(14),
                                  ),
                                ),
                              ),
                            ),
                          ),
                        ],
                      ),
                      const SizedBox(height: AppSpacing.medium),
                      Center(
                        child: Text(
                          'JPEG, PNG or WEBP · Up to 10 MiB',
                          textAlign: TextAlign.center,
                          style: Theme.of(context).textTheme.bodySmall
                              ?.copyWith(color: const Color(0xFF718078)),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            );
          },
        ),
      ),
    );
  }
}

class _EmptyImagePlaceholder extends StatelessWidget {
  const _EmptyImagePlaceholder();

  @override
  Widget build(BuildContext context) {
    return Container(
      width: double.infinity,
      height: 250,
      decoration: BoxDecoration(
        color: const Color(0xFFEDF3EA),
        borderRadius: BorderRadius.circular(22),
        border: Border.all(color: const Color(0xFFD8E5D5)),
      ),
      child: Column(
        mainAxisAlignment: MainAxisAlignment.center,
        children: [
          Container(
            width: 68,
            height: 68,
            decoration: BoxDecoration(
              color: Colors.white,
              borderRadius: BorderRadius.circular(22),
            ),
            child: const Icon(
              Icons.add_a_photo_outlined,
              size: 30,
              color: AppTheme.brandGreen,
            ),
          ),
          const SizedBox(height: AppSpacing.medium),
          Text(
            'Your photo will appear here',
            style: Theme.of(context).textTheme.titleMedium,
          ),
          const SizedBox(height: AppSpacing.xSmall),
          Text(
            'Choose a clear image of a tomato leaf',
            textAlign: TextAlign.center,
            style: Theme.of(context).textTheme.bodyMedium,
          ),
        ],
      ),
    );
  }
}

class _SelectedImagePreview extends StatelessWidget {
  const _SelectedImagePreview({
    required this.image,
    required this.onRemove,
    required this.imageProvider,
  });

  final SelectedImage image;
  final VoidCallback onRemove;
  final ImageProvider<Object>? imageProvider;

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        ClipRRect(
          borderRadius: BorderRadius.circular(22),
          child: AspectRatio(
            aspectRatio: 4 / 3,
            child: Image(
              image: ResizeImage(
                imageProvider ?? FileImage(File(image.file.path)),
                width: 1280,
              ),
              key: ValueKey(image.file.path),
              fit: BoxFit.contain,
              errorBuilder: (context, error, stackTrace) => const ColoredBox(
                color: Color(0xFFEDF3EA),
                child: Center(
                  child: Padding(
                    padding: EdgeInsets.all(AppSpacing.large),
                    child: Text(
                      'This photo is no longer available. Please choose it again.',
                      textAlign: TextAlign.center,
                    ),
                  ),
                ),
              ),
            ),
          ),
        ),
        const SizedBox(height: AppSpacing.small),
        Row(
          children: [
            Expanded(
              child: Text(
                '${image.width} × ${image.height} pixels',
                style: Theme.of(context).textTheme.bodySmall,
              ),
            ),
            TextButton.icon(
              onPressed: onRemove,
              icon: const Icon(Icons.delete_outline_rounded),
              label: const Text('Remove'),
              style: TextButton.styleFrom(
                minimumSize: const Size(48, 48),
                foregroundColor: const Color(0xFF8B3D36),
              ),
            ),
          ],
        ),
      ],
    );
  }
}

class _SelectionErrorBanner extends StatelessWidget {
  const _SelectionErrorBanner({required this.issue, this.onOpenSettings});

  final ImageSelectionIssue issue;
  final VoidCallback? onOpenSettings;

  @override
  Widget build(BuildContext context) {
    return Semantics(
      liveRegion: true,
      child: Container(
        width: double.infinity,
        padding: const EdgeInsets.all(AppSpacing.medium),
        decoration: BoxDecoration(
          color: const Color(0xFFFFF0EE),
          borderRadius: BorderRadius.circular(16),
          border: Border.all(color: const Color(0xFFF0D0CC)),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              _messageFor(issue),
              style: Theme.of(
                context,
              ).textTheme.bodyMedium?.copyWith(color: const Color(0xFF71342F)),
            ),
            if (onOpenSettings != null) ...[
              const SizedBox(height: AppSpacing.xSmall),
              TextButton.icon(
                onPressed: onOpenSettings,
                icon: const Icon(Icons.settings_outlined),
                label: const Text('Open settings'),
                style: TextButton.styleFrom(
                  minimumSize: const Size(48, 48),
                  foregroundColor: AppTheme.brandGreen,
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }

  String _messageFor(ImageSelectionIssue issue) => switch (issue) {
    ImageSelectionIssue.cameraDenied =>
      'Camera access was declined. Allow camera access to take a photo, or choose one from your gallery.',
    ImageSelectionIssue.cameraPermanentlyDenied =>
      'Camera access is turned off for TomatoCare AI. You can allow it in your device settings.',
    ImageSelectionIssue.cameraRestricted =>
      'Camera access is restricted on this device. Please choose a photo from your gallery.',
    ImageSelectionIssue.cameraUnavailable =>
      'No camera is available right now. Please choose a photo from your gallery.',
    ImageSelectionIssue.unsupportedFormat =>
      'This file type is not supported. Choose a JPEG, PNG, or WEBP image.',
    ImageSelectionIssue.fileTooLarge =>
      'This image is over the 10 MiB limit. Choose a smaller image.',
    ImageSelectionIssue.imageDimensionsTooLarge =>
      'This image is too large. Choose one no wider or taller than 4096 pixels and no larger than 16 megapixels.',
    ImageSelectionIssue.unreadableImage =>
      'We could not open this image. Check that it is still available, then choose it again.',
    ImageSelectionIssue.pickerUnavailable =>
      'Image selection is unavailable right now. Please try again.',
  };
}

enum _BackendState { checking, unavailable, starting, ready }

class _BackendStatusBanner extends StatelessWidget {
  const _BackendStatusBanner({
    required this.state,
    required this.isChecking,
    required this.onRetry,
  });

  final _BackendState state;
  final bool isChecking;
  final VoidCallback onRetry;

  @override
  Widget build(BuildContext context) {
    final (title, message, color, icon) = switch (state) {
      _BackendState.checking => (
        'Checking server',
        'Connecting to TomatoCare AI.',
        const Color(0xFF57665D),
        Icons.sync_rounded,
      ),
      _BackendState.unavailable => (
        'Server unavailable',
        'Check your connection or server address, then retry.',
        const Color(0xFF8B3D36),
        Icons.cloud_off_outlined,
      ),
      _BackendState.starting => (
        'Server starting',
        'The server is reachable but its models are not ready yet.',
        const Color(0xFF8A5A00),
        Icons.hourglass_top_rounded,
      ),
      _BackendState.ready => (
        'Server ready',
        'TomatoCare AI is ready to analyze a photo.',
        AppTheme.brandGreen,
        Icons.cloud_done_outlined,
      ),
    };

    return Semantics(
      liveRegion: true,
      child: Container(
        width: double.infinity,
        padding: const EdgeInsets.all(14),
        decoration: BoxDecoration(
          color: color.withValues(alpha: 0.08),
          borderRadius: BorderRadius.circular(16),
          border: Border.all(color: color.withValues(alpha: 0.25)),
        ),
        child: Row(
          children: [
            Icon(icon, color: color),
            const SizedBox(width: 10),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    title,
                    style: TextStyle(color: color, fontWeight: FontWeight.w700),
                  ),
                  Text(message, style: Theme.of(context).textTheme.bodySmall),
                ],
              ),
            ),
            if (state != _BackendState.ready && !isChecking)
              TextButton(onPressed: onRetry, child: const Text('Retry')),
            if (isChecking)
              const SizedBox(
                width: 18,
                height: 18,
                child: CircularProgressIndicator(strokeWidth: 2),
              ),
          ],
        ),
      ),
    );
  }
}

class _ApiErrorBanner extends StatelessWidget {
  const _ApiErrorBanner({required this.message, required this.onRetry});

  final String message;
  final VoidCallback onRetry;

  @override
  Widget build(BuildContext context) => Semantics(
    liveRegion: true,
    child: Container(
      width: double.infinity,
      padding: const EdgeInsets.all(AppSpacing.medium),
      decoration: BoxDecoration(
        color: const Color(0xFFFFF0EE),
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: const Color(0xFFF0D0CC)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(message, style: const TextStyle(color: Color(0xFF71342F))),
          const SizedBox(height: AppSpacing.xSmall),
          TextButton.icon(
            onPressed: onRetry,
            icon: const Icon(Icons.refresh_rounded),
            label: const Text('Try again'),
            style: TextButton.styleFrom(
              minimumSize: const Size(48, 48),
              foregroundColor: AppTheme.brandGreen,
            ),
          ),
        ],
      ),
    ),
  );
}
