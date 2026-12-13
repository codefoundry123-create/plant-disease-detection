import 'dart:io';

import 'package:flutter/material.dart';

import '../models/selected_image.dart';
import '../services/image/image_selection_service.dart';
import '../theme/app_theme.dart';
import '../widgets/brand_mark.dart';

class ImageSelectionScreen extends StatefulWidget {
  const ImageSelectionScreen({
    super.key,
    required this.selectionService,
    this.previewImageProvider,
  });

  final ImageSelectionService selectionService;
  final ImageProvider<Object> Function(SelectedImage image)?
  previewImageProvider;

  @override
  State<ImageSelectionScreen> createState() => _ImageSelectionScreenState();
}

class _ImageSelectionScreenState extends State<ImageSelectionScreen> {
  SelectedImage? _selectedImage;
  ImageSelectionException? _selectionError;
  bool _isBusy = false;

  @override
  void initState() {
    super.initState();
    _recoverInterruptedSelection();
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
    if (_isBusy) return;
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
                      if (_isBusy) ...[
                        const Row(
                          children: [
                            SizedBox(
                              width: 20,
                              height: 20,
                              child: CircularProgressIndicator(
                                strokeWidth: 2.5,
                              ),
                            ),
                            SizedBox(width: AppSpacing.small),
                            Expanded(child: Text('Checking your photo…')),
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
                      if (_selectedImage != null) ...[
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
                                onPressed: _isBusy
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
                                onPressed: _isBusy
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
