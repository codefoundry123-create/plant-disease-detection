import 'package:image_picker/image_picker.dart';

enum ImageSelectionSource { camera, gallery }

enum SupportedImageFormat { jpeg, png, webp }

class SelectedImage {
  /// Metadata snapshot for a locally selected file.
  ///
  /// Picker files are temporary and can later become inaccessible. A future
  /// upload flow must validate the file again immediately before sending it.
  const SelectedImage({
    required this.file,
    required this.sizeBytes,
    required this.width,
    required this.height,
    required this.format,
  });

  final XFile file;
  final int sizeBytes;
  final int width;
  final int height;
  final SupportedImageFormat format;
}

enum ImageSelectionIssue {
  cameraDenied,
  cameraPermanentlyDenied,
  cameraRestricted,
  cameraUnavailable,
  unsupportedFormat,
  fileTooLarge,
  imageDimensionsTooLarge,
  unreadableImage,
  pickerUnavailable,
}

class ImageSelectionException implements Exception {
  const ImageSelectionException(this.issue);

  final ImageSelectionIssue issue;
}
