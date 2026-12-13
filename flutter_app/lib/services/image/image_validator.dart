import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:image_picker/image_picker.dart';

import '../../models/selected_image.dart';

class ImageDimensions {
  const ImageDimensions(this.width, this.height);

  final int width;
  final int height;
}

abstract interface class ImageMetadataReader {
  Future<ImageDimensions> read(Uint8List encodedImage);
}

/// Reads encoded dimensions from the Flutter codec without rasterizing the
/// source image. Pixel decoding is left to the size-bounded preview widget.
class FlutterImageMetadataReader implements ImageMetadataReader {
  const FlutterImageMetadataReader();

  @override
  Future<ImageDimensions> read(Uint8List encodedImage) async {
    final buffer = await ui.ImmutableBuffer.fromUint8List(encodedImage);
    try {
      final descriptor = await ui.ImageDescriptor.encoded(buffer);
      try {
        return ImageDimensions(descriptor.width, descriptor.height);
      } finally {
        descriptor.dispose();
      }
    } finally {
      buffer.dispose();
    }
  }
}

class ImageValidator {
  const ImageValidator({
    ImageMetadataReader metadataReader = const FlutterImageMetadataReader(),
  }) : _metadataReader = metadataReader;

  static const int maxFileBytes = 10 * 1024 * 1024;
  static const int maxWidth = 4096;
  static const int maxHeight = 4096;
  static const int maxPixels = 16 * 1000 * 1000;

  final ImageMetadataReader _metadataReader;

  Future<SelectedImage> validate(XFile file) async {
    final int announcedSize;
    try {
      announcedSize = await file.length();
    } on Exception {
      throw const ImageSelectionException(ImageSelectionIssue.unreadableImage);
    }
    if (announcedSize > maxFileBytes) {
      throw const ImageSelectionException(ImageSelectionIssue.fileTooLarge);
    }
    if (announcedSize <= 0) {
      throw const ImageSelectionException(ImageSelectionIssue.unreadableImage);
    }

    final Uint8List bytes;
    try {
      bytes = await _readBounded(file);
    } on ImageSelectionException {
      rethrow;
    } on Exception {
      throw const ImageSelectionException(ImageSelectionIssue.unreadableImage);
    }
    if (bytes.length != announcedSize) {
      throw const ImageSelectionException(ImageSelectionIssue.unreadableImage);
    }
    final format = _detectFormat(bytes);
    final ImageDimensions dimensions;
    try {
      dimensions = await _metadataReader.read(bytes);
    } on Exception {
      throw const ImageSelectionException(ImageSelectionIssue.unreadableImage);
    }

    if (dimensions.width <= 0 || dimensions.height <= 0) {
      throw const ImageSelectionException(ImageSelectionIssue.unreadableImage);
    }
    if (dimensions.width > maxWidth ||
        dimensions.height > maxHeight ||
        dimensions.width * dimensions.height > maxPixels) {
      throw const ImageSelectionException(
        ImageSelectionIssue.imageDimensionsTooLarge,
      );
    }

    return SelectedImage(
      file: file,
      sizeBytes: bytes.length,
      width: dimensions.width,
      height: dimensions.height,
      format: format,
    );
  }

  Future<Uint8List> _readBounded(XFile file) async {
    final builder = BytesBuilder(copy: false);
    var totalBytes = 0;
    await for (final chunk in file.openRead()) {
      totalBytes += chunk.length;
      if (totalBytes > maxFileBytes) {
        throw const ImageSelectionException(ImageSelectionIssue.fileTooLarge);
      }
      builder.add(chunk);
    }
    return builder.takeBytes();
  }

  SupportedImageFormat _detectFormat(Uint8List bytes) {
    const pngSignature = <int>[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
    if (_startsWith(bytes, pngSignature)) {
      return SupportedImageFormat.png;
    }
    if (bytes.length >= 3 &&
        bytes[0] == 0xff &&
        bytes[1] == 0xd8 &&
        bytes[2] == 0xff) {
      return SupportedImageFormat.jpeg;
    }
    if (bytes.length >= 12 &&
        _matchesAscii(bytes, 0, 'RIFF') &&
        _matchesAscii(bytes, 8, 'WEBP')) {
      return SupportedImageFormat.webp;
    }
    throw const ImageSelectionException(ImageSelectionIssue.unsupportedFormat);
  }

  bool _startsWith(Uint8List bytes, List<int> signature) {
    if (bytes.length < signature.length) return false;
    for (var index = 0; index < signature.length; index++) {
      if (bytes[index] != signature[index]) return false;
    }
    return true;
  }

  bool _matchesAscii(Uint8List bytes, int offset, String value) {
    if (bytes.length < offset + value.length) return false;
    for (var index = 0; index < value.length; index++) {
      if (bytes[offset + index] != value.codeUnitAt(index)) return false;
    }
    return true;
  }
}
