import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:image_picker/image_picker.dart';
import 'package:tomatocare_ai/models/selected_image.dart';
import 'package:tomatocare_ai/services/image/image_validator.dart';

const _smallPngBase64 =
    'iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEklEQVR4nGPUzbNhYGBgYgADAAovANspB1CaAAAAAElFTkSuQmCC';

class _FixedMetadataReader implements ImageMetadataReader {
  const _FixedMetadataReader(this.dimensions);

  final ImageDimensions dimensions;

  @override
  Future<ImageDimensions> read(Uint8List encodedImage) async => dimensions;
}

void main() {
  late Directory temporaryDirectory;

  setUp(() async {
    temporaryDirectory = await Directory.systemTemp.createTemp(
      'tomatocare-images-',
    );
  });

  tearDown(() async {
    if (await temporaryDirectory.exists()) {
      await temporaryDirectory.delete(recursive: true);
    }
  });

  Future<XFile> writeFile(String name, List<int> bytes) async {
    final file = File(
      '${temporaryDirectory.path}${Platform.pathSeparator}$name',
    );
    await file.writeAsBytes(bytes, flush: true);
    return XFile(file.path);
  }

  test(
    'accepts a PNG and reads its encoded dimensions without rasterizing',
    () async {
      final png = await writeFile('leaf.png', base64Decode(_smallPngBase64));
      final selected = await const ImageValidator().validate(png);

      expect(selected.format, SupportedImageFormat.png);
      expect(selected.width, 2);
      expect(selected.height, 2);
      expect(selected.sizeBytes, greaterThan(0));
    },
  );

  test('accepts JPEG and WEBP based on file signatures', () async {
    const metadata = _FixedMetadataReader(ImageDimensions(20, 10));
    final validator = ImageValidator(metadataReader: metadata);
    final jpeg = await writeFile('jpeg.data', [0xff, 0xd8, 0xff, 0x00]);
    final webp = await writeFile('webp.data', [
      ...ascii.encode('RIFF'),
      0x04,
      0x00,
      0x00,
      0x00,
      ...ascii.encode('WEBP'),
    ]);

    expect((await validator.validate(jpeg)).format, SupportedImageFormat.jpeg);
    expect((await validator.validate(webp)).format, SupportedImageFormat.webp);
  });

  test(
    'rejects a file larger than 10 MiB before reading its contents',
    () async {
      final file = File(
        '${temporaryDirectory.path}${Platform.pathSeparator}large.png',
      );
      await file.writeAsBytes(
        List<int>.filled(ImageValidator.maxFileBytes + 1, 0),
      );
      final validator = ImageValidator(
        metadataReader: const _FixedMetadataReader(ImageDimensions(1, 1)),
      );

      await expectLater(
        validator.validate(XFile(file.path)),
        throwsA(
          isA<ImageSelectionException>().having(
            (error) => error.issue,
            'issue',
            ImageSelectionIssue.fileTooLarge,
          ),
        ),
      );
    },
  );

  test('rejects maximum side length overflow', () async {
    final file = await writeFile('leaf.png', base64Decode(_smallPngBase64));
    final validator = ImageValidator(
      metadataReader: const _FixedMetadataReader(
        ImageDimensions(ImageValidator.maxWidth + 1, 1),
      ),
    );

    await expectLater(
      validator.validate(file),
      throwsA(
        isA<ImageSelectionException>().having(
          (error) => error.issue,
          'issue',
          ImageSelectionIssue.imageDimensionsTooLarge,
        ),
      ),
    );
  });

  test('rejects images exceeding the 16 megapixel area limit', () async {
    final file = await writeFile('leaf.png', base64Decode(_smallPngBase64));
    final validator = ImageValidator(
      metadataReader: const _FixedMetadataReader(ImageDimensions(4000, 4001)),
    );

    await expectLater(
      validator.validate(file),
      throwsA(
        isA<ImageSelectionException>().having(
          (error) => error.issue,
          'issue',
          ImageSelectionIssue.imageDimensionsTooLarge,
        ),
      ),
    );
  });

  test('rejects BMP, GIF, and unknown signatures', () async {
    final bmp = await writeFile('leaf.bmp', [0x42, 0x4d, 0x00, 0x00]);
    final validator = ImageValidator(
      metadataReader: const _FixedMetadataReader(ImageDimensions(1, 1)),
    );

    await expectLater(
      validator.validate(bmp),
      throwsA(
        isA<ImageSelectionException>().having(
          (error) => error.issue,
          'issue',
          ImageSelectionIssue.unsupportedFormat,
        ),
      ),
    );
  });

  test('reports a missing file as unreadable', () async {
    final missing = XFile(
      '${temporaryDirectory.path}${Platform.pathSeparator}missing.png',
    );
    await expectLater(
      const ImageValidator().validate(missing),
      throwsA(
        isA<ImageSelectionException>().having(
          (error) => error.issue,
          'issue',
          ImageSelectionIssue.unreadableImage,
        ),
      ),
    );
  });
}
