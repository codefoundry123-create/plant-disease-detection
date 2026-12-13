import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image_picker/image_picker.dart';
import 'package:tomatocare_ai/models/selected_image.dart';
import 'package:tomatocare_ai/screens/image_selection_screen.dart';
import 'package:tomatocare_ai/services/image/image_selection_service.dart';
import 'package:tomatocare_ai/theme/app_theme.dart';

const _smallPngBase64 =
    'iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEklEQVR4nGPUzbNhYGBgYgADAAovANspB1CaAAAAAElFTkSuQmCC';

class _FakeImageSelectionService implements ImageSelectionService {
  Future<SelectedImage?> Function(ImageSelectionSource source)? onChoose;
  SelectedImage? recoveredImage;
  final requestedSources = <ImageSelectionSource>[];
  int settingsOpenCount = 0;

  @override
  Future<SelectedImage?> chooseImage(ImageSelectionSource source) {
    requestedSources.add(source);
    return onChoose?.call(source) ?? Future.value(null);
  }

  @override
  Future<SelectedImage?> recoverInterruptedSelection() async => recoveredImage;

  @override
  Future<bool> openAppSettings() async {
    settingsOpenCount++;
    return true;
  }
}

void main() {
  late Directory temporaryDirectory;

  setUp(() async {
    temporaryDirectory = await Directory.systemTemp.createTemp(
      'tomatocare-widgets-',
    );
  });

  tearDown(() async {
    if (await temporaryDirectory.exists()) {
      await temporaryDirectory.delete(recursive: true);
    }
  });

  Future<SelectedImage> makeImage(String name) async {
    final file = File(
      '${temporaryDirectory.path}${Platform.pathSeparator}$name',
    );
    final bytes = base64Decode(_smallPngBase64);
    await file.writeAsBytes(bytes, flush: true);
    return SelectedImage(
      file: XFile(file.path),
      sizeBytes: bytes.length,
      width: 2,
      height: 2,
      format: SupportedImageFormat.png,
    );
  }

  Future<SelectedImage> createImage(WidgetTester tester, String name) async =>
      (await tester.runAsync(() => makeImage(name)))!;

  Future<void> pumpScreen(
    WidgetTester tester,
    _FakeImageSelectionService service, {
    ImageProvider<Object> Function(SelectedImage image)? previewImageProvider,
  }) async {
    await tester.pumpWidget(
      MaterialApp(
        theme: AppTheme.light,
        home: ImageSelectionScreen(
          selectionService: service,
          previewImageProvider: previewImageProvider,
        ),
      ),
    );
    await tester.pumpAndSettle();
  }

  Future<void> pumpAfterImageSelection(WidgetTester tester) async {
    await tester.pump();
    await tester.runAsync(
      () => Future<void>.delayed(const Duration(milliseconds: 50)),
    );
    await tester.pumpAndSettle();
  }

  testWidgets('shows the empty placeholder and accessible source buttons', (
    tester,
  ) async {
    await pumpScreen(tester, _FakeImageSelectionService());

    expect(find.text('Your photo will appear here'), findsOneWidget);
    expect(find.byTooltip('Take a photo with the camera'), findsOneWidget);
    expect(find.byTooltip('Choose a photo from the gallery'), findsOneWidget);
  });

  testWidgets('shows a selected image preview', (tester) async {
    final service = _FakeImageSelectionService();
    final image = await createImage(tester, 'leaf.png');
    service.onChoose = (_) async => image;
    await pumpScreen(
      tester,
      service,
      previewImageProvider: (_) => MemoryImage(base64Decode(_smallPngBase64)),
    );

    await tester.tap(find.text('Gallery'));
    await pumpAfterImageSelection(tester);

    expect(find.byKey(ValueKey(image.file.path)), findsOneWidget);
    expect(find.text('2 × 2 pixels'), findsOneWidget);
    expect(find.text('Choose a different photo'), findsOneWidget);
  });

  testWidgets('treats picker cancellation as a no-op', (tester) async {
    final service = _FakeImageSelectionService();
    service.onChoose = (_) async => null;
    await pumpScreen(tester, service);

    await tester.tap(find.text('Gallery'));
    await tester.pumpAndSettle();

    expect(find.text('Your photo will appear here'), findsOneWidget);
    expect(find.byType(CircularProgressIndicator), findsNothing);
    expect(find.byType(Semantics), findsWidgets);
  });

  testWidgets('allows replacing and removing the selected image', (
    tester,
  ) async {
    final service = _FakeImageSelectionService();
    final first = await createImage(tester, 'first.png');
    final second = await createImage(tester, 'second.png');
    service.onChoose = (source) async =>
        source == ImageSelectionSource.gallery ? first : second;
    await pumpScreen(
      tester,
      service,
      previewImageProvider: (_) => MemoryImage(base64Decode(_smallPngBase64)),
    );

    await tester.tap(find.text('Gallery'));
    await pumpAfterImageSelection(tester);
    expect(find.byKey(ValueKey(first.file.path)), findsOneWidget);

    await tester.ensureVisible(find.text('Camera'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Camera'));
    await pumpAfterImageSelection(tester);
    expect(find.byKey(ValueKey(first.file.path)), findsNothing);
    expect(find.byKey(ValueKey(second.file.path)), findsOneWidget);

    await tester.ensureVisible(find.text('Remove'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Remove'));
    await tester.pumpAndSettle();
    expect(find.text('Your photo will appear here'), findsOneWidget);
    expect(find.byKey(ValueKey(second.file.path)), findsNothing);
  });

  testWidgets('shows useful validation and permanent-permission errors', (
    tester,
  ) async {
    final service = _FakeImageSelectionService();
    service.onChoose = (_) async =>
        throw const ImageSelectionException(ImageSelectionIssue.fileTooLarge);
    await pumpScreen(tester, service);

    await tester.tap(find.text('Gallery'));
    await tester.pumpAndSettle();
    expect(
      find.text('This image is over the 10 MiB limit. Choose a smaller image.'),
      findsOneWidget,
    );

    service.onChoose = (_) async => throw const ImageSelectionException(
      ImageSelectionIssue.cameraPermanentlyDenied,
    );
    await tester.tap(find.text('Camera'));
    await tester.pumpAndSettle();
    expect(find.text('Open settings'), findsOneWidget);
    await tester.tap(find.text('Open settings'));
    await tester.pumpAndSettle();
    expect(service.settingsOpenCount, 1);
  });

  testWidgets('shows a busy state while image selection is running', (
    tester,
  ) async {
    final service = _FakeImageSelectionService();
    final selection = Completer<SelectedImage?>();
    service.onChoose = (_) => selection.future;
    await pumpScreen(tester, service);

    await tester.tap(find.text('Gallery'));
    await tester.pump();
    expect(find.text('Checking your photo…'), findsOneWidget);
    expect(
      tester
          .widget<OutlinedButton>(
            find.ancestor(
              of: find.text('Gallery'),
              matching: find.byType(OutlinedButton),
            ),
          )
          .onPressed,
      isNull,
    );

    selection.complete(null);
    await tester.pumpAndSettle();
    expect(find.text('Checking your photo…'), findsNothing);
  });
}
