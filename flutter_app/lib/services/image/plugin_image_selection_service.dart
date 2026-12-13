import 'package:flutter/foundation.dart'
    show TargetPlatform, defaultTargetPlatform;
import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';
import 'package:permission_handler/permission_handler.dart' as permissions;

import '../../models/selected_image.dart';
import 'image_selection_service.dart';
import 'image_validator.dart';

class PluginImageSelectionService implements ImageSelectionService {
  PluginImageSelectionService({
    ImagePicker? picker,
    CameraPermissionGateway? cameraPermission,
    ImageValidator validator = const ImageValidator(),
  }) : _picker = picker ?? ImagePicker(),
       _cameraPermission =
           cameraPermission ?? const _PermissionHandlerCameraGateway(),
       _validator = validator;

  final ImagePicker _picker;
  final CameraPermissionGateway _cameraPermission;
  final ImageValidator _validator;

  @override
  Future<SelectedImage?> chooseImage(ImageSelectionSource source) async {
    try {
      if (source == ImageSelectionSource.camera) {
        await _requireCameraPermission();
      }
      final file = await _picker.pickImage(
        source: source == ImageSelectionSource.camera
            ? ImageSource.camera
            : ImageSource.gallery,
        requestFullMetadata: false,
      );
      if (file == null) return null;
      return await _validator.validate(file);
    } on ImageSelectionException {
      rethrow;
    } on PlatformException catch (error) {
      throw ImageSelectionException(_pickerIssue(error));
    } on MissingPluginException {
      throw const ImageSelectionException(
        ImageSelectionIssue.pickerUnavailable,
      );
    }
  }

  Future<void> _requireCameraPermission() async {
    final permission = await _cameraPermission.requestCameraAccess();
    switch (permission) {
      case CameraPermissionState.granted:
        return;
      case CameraPermissionState.denied:
        throw const ImageSelectionException(ImageSelectionIssue.cameraDenied);
      case CameraPermissionState.permanentlyDenied:
        throw const ImageSelectionException(
          ImageSelectionIssue.cameraPermanentlyDenied,
        );
      case CameraPermissionState.restricted:
        throw const ImageSelectionException(
          ImageSelectionIssue.cameraRestricted,
        );
    }
  }

  ImageSelectionIssue _pickerIssue(PlatformException error) {
    return switch (error.code) {
      'no_available_camera' => ImageSelectionIssue.cameraUnavailable,
      'camera_access_denied' => ImageSelectionIssue.cameraDenied,
      'camera_access_restricted' => ImageSelectionIssue.cameraRestricted,
      _ => ImageSelectionIssue.pickerUnavailable,
    };
  }

  @override
  Future<SelectedImage?> recoverInterruptedSelection() async {
    // image_picker's lost-data recovery applies only to Android, where the
    // system may destroy MainActivity while another camera app is foregrounded.
    if (defaultTargetPlatform != TargetPlatform.android) return null;
    try {
      final response = await _picker.retrieveLostData();
      if (response.isEmpty) return null;
      if (response.exception != null) {
        throw ImageSelectionException(_pickerIssue(response.exception!));
      }
      final files = response.files;
      final file =
          response.file ??
          (files == null || files.isEmpty ? null : files.first);
      if (file == null) return null;
      return await _validator.validate(file);
    } on ImageSelectionException {
      rethrow;
    } on PlatformException catch (error) {
      throw ImageSelectionException(_pickerIssue(error));
    } on MissingPluginException {
      throw const ImageSelectionException(
        ImageSelectionIssue.pickerUnavailable,
      );
    }
  }

  @override
  Future<bool> openAppSettings() => _cameraPermission.openAppSettings();
}

class _PermissionHandlerCameraGateway implements CameraPermissionGateway {
  const _PermissionHandlerCameraGateway();

  @override
  Future<CameraPermissionState> requestCameraAccess() async {
    final status = await permissions.Permission.camera.request();
    if (status.isGranted) return CameraPermissionState.granted;
    if (status.isPermanentlyDenied) {
      return CameraPermissionState.permanentlyDenied;
    }
    if (status.isRestricted) return CameraPermissionState.restricted;
    return CameraPermissionState.denied;
  }

  @override
  Future<bool> openAppSettings() => permissions.openAppSettings();
}
