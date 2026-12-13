import '../../models/selected_image.dart';

abstract interface class ImageSelectionService {
  Future<SelectedImage?> chooseImage(ImageSelectionSource source);

  Future<SelectedImage?> recoverInterruptedSelection();

  Future<bool> openAppSettings();
}

enum CameraPermissionState { granted, denied, permanentlyDenied, restricted }

abstract interface class CameraPermissionGateway {
  Future<CameraPermissionState> requestCameraAccess();

  Future<bool> openAppSettings();
}
