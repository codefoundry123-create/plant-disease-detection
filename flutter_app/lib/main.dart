import 'package:flutter/material.dart';

import 'app/tomatocare_app.dart';
import 'config/app_config.dart';

void main() {
  AppConfig.validate();
  runApp(const TomatoCareApp());
}
