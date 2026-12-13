import 'package:flutter/material.dart';

import '../screens/image_selection_screen.dart';
import '../services/image/plugin_image_selection_service.dart';
import '../theme/app_theme.dart';

class TomatoCareApp extends StatelessWidget {
  const TomatoCareApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'TomatoCare AI',
      debugShowCheckedModeBanner: false,
      theme: AppTheme.light,
      home: ImageSelectionScreen(
        selectionService: PluginImageSelectionService(),
      ),
    );
  }
}
