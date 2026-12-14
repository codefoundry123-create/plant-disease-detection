import 'package:flutter/material.dart';

import '../config/app_config.dart';
import '../screens/image_selection_screen.dart';
import '../services/api/api_service.dart';
import '../services/image/plugin_image_selection_service.dart';
import '../theme/app_theme.dart';

class TomatoCareApp extends StatefulWidget {
  const TomatoCareApp({super.key});

  @override
  State<TomatoCareApp> createState() => _TomatoCareAppState();
}

class _TomatoCareAppState extends State<TomatoCareApp> {
  late final HttpApiService _apiService = HttpApiService(
    baseUri: AppConfig.apiBaseUri,
  );

  @override
  void dispose() {
    _apiService.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'TomatoCare AI',
      debugShowCheckedModeBanner: false,
      theme: AppTheme.light,
      home: ImageSelectionScreen(
        selectionService: PluginImageSelectionService(),
        apiService: _apiService,
      ),
    );
  }
}
