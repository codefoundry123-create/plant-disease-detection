import 'package:flutter/material.dart';

import '../theme/app_theme.dart';

class BrandMark extends StatelessWidget {
  const BrandMark({super.key, this.compact = false});

  final bool compact;

  @override
  Widget build(BuildContext context) {
    final iconSize = compact ? 20.0 : 24.0;
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Container(
          width: compact ? 38 : 46,
          height: compact ? 38 : 46,
          decoration: BoxDecoration(
            color: AppTheme.brandGreen,
            borderRadius: BorderRadius.circular(compact ? 12 : 15),
          ),
          child: Icon(Icons.eco_rounded, color: Colors.white, size: iconSize),
        ),
        const SizedBox(width: 12),
        Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: [
            Text(
              'TomatoCare',
              style: Theme.of(context).textTheme.titleMedium?.copyWith(
                fontSize: compact ? 16 : 18,
                height: 1.1,
              ),
            ),
            Text(
              'AI',
              style: Theme.of(context).textTheme.labelSmall?.copyWith(
                color: AppTheme.leafGreen,
                fontWeight: FontWeight.w700,
                letterSpacing: 1.5,
              ),
            ),
          ],
        ),
      ],
    );
  }
}
