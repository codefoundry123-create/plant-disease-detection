import 'package:flutter/material.dart';

import '../config/app_config.dart';
import '../theme/app_theme.dart';
import '../widgets/brand_mark.dart';
import '../widgets/feature_card.dart';

class HomeScreen extends StatelessWidget {
  const HomeScreen({super.key});

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: SafeArea(
        child: LayoutBuilder(
          builder: (context, constraints) {
            final horizontalPadding = constraints.maxWidth >= 600 ? 32.0 : 20.0;
            return Center(
              child: ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 900),
                child: SingleChildScrollView(
                  padding: EdgeInsets.fromLTRB(
                    horizontalPadding,
                    22,
                    horizontalPadding,
                    32,
                  ),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      const BrandMark(),
                      const SizedBox(height: AppSpacing.section),
                      _WelcomePanel(environment: AppConfig.environment),
                      const SizedBox(height: AppSpacing.xLarge),
                      Text(
                        'A thoughtful foundation for plant care',
                        style: Theme.of(context).textTheme.titleLarge,
                      ),
                      const SizedBox(height: AppSpacing.medium),
                      LayoutBuilder(
                        builder: (context, cardConstraints) {
                          const gap = AppSpacing.medium;
                          if (cardConstraints.maxWidth >= 560) {
                            return const Row(
                              crossAxisAlignment: CrossAxisAlignment.stretch,
                              children: [
                                Expanded(
                                  child: FeatureCard(
                                    icon: Icons.spa_outlined,
                                    title: 'Tomato focused',
                                    description:
                                        'A clear, calm starting point for tomato plant health.',
                                  ),
                                ),
                                SizedBox(width: gap),
                                Expanded(
                                  child: FeatureCard(
                                    icon: Icons.hub_outlined,
                                    title: 'Built for connection',
                                    description:
                                        'Backend settings are prepared for emulator, device, and server use.',
                                  ),
                                ),
                              ],
                            );
                          }
                          return const Column(
                            children: [
                              FeatureCard(
                                icon: Icons.spa_outlined,
                                title: 'Tomato focused',
                                description:
                                    'A clear, calm starting point for tomato plant health.',
                              ),
                              SizedBox(height: gap),
                              FeatureCard(
                                icon: Icons.hub_outlined,
                                title: 'Built for connection',
                                description:
                                    'Backend settings are prepared for emulator, device, and server use.',
                              ),
                            ],
                          );
                        },
                      ),
                      const SizedBox(height: AppSpacing.large),
                      const _PhaseNote(),
                      const SizedBox(height: AppSpacing.large),
                      Center(
                        child: Text(
                          'Grown with care',
                          style: Theme.of(context).textTheme.labelMedium
                              ?.copyWith(
                                color: const Color(0xFF718078),
                                letterSpacing: 0.3,
                              ),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            );
          },
        ),
      ),
    );
  }
}

class _WelcomePanel extends StatelessWidget {
  const _WelcomePanel({required this.environment});

  final AppEnvironment environment;

  @override
  Widget build(BuildContext context) {
    final isDevelopment = environment == AppEnvironment.development;
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(AppSpacing.xLarge),
      decoration: BoxDecoration(
        gradient: const LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: [Color(0xFF285E3B), Color(0xFF3D7A4B)],
        ),
        borderRadius: BorderRadius.circular(26),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          DecoratedBox(
            decoration: BoxDecoration(
              color: Colors.white.withValues(alpha: 0.14),
              borderRadius: BorderRadius.circular(20),
            ),
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Icon(
                    isDevelopment
                        ? Icons.tune_rounded
                        : Icons.verified_user_outlined,
                    color: Colors.white,
                    size: 16,
                  ),
                  const SizedBox(width: 7),
                  Text(
                    isDevelopment ? 'DEVELOPMENT BUILD' : 'PRODUCTION BUILD',
                    style: Theme.of(context).textTheme.labelSmall?.copyWith(
                      color: Colors.white,
                      fontWeight: FontWeight.w700,
                      letterSpacing: 1.1,
                    ),
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: AppSpacing.large),
          Text(
            'Care for every\ntomato leaf.',
            style: Theme.of(context).textTheme.headlineMedium?.copyWith(
              color: Colors.white,
              fontSize: 36,
              height: 1.08,
            ),
          ),
          const SizedBox(height: AppSpacing.medium),
          Text(
            'A friendly space for plant health insights, designed to grow with you.',
            style: Theme.of(context).textTheme.bodyLarge?.copyWith(
              color: const Color(0xFFE5EFE5),
              fontSize: 16,
            ),
          ),
        ],
      ),
    );
  }
}

class _PhaseNote extends StatelessWidget {
  const _PhaseNote();

  @override
  Widget build(BuildContext context) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(AppSpacing.medium),
      decoration: BoxDecoration(
        color: const Color(0xFFEAF3E8),
        borderRadius: BorderRadius.circular(16),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Icon(Icons.auto_awesome_outlined, color: AppTheme.brandGreen),
          const SizedBox(width: AppSpacing.small),
          Expanded(
            child: Text(
              'The app foundation is ready. Image analysis and backend requests '
              'will be added in a later phase.',
              style: Theme.of(
                context,
              ).textTheme.bodyMedium?.copyWith(color: const Color(0xFF35543D)),
            ),
          ),
        ],
      ),
    );
  }
}
