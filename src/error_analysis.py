"""
Error Analysis Module
Analyzes model failures and generates insights
"""

import pandas as pd
import numpy as np
from config import STATE_TARGET, INTENSITY_TARGET


class ErrorAnalyzer:
    """
    Analyzes model failures to understand:
    - Why predictions failed
    - Patterns in misclassifications
    - Data quality issues
    """

    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.preprocessor = pipeline.preprocessor
        self.feature_engineer = pipeline.feature_engineer

    def find_failure_cases(self, features_dict, train_df, n_cases=15):
        """
        Find samples where the model performed poorly

        Args:
            features_dict: Dictionary with features
            train_df: Training DataFrame with ground truth
            n_cases: Number of failure cases to analyze

        Returns:
            DataFrame with failure cases and analysis
        """
        # Get validation set predictions
        X_combined = features_dict['train_combined']
        y_state = train_df[STATE_TARGET]
        y_intensity = train_df[INTENSITY_TARGET]

        # Make predictions on training data
        state_preds = self.pipeline.state_classifier_combined.predict(X_combined)
        state_probs = self.pipeline.state_classifier_combined.predict_proba(X_combined)
        intensity_preds = self.pipeline.intensity_predictor_combined.predict_rounded(X_combined)

        # Decode state predictions
        state_labels = self.preprocessor.state_encoder.inverse_transform(state_preds)

        # Find errors
        state_errors = (state_preds != y_state)
        intensity_errors = np.abs(intensity_preds - y_intensity) >= 2  # Off by 2+ levels

        # Combine errors
        has_error = state_errors | intensity_errors

        # Get confidence scores
        confidences = np.max(state_probs, axis=1)

        # Create analysis DataFrame
        error_df = pd.DataFrame({
            'id': self.pipeline.train_data_original['id'],
            'journal_text': self.pipeline.train_data_original[TEXT_COLUMN],
            'true_state': self.preprocessor.state_encoder.inverse_transform(y_state),
            'predicted_state': state_labels,
            'state_correct': ~state_errors,
            'true_intensity': y_intensity,
            'predicted_intensity': intensity_preds,
            'intensity_error': np.abs(intensity_preds - y_intensity),
            'confidence': confidences,
            'stress_level': self.pipeline.train_data_original['stress_level'],
            'energy_level': self.pipeline.train_data_original['energy_level'],
            'sleep_hours': self.pipeline.train_data_original['sleep_hours'],
            'time_of_day': self.pipeline.train_data_original['time_of_day'],
            'reflection_quality': self.pipeline.train_data_original['reflection_quality'],
            'has_error': has_error
        })

        # Filter to error cases
        error_cases = error_df[error_df['has_error']].copy()

        # Sort by confidence (low confidence errors are interesting)
        error_cases = error_cases.sort_values('confidence')

        # Select diverse error cases
        selected_cases = self._select_diverse_cases(error_cases, n_cases)

        return selected_cases

    def _select_diverse_cases(self, error_cases, n_cases):
        """
        Select diverse error cases covering different scenarios
        """
        if len(error_cases) <= n_cases:
            return error_cases

        # Stratify by error type
        state_errors_only = error_cases[~error_cases['state_correct'] & (error_cases['intensity_error'] < 2)]
        intensity_errors_only = error_cases[error_cases['state_correct'] & (error_cases['intensity_error'] >= 2)]
        both_errors = error_cases[~error_cases['state_correct'] & (error_cases['intensity_error'] >= 2)]

        # Select from each category
        n_state = min(len(state_errors_only), n_cases // 3)
        n_intensity = min(len(intensity_errors_only), n_cases // 3)
        n_both = min(len(both_errors), n_cases - n_state - n_intensity)

        selected = pd.concat([
            state_errors_only.head(n_state),
            intensity_errors_only.head(n_intensity),
            both_errors.head(n_both)
        ])

        # Fill remaining with any errors
        if len(selected) < n_cases:
            remaining = error_cases[~error_cases['id'].isin(selected['id'])]
            selected = pd.concat([selected, remaining.head(n_cases - len(selected))])

        return selected

    def analyze_failure_case(self, row):
        """
        Analyze a single failure case and explain why it failed

        Args:
            row: DataFrame row with failure case

        Returns:
            Dictionary with analysis
        """
        reasons = []

        # Check text quality
        text = row['journal_text']
        text_length = len(str(text))

        if text_length < 20:
            reasons.append("Very short text - insufficient information for model")

        # Check for ambiguity
        ambiguous_phrases = ['idk', 'i guess', 'not sure', 'kinda', 'lowkey', 'somehow', 'strangely']
        if any(phrase in text.lower() for phrase in ambiguous_phrases):
            reasons.append("Ambiguous language - user expressing uncertainty")

        # Check for conflicting signals in text
        positive_words = ['calm', 'peaceful', 'clear', 'focused', 'better', 'lighter', 'grounded']
        negative_words = ['exhausted', 'flooded', 'racing', 'restless', 'overwhelmed', 'heavy', 'distracted']

        has_positive = any(word in text.lower() for word in positive_words)
        has_negative = any(word in text.lower() for word in negative_words)

        if has_positive and has_negative:
            reasons.append("Mixed sentiment in text - both positive and negative emotions")

        # Check reflection quality
        if row['reflection_quality'] in ['vague', 'conflicted']:
            reasons.append(f"Low reflection quality ({row['reflection_quality']}) - unclear emotional expression")

        # Check conflicting metadata
        if row['stress_level'] > 3 and row['energy_level'] > 3:
            reasons.append("Conflicting signals: high stress + high energy")

        if row['stress_level'] > 4 and row['true_state'] == 'calm':
            reasons.append("Conflicting label: labeled 'calm' despite high stress (possible labeling noise)")

        # Check missing data
        if pd.isna(row['sleep_hours']):
            reasons.append("Missing sleep data - important contextual feature")

        # Low confidence
        if row['confidence'] < 0.5:
            reasons.append(f"Low model confidence ({row['confidence']:.2f}) - ambiguous input pattern")

        if not reasons:
            reasons.append("Complex case - subtle patterns not captured by model")

        return {
            'id': row['id'],
            'reasons': reasons,
            'text': text,
            'true_state': row['true_state'],
            'predicted_state': row['predicted_state'],
            'true_intensity': row['true_intensity'],
            'predicted_intensity': row['predicted_intensity']
        }

    def generate_error_analysis_report(self, failure_cases, output_path):
        """
        Generate comprehensive error analysis report

        Args:
            failure_cases: DataFrame with failure cases
            output_path: Path to save report

        Returns:
            Report content as string
        """
        report = []
        report.append("# ERROR ANALYSIS REPORT")
        report.append("\n## Overview\n")
        report.append(f"Total failure cases analyzed: {len(failure_cases)}\n")

        report.append("\n## Individual Failure Case Analysis\n")

        for idx, row in failure_cases.iterrows():
            analysis = self.analyze_failure_case(row)

            report.append(f"\n### Case {analysis['id']}\n")
            report.append(f"**Journal Text:**  \n> \"{analysis['text']}\"\n")
            report.append(f"\n**Ground Truth:**")
            report.append(f"- Emotional State: `{analysis['true_state']}`")
            report.append(f"- Intensity: `{analysis['true_intensity']}`\n")
            report.append(f"**Predictions:**")
            report.append(f"- Emotional State: `{analysis['predicted_state']}`")
            report.append(f"- Intensity: `{analysis['predicted_intensity']:.1f}`")
            report.append(f"- Confidence: `{row['confidence']:.3f}`\n")
            report.append(f"**Why the model failed:**")

            for reason in analysis['reasons']:
                report.append(f"- {reason}")

            report.append("\n---")

        # Summary insights
        report.append("\n\n## Summary of Common Failure Patterns\n")

        # Analyze common reasons
        all_reasons = []
        for idx, row in failure_cases.iterrows():
            analysis = self.analyze_failure_case(row)
            all_reasons.extend(analysis['reasons'])

        reason_counts = pd.Series(all_reasons).value_counts()

        report.append("### Most Common Issues:\n")
        for reason, count in reason_counts.head(8).items():
            report.append(f"{count}. {reason}")

        # Recommendations
        report.append("\n\n## Recommendations for Improvement\n")
        report.append("\n### Data Quality")
        report.append("- **Collect more detailed journal entries**: Many failures occur with very short text")
        report.append("- **Improve label quality**: Some cases show conflicting labels (e.g., 'calm' with stress_level=5)")
        report.append("- **Add more contextual features**: Previous session outcomes, recent life events")
        report.append("- **Request clarification prompts**: When reflection_quality is 'vague', ask follow-up questions\n")

        report.append("\n### Model Improvements")
        report.append("- **Use ensemble methods**: Combine multiple models for more robust predictions")
        report.append("- **Add uncertainty-aware training**: Weight samples by reflection quality")
        report.append("- **Use contextual embeddings**: Fine-tune a small BERT model on mental health text")
        report.append("- **Add temporal features**: Track mood trends over multiple sessions\n")

        report.append("\n### System Improvements")
        report.append("- **Implement active learning**: Flag uncertain cases for human review")
        report.append("- **Add explanation interface**: Show which text phrases influenced predictions")
        report.append("- **Create feedback loop**: Allow users to correct predictions to improve model")
        report.append("- **Add anomaly detection**: Flag unusual input patterns for manual review")

        report_text = '\n'.join(report)

        # Save to file
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report_text)

        print(f"\nError analysis saved to {output_path}")

        return report_text


from config import TEXT_COLUMN
