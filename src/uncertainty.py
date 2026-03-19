"""
Uncertainty Modeling Module
Computes confidence scores and uncertainty flags
"""

import numpy as np
import pandas as pd
from config import CONFIDENCE_THRESHOLD, MIN_TEXT_LENGTH


class UncertaintyEstimator:
    """
    Computes confidence scores and detects uncertain predictions

    Confidence is reduced when:
    - Model probability is low
    - Text is very short
    - There are missing values
    - There are conflicting signals (high energy + high stress)
    """

    def __init__(self, confidence_threshold=CONFIDENCE_THRESHOLD):
        self.confidence_threshold = confidence_threshold

    def compute_base_confidence(self, probabilities, is_classification=True):
        """
        Compute base confidence from model predictions

        Args:
            probabilities: Prediction probabilities or uncertainty estimates
            is_classification: Whether this is from a classifier (True) or regressor (False)

        Returns:
            Array of confidence scores (0-1)
        """
        if is_classification:
            # For classification: max probability across classes
            return np.max(probabilities, axis=1)
        else:
            # For regression: we don't have direct probabilities
            # Use a placeholder (will be adjusted by modifiers)
            return np.ones(len(probabilities)) * 0.75

    def compute_text_quality_penalty(self, text_series):
        """
        Reduce confidence for very short or low-quality text

        Args:
            text_series: Series of text entries

        Returns:
            Array of penalties (0-1, where 1 = no penalty)
        """
        text_lengths = text_series.astype(str).apply(len)

        penalties = np.ones(len(text_series))

        # Very short text (< 10 chars) - reduce confidence by 30%
        penalties[text_lengths < MIN_TEXT_LENGTH] = 0.7

        # Short text (< 30 chars) - reduce confidence by 15%
        penalties[(text_lengths >= MIN_TEXT_LENGTH) & (text_lengths < 30)] = 0.85

        return penalties

    def compute_missing_value_penalty(self, df, important_features):
        """
        Reduce confidence when important features are missing

        Args:
            df: DataFrame with features
            important_features: List of feature names to check

        Returns:
            Array of penalties (0-1, where 1 = no penalty)
        """
        penalties = np.ones(len(df))

        for feature in important_features:
            if feature in df.columns:
                missing_mask = df[feature].isna()
                # Reduce confidence by 10% for each missing important feature
                penalties[missing_mask] *= 0.9

        return penalties

    def compute_conflicting_signal_penalty(self, df):
        """
        Reduce confidence when there are conflicting signals
        e.g., high energy + high stress, or low energy + low stress but predicted as 'focused'

        Args:
            df: DataFrame with features and predictions

        Returns:
            Array of penalties (0-1, where 1 = no penalty)
        """
        penalties = np.ones(len(df))

        # Need original (non-normalized) values
        if 'original_stress_level' in df.columns and 'original_energy_level' in df.columns:
            stress = df['original_stress_level']
            energy = df['original_energy_level']

            # High energy + High stress = conflicting (both above 3)
            conflicting_high = (energy > 3) & (stress > 3)
            penalties[conflicting_high] *= 0.85

            # Low energy + High stress = difficult situation, but not necessarily conflicting
            # This is actually a clear signal, so no penalty

            # Predicted 'focused' but low energy - suspicious
            if 'predicted_state' in df.columns:
                focused_low_energy = (df['predicted_state'] == 'focused') & (energy < 2)
                penalties[focused_low_energy] *= 0.9

                # Predicted 'calm' but high stress - suspicious
                calm_high_stress = (df['predicted_state'] == 'calm') & (stress > 4)
                penalties[calm_high_stress] *= 0.9

        return penalties

    def compute_confidence(self, df, state_probabilities, intensity_predictions=None,
                          text_column='journal_text'):
        """
        Compute overall confidence score incorporating all factors

        Args:
            df: DataFrame with features
            state_probabilities: Probabilities from state classifier
            intensity_predictions: Predictions from intensity regressor (optional)
            text_column: Name of text column

        Returns:
            Array of confidence scores (0-1)
        """
        # Base confidence from classifier
        base_confidence = self.compute_base_confidence(state_probabilities, is_classification=True)

        # Text quality penalty
        text_penalty = self.compute_text_quality_penalty(df[text_column])

        # Missing value penalty (check important features)
        important_features = ['sleep_hours', 'face_emotion_hint', 'previous_day_mood']
        missing_penalty = self.compute_missing_value_penalty(df, important_features)

        # Conflicting signal penalty
        conflict_penalty = self.compute_conflicting_signal_penalty(df)

        # Combine all factors
        final_confidence = base_confidence * text_penalty * missing_penalty * conflict_penalty

        # Clip to valid range
        final_confidence = np.clip(final_confidence, 0, 1)

        return final_confidence

    def flag_uncertain(self, confidence_scores):
        """
        Flag predictions as uncertain if confidence is below threshold

        Args:
            confidence_scores: Array of confidence scores

        Returns:
            Array of binary flags (1 = uncertain, 0 = confident)
        """
        return (confidence_scores < self.confidence_threshold).astype(int)

    def get_confidence_category(self, confidence):
        """
        Categorize confidence level

        Args:
            confidence: Confidence score (0-1)

        Returns:
            Category string
        """
        if confidence >= 0.8:
            return 'high'
        elif confidence >= 0.6:
            return 'medium'
        elif confidence >= 0.4:
            return 'low'
        else:
            return 'very_low'

    def explain_uncertainty(self, row, confidence, text_column='journal_text'):
        """
        Explain why a prediction has low confidence

        Args:
            row: DataFrame row with features
            confidence: Confidence score
            text_column: Name of text column

        Returns:
            List of reasons for uncertainty
        """
        reasons = []

        if confidence >= self.confidence_threshold:
            return reasons  # Not uncertain

        # Check text quality
        text_length = len(str(row[text_column]))
        if text_length < MIN_TEXT_LENGTH:
            reasons.append("very_short_text")
        elif text_length < 30:
            reasons.append("short_text")

        # Check missing values
        if pd.isna(row.get('sleep_hours')):
            reasons.append("missing_sleep_data")
        if pd.isna(row.get('face_emotion_hint')) or row.get('face_emotion_hint') == 'none':
            reasons.append("no_facial_emotion_hint")
        if pd.isna(row.get('previous_day_mood')):
            reasons.append("missing_previous_mood")

        # Check conflicting signals
        if 'original_stress_level' in row and 'original_energy_level' in row:
            stress = row['original_stress_level']
            energy = row['original_energy_level']

            if energy > 3 and stress > 3:
                reasons.append("conflicting_high_energy_high_stress")

            if row.get('predicted_state') == 'focused' and energy < 2:
                reasons.append("focused_but_low_energy")

            if row.get('predicted_state') == 'calm' and stress > 4:
                reasons.append("calm_but_high_stress")

        if not reasons:
            reasons.append("low_model_confidence")

        return reasons
