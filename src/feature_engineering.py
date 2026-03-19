"""
Feature Engineering Module
Handles text feature extraction and derived feature creation
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from config import (
    TEXT_COLUMN, TFIDF_MAX_FEATURES, TFIDF_MIN_DF,
    TFIDF_MAX_DF, TFIDF_NGRAM_RANGE, MIN_TEXT_LENGTH
)


class FeatureEngineer:
    """
    Creates text features and derived features from raw data
    """

    def __init__(self):
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=TFIDF_MAX_FEATURES,
            min_df=TFIDF_MIN_DF,
            max_df=TFIDF_MAX_DF,
            ngram_range=TFIDF_NGRAM_RANGE,
            strip_accents='unicode',
            lowercase=True,
            stop_words='english'
        )

    def extract_text_features(self, df, fit=True):
        """
        Extract TF-IDF features from journal text

        Args:
            df: DataFrame with cleaned text
            fit: Whether to fit the vectorizer

        Returns:
            DataFrame with TF-IDF features
        """
        texts = df[TEXT_COLUMN].fillna('no entry').astype(str)

        if fit:
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(texts)
        else:
            tfidf_matrix = self.tfidf_vectorizer.transform(texts)

        # Convert to DataFrame
        tfidf_df = pd.DataFrame(
            tfidf_matrix.toarray(),
            columns=[f'tfidf_{i}' for i in range(tfidf_matrix.shape[1])],
            index=df.index
        )

        return tfidf_df

    def create_derived_features(self, df):
        """
        Create derived features from existing columns

        Derived features:
        - sleep_quality: categorical (low/medium/high)
        - stress_energy_ratio: numerical
        - is_night: binary flag
        - is_morning: binary flag
        - text_length: numerical
        - text_length_category: categorical (very_short/short/medium/long)
        - has_negative_words: binary flag
        - has_positive_words: binary flag
        - session_duration_category: categorical
        """
        df = df.copy()

        # Get original values before normalization (if available)
        # Note: We need to create these features BEFORE normalization

        # Sleep quality
        def categorize_sleep(hours):
            if pd.isna(hours):
                return 'unknown'
            if hours < 5:
                return 'low'
            elif hours < 7:
                return 'medium'
            else:
                return 'high'

        df['sleep_quality'] = df['sleep_hours'].apply(categorize_sleep)

        # Stress-energy ratio (handle division by zero)
        df['stress_energy_ratio'] = df.apply(
            lambda x: x['stress_level'] / (x['energy_level'] + 0.1) if pd.notna(x['stress_level']) and pd.notna(x['energy_level']) else 1.0,
            axis=1
        )

        # Time-based flags
        df['is_night'] = df['time_of_day'].apply(lambda x: 1 if x == 'night' else 0)
        df['is_morning'] = df['time_of_day'].apply(lambda x: 1 if x in ['morning', 'early_morning'] else 0)
        df['is_evening'] = df['time_of_day'].apply(lambda x: 1 if x == 'evening' else 0)

        # Text-based features
        df['text_length'] = df[TEXT_COLUMN].astype(str).apply(len)
        df['is_very_short_text'] = (df['text_length'] < MIN_TEXT_LENGTH).astype(int)

        # Text length category
        def categorize_text_length(length):
            if length < 30:
                return 'very_short'
            elif length < 100:
                return 'short'
            elif length < 200:
                return 'medium'
            else:
                return 'long'

        df['text_length_category'] = df['text_length'].apply(categorize_text_length)

        # Negative and positive word flags
        negative_words = [
            'exhausted', 'flooded', 'heavy', 'racing', 'distracted',
            'restless', 'uneasy', 'fidgety', 'jumpy', 'tense',
            'overwhelmed', 'pressure', 'drained', 'tired', 'off',
            'stuck', 'chaos', 'scattered', 'busy', 'wound'
        ]

        positive_words = [
            'calm', 'peaceful', 'clear', 'focused', 'settled',
            'lighter', 'grounded', 'organized', 'ease', 'relaxed',
            'better', 'helped', 'slow', 'soften', 'quiet'
        ]

        df['has_negative_words'] = df[TEXT_COLUMN].astype(str).apply(
            lambda x: 1 if any(word in x.lower() for word in negative_words) else 0
        )

        df['has_positive_words'] = df[TEXT_COLUMN].astype(str).apply(
            lambda x: 1 if any(word in x.lower() for word in positive_words) else 0
        )

        # Sentiment balance
        df['sentiment_balance'] = df['has_positive_words'] - df['has_negative_words']

        # Session duration category
        def categorize_duration(minutes):
            if pd.isna(minutes):
                return 'unknown'
            if minutes < 5:
                return 'very_short'
            elif minutes < 15:
                return 'short'
            elif minutes < 25:
                return 'medium'
            else:
                return 'long'

        df['duration_category'] = df['duration_min'].apply(categorize_duration)

        # Interaction features
        df['low_energy_high_stress'] = ((df['energy_level'] < 2) & (df['stress_level'] > 3)).astype(int)
        df['high_energy_low_stress'] = ((df['energy_level'] > 3) & (df['stress_level'] < 2)).astype(int)

        return df

    def get_feature_names(self):
        """
        Get list of all text feature names
        """
        return [f'tfidf_{i}' for i in range(TFIDF_MAX_FEATURES)]

    def get_derived_feature_names(self):
        """
        Get list of derived feature names
        """
        return [
            'sleep_quality',
            'stress_energy_ratio',
            'is_night',
            'is_morning',
            'is_evening',
            'text_length',
            'is_very_short_text',
            'text_length_category',
            'has_negative_words',
            'has_positive_words',
            'sentiment_balance',
            'duration_category',
            'low_energy_high_stress',
            'high_energy_low_stress'
        ]
