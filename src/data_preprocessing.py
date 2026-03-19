"""
Data Preprocessing Module
Handles missing values, text cleaning, encoding, and normalization
"""

import pandas as pd
import numpy as np
import re
from sklearn.preprocessing import LabelEncoder, StandardScaler
from config import (
    TEXT_COLUMN, CATEGORICAL_FEATURES, NUMERICAL_FEATURES,
    STATE_TARGET, INTENSITY_TARGET
)


class DataPreprocessor:
    """
    Handles all data preprocessing tasks:
    - Missing value imputation
    - Text cleaning
    - Categorical encoding
    - Numerical normalization
    """

    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.numerical_medians = {}
        self.categorical_modes = {}
        self.state_encoder = None

    def clean_text(self, text):
        """
        Clean text data:
        - lowercase
        - fix common typos (teh -> the, tehn -> then)
        - remove extra whitespace
        - keep basic punctuation
        """
        if pd.isna(text) or text == '':
            return 'no entry'

        text = str(text).lower()

        # Fix common typos observed in the data
        text = re.sub(r'\bteh\b', 'the', text)
        text = re.sub(r'\btehn\b', 'then', text)
        text = re.sub(r'\bi\b', 'i', text)

        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()

        # Remove excessive ellipsis
        text = re.sub(r'\.{2,}', '.', text)

        return text

    def handle_missing_numerical(self, df, features, fit=True):
        """
        Handle missing numerical values using median imputation
        """
        df = df.copy()

        for feature in features:
            if feature in df.columns:
                if fit:
                    # Store median for future use
                    self.numerical_medians[feature] = df[feature].median()

                # Fill missing values with median
                df[feature].fillna(self.numerical_medians[feature], inplace=True)

        return df

    def handle_missing_categorical(self, df, features, fit=True):
        """
        Handle missing categorical values using mode imputation or 'unknown'
        """
        df = df.copy()

        for feature in features:
            if feature in df.columns:
                if fit:
                    # Store mode for future use
                    mode_value = df[feature].mode()
                    self.categorical_modes[feature] = mode_value[0] if len(mode_value) > 0 else 'unknown'

                # Fill missing values with mode or 'unknown'
                df[feature].fillna(self.categorical_modes.get(feature, 'unknown'), inplace=True)

        return df

    def encode_categorical(self, df, features, fit=True):
        """
        Label encode categorical features
        """
        df = df.copy()

        for feature in features:
            if feature in df.columns:
                if fit:
                    # Fit and transform
                    self.label_encoders[feature] = LabelEncoder()
                    df[feature] = self.label_encoders[feature].fit_transform(df[feature].astype(str))
                else:
                    # Transform only (handle unseen categories)
                    le = self.label_encoders[feature]
                    # Handle unseen categories by mapping to most common class
                    df[feature] = df[feature].apply(
                        lambda x: le.transform([x])[0] if x in le.classes_ else 0
                    )

        return df

    def normalize_numerical(self, df, features, fit=True):
        """
        Standardize numerical features using StandardScaler
        """
        df = df.copy()

        if fit:
            df[features] = self.scaler.fit_transform(df[features])
        else:
            df[features] = self.scaler.transform(df[features])

        return df

    def encode_target(self, df, target_col):
        """
        Encode target variable (emotional_state)
        """
        df = df.copy()

        if target_col in df.columns:
            self.state_encoder = LabelEncoder()
            df[target_col] = self.state_encoder.fit_transform(df[target_col])

        return df

    def preprocess(self, df, fit=True, has_labels=True):
        """
        Complete preprocessing pipeline

        Args:
            df: Input dataframe
            fit: Whether to fit transformers (True for train, False for test)
            has_labels: Whether the data has target labels

        Returns:
            Preprocessed dataframe
        """
        df = df.copy()

        # 1. Clean text
        df[TEXT_COLUMN] = df[TEXT_COLUMN].apply(self.clean_text)

        # 2. Handle missing values
        df = self.handle_missing_numerical(df, NUMERICAL_FEATURES, fit=fit)
        df = self.handle_missing_categorical(df, CATEGORICAL_FEATURES, fit=fit)

        # 3. Encode categorical features
        df = self.encode_categorical(df, CATEGORICAL_FEATURES, fit=fit)

        # 4. Encode target (only for training data)
        if has_labels and STATE_TARGET in df.columns:
            if fit:
                df = self.encode_target(df, STATE_TARGET)
            # Intensity is already numerical (1-5)

        # 5. Normalize numerical features (do this last)
        df = self.normalize_numerical(df, NUMERICAL_FEATURES, fit=fit)

        return df
