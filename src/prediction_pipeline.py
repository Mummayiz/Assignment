"""
Complete Prediction Pipeline
Orchestrates the entire ML system from data loading to predictions
"""

import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split

from config import (
    TRAIN_PATH, TEST_PATH, PREDICTIONS_PATH, OUTPUT_DIR, MODELS_DIR,
    TEXT_COLUMN, CATEGORICAL_FEATURES, NUMERICAL_FEATURES,
    STATE_TARGET, INTENSITY_TARGET, RANDOM_STATE
)
from data_preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from models import EmotionalStateClassifier, IntensityPredictor
from decision_engine import DecisionEngine
from uncertainty import UncertaintyEstimator


class PredictionPipeline:
    """
    End-to-end pipeline for:
    1. Loading and preprocessing data
    2. Feature engineering
    3. Training models (text-only and combined)
    4. Making predictions
    5. Uncertainty estimation
    6. Decision recommendations
    """

    def __init__(self):
        self.preprocessor = DataPreprocessor()
        self.feature_engineer = FeatureEngineer()
        self.state_classifier_text_only = None
        self.state_classifier_combined = None
        self.intensity_predictor_text_only = None
        self.intensity_predictor_combined = None
        self.decision_engine = DecisionEngine()
        self.uncertainty_estimator = UncertaintyEstimator()

        # Store original data for analysis
        self.train_data_original = None
        self.test_data_original = None

        # Create output directories
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        os.makedirs(MODELS_DIR, exist_ok=True)

    def load_data(self):
        """Load training and test data"""
        print("Loading data...")
        self.train_data_original = pd.read_csv(TRAIN_PATH)
        self.test_data_original = pd.read_csv(TEST_PATH)

        print(f"Training samples: {len(self.train_data_original)}")
        print(f"Test samples: {len(self.test_data_original)}")

        return self.train_data_original, self.test_data_original

    def preprocess_data(self, train_df, test_df):
        """
        Preprocess training and test data

        Returns:
            Preprocessed training and test DataFrames
        """
        print("\nPreprocessing data...")

        # Preprocess training data (fit transformers)
        train_processed = self.preprocessor.preprocess(
            train_df, fit=True, has_labels=True
        )

        # Preprocess test data (use fitted transformers)
        test_processed = self.preprocessor.preprocess(
            test_df, fit=False, has_labels=False
        )

        print("Data preprocessing complete.")
        return train_processed, test_processed

    def engineer_features(self, train_df, test_df):
        """
        Create features from preprocessed data

        Returns:
            Feature DataFrames and combined DataFrames
        """
        print("\nEngineering features...")

        # Store original (non-normalized) values for decision engine
        train_df['original_stress_level'] = self.train_data_original['stress_level']
        train_df['original_energy_level'] = self.train_data_original['energy_level']
        test_df['original_stress_level'] = self.test_data_original['stress_level']
        test_df['original_energy_level'] = self.test_data_original['energy_level']

        # Also store original categorical values
        train_df['time_of_day_original'] = self.train_data_original['time_of_day']
        test_df['time_of_day_original'] = self.test_data_original['time_of_day']

        # Create derived features BEFORE text feature extraction
        # (so we have access to non-normalized values)
        train_derived = self.feature_engineer.create_derived_features(train_df)
        test_derived = self.feature_engineer.create_derived_features(test_df)

        # Extract text features (TF-IDF)
        train_text_features = self.feature_engineer.extract_text_features(
            self.train_data_original, fit=True
        )
        test_text_features = self.feature_engineer.extract_text_features(
            self.test_data_original, fit=False
        )

        # Combine text features with metadata
        # Metadata: encoded categorical + normalized numerical + derived features
        metadata_cols = CATEGORICAL_FEATURES + NUMERICAL_FEATURES + [
            'stress_energy_ratio', 'is_night', 'is_morning', 'is_evening',
            'text_length', 'is_very_short_text', 'has_negative_words',
            'has_positive_words', 'sentiment_balance', 'low_energy_high_stress',
            'high_energy_low_stress'
        ]

        train_metadata = train_derived[metadata_cols]
        test_metadata = test_derived[metadata_cols]

        # Combined features
        train_combined = pd.concat([train_text_features, train_metadata], axis=1)
        test_combined = pd.concat([test_text_features, test_metadata], axis=1)

        print(f"Text features: {train_text_features.shape[1]}")
        print(f"Metadata features: {train_metadata.shape[1]}")
        print(f"Combined features: {train_combined.shape[1]}")

        return {
            'train_text': train_text_features,
            'test_text': test_text_features,
            'train_combined': train_combined,
            'test_combined': test_combined,
            'train_full': train_derived,
            'test_full': test_derived
        }

    def train_models(self, features_dict, train_df):
        """
        Train both text-only and combined models for state and intensity

        Args:
            features_dict: Dictionary with feature DataFrames
            train_df: Preprocessed training DataFrame with targets

        Returns:
            Dictionary with trained models and evaluation results
        """
        print("\n" + "="*60)
        print("TRAINING MODELS")
        print("="*60)

        results = {}

        # Get targets
        y_state = train_df[STATE_TARGET]
        y_intensity = train_df[INTENSITY_TARGET]

        # === EMOTIONAL STATE CLASSIFICATION ===
        print("\n--- Emotional State Classification ---")

        # Text-only model
        print("\n1. Training text-only state classifier...")
        self.state_classifier_text_only = EmotionalStateClassifier(model_type='xgboost')

        X_train, X_val, y_train, y_val = train_test_split(
            features_dict['train_text'], y_state,
            test_size=0.2, random_state=RANDOM_STATE, stratify=y_state
        )

        self.state_classifier_text_only.train(X_train, y_train, X_val, y_val)
        results['state_text_only'] = self.state_classifier_text_only.evaluate(X_val, y_val)
        print(f"   Text-only validation accuracy: {results['state_text_only']['accuracy']:.4f}")

        # Combined model
        print("\n2. Training combined state classifier...")
        self.state_classifier_combined = EmotionalStateClassifier(model_type='xgboost')

        X_train_c, X_val_c, y_train_c, y_val_c = train_test_split(
            features_dict['train_combined'], y_state,
            test_size=0.2, random_state=RANDOM_STATE, stratify=y_state
        )

        self.state_classifier_combined.train(X_train_c, y_train_c, X_val_c, y_val_c)
        results['state_combined'] = self.state_classifier_combined.evaluate(X_val_c, y_val_c)
        print(f"   Combined validation accuracy: {results['state_combined']['accuracy']:.4f}")

        # === INTENSITY PREDICTION ===
        print("\n--- Intensity Prediction (Regression) ---")

        # Text-only model
        print("\n3. Training text-only intensity predictor...")
        self.intensity_predictor_text_only = IntensityPredictor(model_type='xgboost')

        X_train_i, X_val_i, y_train_i, y_val_i = train_test_split(
            features_dict['train_text'], y_intensity,
            test_size=0.2, random_state=RANDOM_STATE
        )

        self.intensity_predictor_text_only.train(X_train_i, y_train_i, X_val_i, y_val_i)
        results['intensity_text_only'] = self.intensity_predictor_text_only.evaluate(X_val_i, y_val_i)
        print(f"   Text-only validation RMSE: {results['intensity_text_only']['rmse']:.4f}")
        print(f"   Text-only validation MAE: {results['intensity_text_only']['mae']:.4f}")

        # Combined model
        print("\n4. Training combined intensity predictor...")
        self.intensity_predictor_combined = IntensityPredictor(model_type='xgboost')

        X_train_ic, X_val_ic, y_train_ic, y_val_ic = train_test_split(
            features_dict['train_combined'], y_intensity,
            test_size=0.2, random_state=RANDOM_STATE
        )

        self.intensity_predictor_combined.train(X_train_ic, y_train_ic, X_val_ic, y_val_ic)
        results['intensity_combined'] = self.intensity_predictor_combined.evaluate(X_val_ic, y_val_ic)
        print(f"   Combined validation RMSE: {results['intensity_combined']['rmse']:.4f}")
        print(f"   Combined validation MAE: {results['intensity_combined']['mae']:.4f}")

        print("\nModel training complete!")

        return results

    def make_predictions(self, features_dict, test_df_full):
        """
        Make predictions on test data using the combined model

        Args:
            features_dict: Dictionary with feature DataFrames
            test_df_full: Full test DataFrame with all features

        Returns:
            DataFrame with predictions and confidence scores
        """
        print("\n" + "="*60)
        print("MAKING PREDICTIONS")
        print("="*60)

        # Use combined models for final predictions
        print("\nPredicting emotional states...")
        state_predictions = self.state_classifier_combined.predict(features_dict['test_combined'])
        state_probs = self.state_classifier_combined.predict_proba(features_dict['test_combined'])

        # Decode state predictions back to labels
        state_labels = self.preprocessor.state_encoder.inverse_transform(state_predictions)

        print("Predicting intensity...")
        intensity_predictions = self.intensity_predictor_combined.predict_rounded(
            features_dict['test_combined']
        )

        # Compute confidence scores
        print("Computing confidence scores...")
        test_df_with_predictions = test_df_full.copy()
        test_df_with_predictions['predicted_state'] = state_labels
        test_df_with_predictions['predicted_intensity'] = intensity_predictions

        confidence_scores = self.uncertainty_estimator.compute_confidence(
            test_df_with_predictions,
            state_probs,
            text_column=TEXT_COLUMN
        )

        uncertain_flags = self.uncertainty_estimator.flag_uncertain(confidence_scores)

        # Add to DataFrame
        test_df_with_predictions['confidence'] = confidence_scores
        test_df_with_predictions['uncertain_flag'] = uncertain_flags

        print(f"   Average confidence: {confidence_scores.mean():.4f}")
        print(f"   Uncertain predictions: {uncertain_flags.sum()} / {len(uncertain_flags)}")

        return test_df_with_predictions, state_probs

    def generate_recommendations(self, predictions_df):
        """
        Generate action recommendations using decision engine

        Args:
            predictions_df: DataFrame with predictions and features

        Returns:
            DataFrame with recommendations added
        """
        print("\nGenerating recommendations...")

        recommendations_df = self.decision_engine.batch_decide(
            predictions_df,
            state_col='predicted_state',
            intensity_col='predicted_intensity',
            stress_col='stress_level',
            energy_col='energy_level',
            time_col='time_of_day_original',
            original_stress_col='original_stress_level',
            original_energy_col='original_energy_level'
        )

        return recommendations_df

    def save_predictions(self, predictions_df):
        """
        Save predictions to CSV file

        Args:
            predictions_df: DataFrame with all predictions and recommendations
        """
        print(f"\nSaving predictions to {PREDICTIONS_PATH}...")

        # Select required columns
        output_df = predictions_df[[
            'id',
            'predicted_state',
            'predicted_intensity',
            'confidence',
            'uncertain_flag',
            'what_to_do',
            'when_to_do'
        ]].copy()

        # Round confidence to 4 decimal places
        output_df['confidence'] = output_df['confidence'].round(4)

        # Save to CSV
        output_df.to_csv(PREDICTIONS_PATH, index=False)

        print(f"Predictions saved! ({len(output_df)} rows)")

        return output_df

    def analyze_feature_importance(self, features_dict, train_df):
        """
        Analyze feature importance for both models

        Returns:
            Dictionary with importance DataFrames
        """
        print("\n" + "="*60)
        print("FEATURE IMPORTANCE ANALYSIS")
        print("="*60)

        results = {}

        # State classifier - Combined model
        print("\n--- Emotional State Classifier (Combined) ---")
        feature_names_combined = list(features_dict['train_combined'].columns)
        state_importance = self.state_classifier_combined.get_feature_importance(feature_names_combined)

        if state_importance is not None:
            print("\nTop 15 most important features:")
            print(state_importance.head(15).to_string(index=False))
            results['state_combined'] = state_importance

        # Intensity predictor - Combined model
        print("\n--- Intensity Predictor (Combined) ---")
        intensity_importance = self.intensity_predictor_combined.get_feature_importance(feature_names_combined)

        if intensity_importance is not None:
            print("\nTop 15 most important features:")
            print(intensity_importance.head(15).to_string(index=False))
            results['intensity_combined'] = intensity_importance

        # Analyze text vs metadata contribution
        print("\n--- Text vs Metadata Feature Importance ---")
        self._analyze_feature_groups(state_importance, intensity_importance)

        return results

    def _analyze_feature_groups(self, state_importance, intensity_importance):
        """
        Analyze importance of text features vs metadata features
        """
        if state_importance is not None:
            text_features = state_importance[state_importance['feature'].str.startswith('tfidf_')]
            metadata_features = state_importance[~state_importance['feature'].str.startswith('tfidf_')]

            print("\nEmotional State Classifier:")
            print(f"  Text features total importance: {text_features['importance'].sum():.4f}")
            print(f"  Metadata features total importance: {metadata_features['importance'].sum():.4f}")

        if intensity_importance is not None:
            text_features = intensity_importance[intensity_importance['feature'].str.startswith('tfidf_')]
            metadata_features = intensity_importance[~intensity_importance['feature'].str.startswith('tfidf_')]

            print("\nIntensity Predictor:")
            print(f"  Text features total importance: {text_features['importance'].sum():.4f}")
            print(f"  Metadata features total importance: {metadata_features['importance'].sum():.4f}")

    def run_ablation_study(self, features_dict, train_df):
        """
        Compare text-only vs combined models

        Returns:
            Dictionary with comparison results
        """
        print("\n" + "="*60)
        print("ABLATION STUDY: Text-Only vs Text+Metadata")
        print("="*60)

        results = {}

        # Get targets
        y_state = train_df[STATE_TARGET]
        y_intensity = train_df[INTENSITY_TARGET]

        # Emotional State Classification
        print("\n--- Emotional State Classification ---")

        # Text-only
        X_train_t, X_val_t, y_train_s, y_val_s = train_test_split(
            features_dict['train_text'], y_state,
            test_size=0.2, random_state=RANDOM_STATE, stratify=y_state
        )
        text_only_metrics = self.state_classifier_text_only.evaluate(X_val_t, y_val_s)
        print(f"Text-only accuracy: {text_only_metrics['accuracy']:.4f}")
        results['state_text_only_acc'] = text_only_metrics['accuracy']

        # Combined
        X_train_c, X_val_c, y_train_c, y_val_c = train_test_split(
            features_dict['train_combined'], y_state,
            test_size=0.2, random_state=RANDOM_STATE, stratify=y_state
        )
        combined_metrics = self.state_classifier_combined.evaluate(X_val_c, y_val_c)
        print(f"Combined accuracy: {combined_metrics['accuracy']:.4f}")
        results['state_combined_acc'] = combined_metrics['accuracy']

        improvement = (combined_metrics['accuracy'] - text_only_metrics['accuracy']) * 100
        print(f"Improvement: {improvement:+.2f}%")
        results['state_improvement'] = improvement

        # Intensity Prediction
        print("\n--- Intensity Prediction ---")

        # Text-only
        X_train_ti, X_val_ti, y_train_i, y_val_i = train_test_split(
            features_dict['train_text'], y_intensity,
            test_size=0.2, random_state=RANDOM_STATE
        )
        text_only_int_metrics = self.intensity_predictor_text_only.evaluate(X_val_ti, y_val_i)
        print(f"Text-only RMSE: {text_only_int_metrics['rmse']:.4f}")
        print(f"Text-only MAE: {text_only_int_metrics['mae']:.4f}")
        results['intensity_text_only_rmse'] = text_only_int_metrics['rmse']
        results['intensity_text_only_mae'] = text_only_int_metrics['mae']

        # Combined
        X_train_ci, X_val_ci, y_train_ci, y_val_ci = train_test_split(
            features_dict['train_combined'], y_intensity,
            test_size=0.2, random_state=RANDOM_STATE
        )
        combined_int_metrics = self.intensity_predictor_combined.evaluate(X_val_ci, y_val_ci)
        print(f"Combined RMSE: {combined_int_metrics['rmse']:.4f}")
        print(f"Combined MAE: {combined_int_metrics['mae']:.4f}")
        results['intensity_combined_rmse'] = combined_int_metrics['rmse']
        results['intensity_combined_mae'] = combined_int_metrics['mae']

        rmse_improvement = (text_only_int_metrics['rmse'] - combined_int_metrics['rmse']) / text_only_int_metrics['rmse'] * 100
        mae_improvement = (text_only_int_metrics['mae'] - combined_int_metrics['mae']) / text_only_int_metrics['mae'] * 100
        print(f"RMSE improvement: {rmse_improvement:+.2f}%")
        print(f"MAE improvement: {mae_improvement:+.2f}%")
        results['intensity_rmse_improvement'] = rmse_improvement
        results['intensity_mae_improvement'] = mae_improvement

        return results

    def save_models(self):
        """Save trained models to disk"""
        print("\nSaving models...")

        joblib.dump(self.preprocessor, os.path.join(MODELS_DIR, 'preprocessor.pkl'))
        joblib.dump(self.feature_engineer, os.path.join(MODELS_DIR, 'feature_engineer.pkl'))
        joblib.dump(self.state_classifier_combined, os.path.join(MODELS_DIR, 'state_classifier.pkl'))
        joblib.dump(self.intensity_predictor_combined, os.path.join(MODELS_DIR, 'intensity_predictor.pkl'))

        print("Models saved successfully!")

    def run_full_pipeline(self):
        """
        Execute the complete pipeline from data loading to predictions

        Returns:
            Dictionary with results and predictions
        """
        print("="*60)
        print("ARVYAX ML SYSTEM - FULL PIPELINE")
        print("="*60)

        # 1. Load data
        train_raw, test_raw = self.load_data()

        # 2. Preprocess
        train_processed, test_processed = self.preprocess_data(train_raw, test_raw)

        # 3. Engineer features
        features_dict = self.engineer_features(train_processed, test_processed)

        # 4. Train models
        training_results = self.train_models(features_dict, train_processed)

        # 5. Ablation study
        ablation_results = self.run_ablation_study(features_dict, train_processed)

        # 6. Feature importance
        importance_results = self.analyze_feature_importance(features_dict, train_processed)

        # 7. Make predictions on test set
        predictions_df, state_probs = self.make_predictions(
            features_dict, features_dict['test_full']
        )

        # 8. Generate recommendations
        predictions_df = self.generate_recommendations(predictions_df)

        # 9. Save predictions
        output_df = self.save_predictions(predictions_df)

        # 10. Save models
        self.save_models()

        print("\n" + "="*60)
        print("PIPELINE COMPLETE!")
        print("="*60)

        return {
            'predictions': output_df,
            'predictions_full': predictions_df,
            'training_results': training_results,
            'ablation_results': ablation_results,
            'importance_results': importance_results,
            'features_dict': features_dict,
            'train_processed': train_processed
        }
