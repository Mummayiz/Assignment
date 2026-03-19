"""
Machine Learning Models Module
Handles emotional state classification and intensity prediction
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    mean_squared_error, mean_absolute_error, r2_score
)
from config import RANDOM_STATE, TEST_SIZE
import warnings
warnings.filterwarnings('ignore')


class EmotionalStateClassifier:
    """
    Multi-class classifier for predicting emotional states:
    calm, focused, mixed, neutral, overwhelmed, restless
    """

    def __init__(self, model_type='xgboost'):
        """
        Args:
            model_type: 'logistic', 'random_forest', or 'xgboost'
        """
        self.model_type = model_type
        self.model = self._create_model()

    def _create_model(self):
        """Create the appropriate model based on type"""
        if self.model_type == 'logistic':
            return LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE,
                multi_class='multinomial',
                class_weight='balanced'
            )
        elif self.model_type == 'random_forest':
            return RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                class_weight='balanced',
                n_jobs=-1
            )
        elif self.model_type == 'xgboost':
            return XGBClassifier(
                n_estimators=200,
                max_depth=8,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=RANDOM_STATE,
                eval_metric='mlogloss',
                verbosity=0
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def train(self, X_train, y_train, X_val=None, y_val=None):
        """
        Train the classifier

        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)

        Returns:
            Training accuracy
        """
        self.model.fit(X_train, y_train)

        train_acc = accuracy_score(y_train, self.model.predict(X_train))

        if X_val is not None and y_val is not None:
            val_acc = accuracy_score(y_val, self.model.predict(X_val))
            return train_acc, val_acc

        return train_acc

    def predict(self, X):
        """Predict emotional state"""
        return self.model.predict(X)

    def predict_proba(self, X):
        """Get prediction probabilities"""
        return self.model.predict_proba(X)

    def evaluate(self, X, y):
        """
        Evaluate model performance

        Returns:
            Dictionary with metrics
        """
        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)

        # Get confidence (max probability for each prediction)
        confidences = np.max(y_proba, axis=1)

        return {
            'accuracy': accuracy_score(y, y_pred),
            'predictions': y_pred,
            'probabilities': y_proba,
            'confidences': confidences,
            'classification_report': classification_report(y, y_pred, zero_division=0),
            'confusion_matrix': confusion_matrix(y, y_pred)
        }

    def get_feature_importance(self, feature_names):
        """
        Get feature importance scores

        Returns:
            DataFrame with features and their importance scores
        """
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            # For logistic regression, average absolute coefficients
            importances = np.mean(np.abs(self.model.coef_), axis=0)
        else:
            return None

        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)

        return importance_df


class IntensityPredictor:
    """
    Predictor for emotional intensity (1-5 scale)

    Treating as regression problem since intensity is ordinal
    and we want to preserve the ordered relationship
    """

    def __init__(self, model_type='xgboost'):
        """
        Args:
            model_type: 'random_forest' or 'xgboost'
        """
        self.model_type = model_type
        self.model = self._create_model()

    def _create_model(self):
        """Create the appropriate model based on type"""
        if self.model_type == 'random_forest':
            return RandomForestRegressor(
                n_estimators=200,
                max_depth=12,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        elif self.model_type == 'xgboost':
            return XGBRegressor(
                n_estimators=200,
                max_depth=7,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=RANDOM_STATE,
                eval_metric='rmse',
                verbosity=0
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def train(self, X_train, y_train, X_val=None, y_val=None):
        """
        Train the regressor

        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)

        Returns:
            Training RMSE
        """
        self.model.fit(X_train, y_train)

        y_train_pred = self.predict(X_train)
        train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))

        if X_val is not None and y_val is not None:
            y_val_pred = self.predict(X_val)
            val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
            return train_rmse, val_rmse

        return train_rmse

    def predict(self, X):
        """
        Predict intensity (continuous, then clip to 1-5)
        """
        predictions = self.model.predict(X)
        # Clip to valid range
        predictions = np.clip(predictions, 1, 5)
        return predictions

    def predict_rounded(self, X):
        """
        Predict intensity and round to nearest integer (1-5)
        """
        predictions = self.predict(X)
        predictions = np.round(predictions).astype(int)
        predictions = np.clip(predictions, 1, 5)
        return predictions

    def evaluate(self, X, y):
        """
        Evaluate model performance

        Returns:
            Dictionary with metrics
        """
        y_pred = self.predict(X)
        y_pred_rounded = self.predict_rounded(X)

        return {
            'rmse': np.sqrt(mean_squared_error(y, y_pred)),
            'mae': mean_absolute_error(y, y_pred),
            'r2_score': r2_score(y, y_pred),
            'rounded_mae': mean_absolute_error(y, y_pred_rounded),
            'predictions': y_pred,
            'predictions_rounded': y_pred_rounded
        }

    def get_feature_importance(self, feature_names):
        """
        Get feature importance scores

        Returns:
            DataFrame with features and their importance scores
        """
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_

            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)

            return importance_df

        return None


def train_text_only_model(X_text, y, model_class, model_type='xgboost'):
    """
    Train a model using only text features

    Args:
        X_text: Text features (TF-IDF)
        y: Target variable
        model_class: EmotionalStateClassifier or IntensityPredictor
        model_type: Type of model to use

    Returns:
        Trained model and evaluation metrics
    """
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        X_text, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y if model_class == EmotionalStateClassifier else None
    )

    # Train model
    model = model_class(model_type=model_type)
    model.train(X_train, y_train, X_val, y_val)

    # Evaluate
    train_metrics = model.evaluate(X_train, y_train)
    val_metrics = model.evaluate(X_val, y_val)

    return model, train_metrics, val_metrics


def train_combined_model(X_combined, y, model_class, model_type='xgboost'):
    """
    Train a model using text + metadata features

    Args:
        X_combined: Combined features (text + metadata)
        y: Target variable
        model_class: EmotionalStateClassifier or IntensityPredictor
        model_type: Type of model to use

    Returns:
        Trained model and evaluation metrics
    """
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        X_combined, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y if model_class == EmotionalStateClassifier else None
    )

    # Train model
    model = model_class(model_type=model_type)
    model.train(X_train, y_train, X_val, y_val)

    # Evaluate
    train_metrics = model.evaluate(X_train, y_train)
    val_metrics = model.evaluate(X_val, y_val)

    return model, train_metrics, val_metrics
