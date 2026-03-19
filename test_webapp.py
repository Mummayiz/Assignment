"""
Quick test script to verify the web app prediction functionality
"""

import sys
import os
import pandas as pd

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import joblib
from config import MODELS_DIR
from data_preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer

def test_single_prediction():
    """Test a single prediction to verify the system works"""

    print("="*60)
    print("TESTING WEB APP PREDICTION FUNCTIONALITY")
    print("="*60)

    # Load models
    print("Loading models...")
    preprocessor = joblib.load(os.path.join(MODELS_DIR, 'preprocessor.pkl'))
    feature_engineer = joblib.load(os.path.join(MODELS_DIR, 'feature_engineer.pkl'))
    state_classifier = joblib.load(os.path.join(MODELS_DIR, 'state_classifier.pkl'))
    intensity_predictor = joblib.load(os.path.join(MODELS_DIR, 'intensity_predictor.pkl'))

    # Test input
    test_input = {
        'id': 99999,
        'journal_text': "I woke up feeling overwhelmed and my mind is racing with everything I need to do.",
        'ambience_type': 'ocean',
        'duration_min': 15,
        'sleep_hours': 6.0,
        'energy_level': 2,
        'stress_level': 4,
        'time_of_day': 'morning',
        'previous_day_mood': 'mixed',
        'face_emotion_hint': 'tired_face',
        'reflection_quality': 'clear'
    }

    print("Test input:")
    print(f"  Journal: \"{test_input['journal_text']}\"")
    print(f"  Context: stress={test_input['stress_level']}, energy={test_input['energy_level']}, time={test_input['time_of_day']}")

    # Create DataFrame
    input_data = pd.DataFrame([test_input])

    # Store original values
    input_data['original_stress_level'] = test_input['stress_level']
    input_data['original_energy_level'] = test_input['energy_level']
    input_data['time_of_day_original'] = test_input['time_of_day']

    # Preprocess
    processed = preprocessor.preprocess(input_data, fit=False, has_labels=False)

    # Create derived features
    processed_with_derived = feature_engineer.create_derived_features(processed)

    # Extract text features
    text_features = feature_engineer.extract_text_features(input_data, fit=False)

    # Combine features in correct order (CATEGORICAL + NUMERICAL + DERIVED)
    metadata_cols = [
        'ambience_type', 'time_of_day', 'previous_day_mood', 'face_emotion_hint', 'reflection_quality',
        'duration_min', 'sleep_hours', 'energy_level', 'stress_level',
        'stress_energy_ratio', 'is_night', 'is_morning', 'is_evening',
        'text_length', 'is_very_short_text', 'has_negative_words',
        'has_positive_words', 'sentiment_balance', 'low_energy_high_stress',
        'high_energy_low_stress'
    ]

    metadata_features = processed_with_derived[metadata_cols]
    combined_features = pd.concat([text_features, metadata_features], axis=1)

    print(f"\\nFeatures shape: {combined_features.shape}")
    print(f"Feature columns: {list(combined_features.columns)[:5]}... (showing first 5)")

    # Make predictions
    print("\\nMaking predictions...")
    state_pred = state_classifier.predict(combined_features)[0]
    state_probs = state_classifier.predict_proba(combined_features)[0]
    state_label = preprocessor.state_encoder.inverse_transform([state_pred])[0]

    intensity_pred = intensity_predictor.predict_rounded(combined_features)[0]

    # Compute confidence
    confidence = max(state_probs)
    uncertain_flag = 1 if confidence < 0.6 else 0

    print("\\nResults:")
    print(f"  Predicted State: {state_label.upper()}")
    print(f"  Predicted Intensity: {intensity_pred}/5")
    print(f"  Confidence: {confidence:.3f} ({'LOW' if uncertain_flag else 'HIGH'})")
    print(f"  Uncertain Flag: {uncertain_flag}")

    print("\\n" + "="*60)
    print("TEST SUCCESSFUL - Web app should work correctly!")
    print("Access the web app at: http://localhost:8501")
    print("="*60)

if __name__ == "__main__":
    test_single_prediction()