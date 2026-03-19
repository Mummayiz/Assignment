"""
Streamlit Web Application for ArvyaX ML System
Interactive interface for emotional state prediction and recommendations
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys
import os
import joblib

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from config import PREDICTIONS_PATH, MODELS_DIR, OUTPUT_DIR
from data_preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from decision_engine import DecisionEngine, SupportiveMessageGenerator
from uncertainty import UncertaintyEstimator

# Page configuration
st.set_page_config(
    page_title="ArvyaX ML System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 1.5rem;
        border-radius: 10px;
        background-color: #f0f2f6;
        margin: 1rem 0;
    }
    .confident {
        border-left: 5px solid #28a745;
    }
    .uncertain {
        border-left: 5px solid #ffc107;
    }
    .metric-card {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    """Load trained models from disk"""
    try:
        preprocessor = joblib.load(os.path.join(MODELS_DIR, 'preprocessor.pkl'))
        feature_engineer = joblib.load(os.path.join(MODELS_DIR, 'feature_engineer.pkl'))
        state_classifier = joblib.load(os.path.join(MODELS_DIR, 'state_classifier.pkl'))
        intensity_predictor = joblib.load(os.path.join(MODELS_DIR, 'intensity_predictor.pkl'))

        return preprocessor, feature_engineer, state_classifier, intensity_predictor
    except Exception as e:
        st.error(f"Error loading models: {e}")
        st.info("Please run 'python main.py' first to train the models.")
        return None, None, None, None


@st.cache_data
def load_predictions():
    """Load generated predictions"""
    try:
        return pd.read_csv(PREDICTIONS_PATH)
    except:
        return None


def predict_single_entry(journal_text, ambience_type, duration_min, sleep_hours,
                        energy_level, stress_level, time_of_day, previous_day_mood,
                        face_emotion_hint, reflection_quality,
                        preprocessor, feature_engineer, state_classifier, intensity_predictor):
    """
    Make prediction for a single journal entry
    """
    # Create DataFrame
    input_data = pd.DataFrame([{
        'id': 99999,
        'journal_text': journal_text,
        'ambience_type': ambience_type,
        'duration_min': duration_min,
        'sleep_hours': sleep_hours,
        'energy_level': energy_level,
        'stress_level': stress_level,
        'time_of_day': time_of_day,
        'previous_day_mood': previous_day_mood,
        'face_emotion_hint': face_emotion_hint,
        'reflection_quality': reflection_quality
    }])

    # Store original values
    input_data['original_stress_level'] = stress_level
    input_data['original_energy_level'] = energy_level
    input_data['time_of_day_original'] = time_of_day

    # Preprocess
    processed = preprocessor.preprocess(input_data, fit=False, has_labels=False)

    # Create derived features
    processed_with_derived = feature_engineer.create_derived_features(processed)

    # Extract text features
    text_features = feature_engineer.extract_text_features(input_data, fit=False)

    # Combine features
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

    # Make predictions
    state_pred = state_classifier.predict(combined_features)[0]
    state_probs = state_classifier.predict_proba(combined_features)[0]
    state_label = preprocessor.state_encoder.inverse_transform([state_pred])[0]

    intensity_pred = intensity_predictor.predict_rounded(combined_features)[0]

    # Compute confidence
    processed_with_derived['predicted_state'] = state_label
    processed_with_derived['predicted_intensity'] = intensity_pred

    uncertainty_estimator = UncertaintyEstimator()
    confidence = uncertainty_estimator.compute_confidence(
        processed_with_derived,
        state_probs.reshape(1, -1),
        text_column='journal_text'
    )[0]

    uncertain_flag = 1 if confidence < 0.6 else 0

    # Get recommendations
    decision_engine = DecisionEngine()
    what_to_do, when_to_do = decision_engine.decide(
        state_label, intensity_pred, stress_level, energy_level, time_of_day,
        original_stress=stress_level, original_energy=energy_level
    )

    # Generate supportive message
    message_gen = SupportiveMessageGenerator()
    supportive_message = message_gen.generate_message(state_label, what_to_do)

    return {
        'state': state_label,
        'intensity': intensity_pred,
        'confidence': confidence,
        'uncertain': uncertain_flag,
        'what_to_do': what_to_do,
        'when_to_do': when_to_do,
        'supportive_message': supportive_message,
        'state_probabilities': dict(zip(preprocessor.state_encoder.classes_, state_probs))
    }


def main():
    """Main Streamlit application"""

    # Header
    st.markdown('<h1 class="main-header">🧠 ArvyaX ML System</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; color: #666; font-size: 1.2rem;">Emotional State Prediction & Personalized Recommendations</p>', unsafe_allow_html=True)

    # Load models
    with st.spinner("Loading ML models..."):
        preprocessor, feature_engineer, state_classifier, intensity_predictor = load_models()

    if preprocessor is None:
        st.error("⚠️ Models not found. Please run `python main.py` first to train the models.")
        return

    st.success("✅ Models loaded successfully!")

    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Choose a page:",
        ["🔮 Make Prediction", "📊 View Test Predictions", "📈 System Analytics", "ℹ️ About"]
    )

    # ===== PAGE 1: MAKE PREDICTION =====
    if page == "🔮 Make Prediction":
        st.header("Make a New Prediction")
        st.markdown("Enter your journal entry and context to get personalized recommendations.")

        col1, col2 = st.columns([2, 1])

        with col1:
            st.subheader("Journal Entry")
            journal_text = st.text_area(
                "How are you feeling?",
                placeholder="I woke up feeling...",
                height=150,
                help="Write about your current emotional state"
            )

        with col2:
            st.subheader("Context")

            ambience_type = st.selectbox(
                "Ambience Type",
                ["ocean", "forest", "rain", "mountain", "cafe"]
            )

            duration_min = st.slider("Session Duration (min)", 3, 35, 15)

            sleep_hours = st.slider("Sleep Hours", 0.0, 10.0, 7.0, 0.5)

            energy_level = st.slider("Energy Level", 1, 5, 3)

            stress_level = st.slider("Stress Level", 1, 5, 3)

            time_of_day = st.selectbox(
                "Time of Day",
                ["morning", "afternoon", "evening", "night", "early_morning"]
            )

            previous_day_mood = st.selectbox(
                "Previous Day Mood",
                ["calm", "neutral", "mixed", "focused", "overwhelmed", "restless", ""]
            )

            face_emotion_hint = st.selectbox(
                "Facial Emotion (Optional)",
                ["calm_face", "happy_face", "neutral_face", "tired_face", "tense_face", "none", ""]
            )

            reflection_quality = st.selectbox(
                "Reflection Quality",
                ["clear", "vague", "conflicted"]
            )

        # Predict button
        if st.button("🎯 Get Prediction & Recommendation", type="primary", use_container_width=True):
            if not journal_text or journal_text.strip() == "":
                st.warning("⚠️ Please enter your journal text.")
            else:
                with st.spinner("Analyzing your entry..."):
                    result = predict_single_entry(
                        journal_text, ambience_type, duration_min, sleep_hours,
                        energy_level, stress_level, time_of_day,
                        previous_day_mood if previous_day_mood else None,
                        face_emotion_hint if face_emotion_hint else None,
                        reflection_quality,
                        preprocessor, feature_engineer, state_classifier, intensity_predictor
                    )

                # Display results
                st.markdown("---")
                st.subheader("🎯 Prediction Results")

                # Confidence indicator
                confidence_class = "confident" if result['uncertain'] == 0 else "uncertain"
                confidence_emoji = "✅" if result['uncertain'] == 0 else "⚠️"

                st.markdown(f'<div class="prediction-box {confidence_class}">', unsafe_allow_html=True)

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric("Emotional State", result['state'].upper())

                with col2:
                    st.metric("Intensity", f"{result['intensity']}/5")

                with col3:
                    conf_pct = result['confidence'] * 100
                    st.metric(
                        f"Confidence {confidence_emoji}",
                        f"{conf_pct:.1f}%"
                    )

                st.markdown('</div>', unsafe_allow_html=True)

                # Supportive message
                st.info(f"💬 {result['supportive_message']}")

                # Recommendations
                st.markdown("### 🎯 Personalized Recommendations")

                rec_col1, rec_col2 = st.columns(2)

                with rec_col1:
                    st.markdown(f"**What to do:**")
                    action_display = result['what_to_do'].replace('_', ' ').title()
                    st.markdown(f"### {action_display}")

                with rec_col2:
                    st.markdown(f"**When to do it:**")
                    timing_display = result['when_to_do'].replace('_', ' ').title()
                    st.markdown(f"### {timing_display}")

                # State probabilities
                with st.expander("🔍 See detailed probabilities"):
                    st.markdown("**Emotional State Probabilities:**")
                    probs_df = pd.DataFrame({
                        'State': list(result['state_probabilities'].keys()),
                        'Probability': list(result['state_probabilities'].values())
                    }).sort_values('Probability', ascending=False)

                    for _, row in probs_df.iterrows():
                        st.progress(row['Probability'], text=f"{row['State']}: {row['Probability']*100:.1f}%")

                # Uncertainty explanation
                if result['uncertain']:
                    st.warning("⚠️ This prediction has low confidence. Consider providing more detail in your journal entry or reviewing with a professional.")

    # ===== PAGE 2: VIEW TEST PREDICTIONS =====
    elif page == "📊 View Test Predictions":
        st.header("Test Set Predictions")

        predictions_df = load_predictions()

        if predictions_df is None:
            st.error("⚠️ Predictions not found. Please run `python main.py` first.")
            return

        # Load test data for context
        try:
            test_data = pd.read_csv('data/test.csv')
            full_df = test_data.merge(predictions_df, on='id')
        except:
            full_df = predictions_df

        st.markdown(f"**Total predictions:** {len(predictions_df)}")

        # Filters
        st.sidebar.markdown("### Filters")

        selected_states = st.sidebar.multiselect(
            "Filter by State",
            options=predictions_df['predicted_state'].unique(),
            default=predictions_df['predicted_state'].unique()
        )

        intensity_range = st.sidebar.slider(
            "Intensity Range",
            1, 5, (1, 5)
        )

        show_uncertain_only = st.sidebar.checkbox("Show only uncertain cases")

        # Apply filters
        filtered_df = full_df[
            (full_df['predicted_state'].isin(selected_states)) &
            (full_df['predicted_intensity'] >= intensity_range[0]) &
            (full_df['predicted_intensity'] <= intensity_range[1])
        ]

        if show_uncertain_only:
            filtered_df = filtered_df[filtered_df['uncertain_flag'] == 1]

        st.markdown(f"**Showing:** {len(filtered_df)} predictions")

        # Display predictions
        for idx, row in filtered_df.head(20).iterrows():
            confidence_class = "confident" if row['uncertain_flag'] == 0 else "uncertain"

            with st.container():
                st.markdown(f'<div class="prediction-box {confidence_class}">', unsafe_allow_html=True)

                col1, col2, col3, col4 = st.columns([1, 2, 1, 2])

                with col1:
                    st.markdown(f"**ID:** {row['id']}")
                    st.markdown(f"**State:** `{row['predicted_state']}`")
                    st.markdown(f"**Intensity:** {row['predicted_intensity']}/5")

                with col2:
                    if 'journal_text' in row:
                        st.markdown(f"**Journal:**")
                        st.caption(f'"{row["journal_text"][:100]}..."' if len(str(row['journal_text'])) > 100 else f'"{row["journal_text"]}"')

                with col3:
                    conf_pct = row['confidence'] * 100
                    st.markdown(f"**Confidence:**")
                    st.markdown(f"{'✅' if row['uncertain_flag'] == 0 else '⚠️'} {conf_pct:.1f}%")

                with col4:
                    st.markdown(f"**Action:** {row['what_to_do'].replace('_', ' ')}")
                    st.markdown(f"**Timing:** {row['when_to_do'].replace('_', ' ')}")

                st.markdown('</div>', unsafe_allow_html=True)

        # Download button
        st.download_button(
            label="📥 Download All Predictions (CSV)",
            data=predictions_df.to_csv(index=False),
            file_name="arvyax_predictions.csv",
            mime="text/csv"
        )

    # ===== PAGE 3: SYSTEM ANALYTICS =====
    elif page == "📈 System Analytics":
        st.header("System Performance & Analytics")

        predictions_df = load_predictions()

        if predictions_df is None:
            st.error("⚠️ Predictions not found. Please run `python main.py` first.")
            return

        # Metrics row
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total Predictions", len(predictions_df))

        with col2:
            avg_conf = predictions_df['confidence'].mean()
            st.metric("Avg Confidence", f"{avg_conf:.2f}")

        with col3:
            uncertain_pct = predictions_df['uncertain_flag'].mean() * 100
            st.metric("Uncertain Cases", f"{uncertain_pct:.1f}%")

        with col4:
            most_common_state = predictions_df['predicted_state'].mode()[0]
            st.metric("Most Common State", most_common_state.title())

        st.markdown("---")

        # Charts
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📊 Emotional State Distribution")
            state_counts = predictions_df['predicted_state'].value_counts()
            st.bar_chart(state_counts)

        with col2:
            st.subheader("📊 Intensity Distribution")
            intensity_counts = predictions_df['predicted_intensity'].value_counts().sort_index()
            st.bar_chart(intensity_counts)

        # Confidence distribution
        st.subheader("📊 Confidence Distribution")
        st.histogram_chart(predictions_df, x='confidence', bins=20)

        # Recommendation analysis
        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("🎯 Top Actions Recommended")
            action_counts = predictions_df['what_to_do'].value_counts().head(8)
            for action, count in action_counts.items():
                pct = count / len(predictions_df) * 100
                st.progress(pct/100, text=f"{action.replace('_', ' ').title()}: {count} ({pct:.1f}%)")

        with col2:
            st.subheader("⏰ Timing Recommendations")
            timing_counts = predictions_df['when_to_do'].value_counts().head(8)
            for timing, count in timing_counts.items():
                pct = count / len(predictions_df) * 100
                st.progress(pct/100, text=f"{timing.replace('_', ' ').title()}: {count} ({pct:.1f}%)")

        # State -> Action patterns
        st.markdown("---")
        st.subheader("🔄 State to Action Patterns")

        pattern_data = []
        for state in predictions_df['predicted_state'].unique():
            state_df = predictions_df[predictions_df['predicted_state'] == state]
            top_action = state_df['what_to_do'].mode()[0] if len(state_df) > 0 else 'N/A'
            pattern_data.append({
                'Emotional State': state.title(),
                'Most Common Action': top_action.replace('_', ' ').title(),
                'Count': len(state_df)
            })

        pattern_df = pd.DataFrame(pattern_data).sort_values('Count', ascending=False)
        st.dataframe(pattern_df, use_container_width=True, hide_index=True)

    # ===== PAGE 4: ABOUT =====
    elif page == "ℹ️ About":
        st.header("About ArvyaX ML System")

        st.markdown("""
        ### 🎯 System Overview

        The ArvyaX ML System is an end-to-end machine learning solution for:
        - **Predicting emotional states** from reflective journal entries
        - **Estimating intensity** of emotions (1-5 scale)
        - **Providing personalized recommendations** for activities and timing
        - **Quantifying uncertainty** to flag low-confidence predictions

        ### 🏗️ Architecture

        **1. Data Preprocessing**
        - Handles missing values (median/mode imputation)
        - Cleans text (typo correction, normalization)
        - Encodes categorical features
        - Normalizes numerical features

        **2. Feature Engineering**
        - **Text Features:** TF-IDF (200 features, 1-2 grams)
        - **Derived Features:** sleep_quality, stress_energy_ratio, sentiment, time flags
        - **Total:** 220 combined features

        **3. Machine Learning Models**
        - **Emotional State Classifier:** XGBoost (6 classes)
          - Classes: calm, focused, mixed, neutral, overwhelmed, restless
        - **Intensity Predictor:** XGBoost regressor (1-5 scale)

        **4. Decision Engine**
        - Rule-based system considering:
          - Predicted state & intensity
          - Current stress & energy levels
          - Time of day
        - Recommends specific actions and optimal timing

        **5. Uncertainty Estimation**
        - Computes confidence scores
        - Applies penalties for:
          - Short/ambiguous text
          - Missing important features
          - Conflicting signals
        - Flags uncertain predictions (confidence < 0.6)

        ### 📊 Model Performance

        | Metric | Text-Only | Combined | Improvement |
        |--------|-----------|----------|-------------|
        | **State Accuracy** | 53.75% | 56.67% | +2.92% |
        | **Intensity RMSE** | 1.596 | 1.531 | +4.12% |
        | **Intensity MAE** | 1.315 | 1.283 | +2.43% |

        ### 🔑 Key Features

        - ✅ **Handles real-world challenges:** noisy text, missing data, ambiguity
        - ✅ **Context-aware:** considers stress, energy, time of day
        - ✅ **Uncertainty quantification:** flags low-confidence predictions
        - ✅ **Edge-deployable:** lightweight models, no API calls
        - ✅ **Interpretable:** feature importance, error analysis

        ### 📱 Deployment

        - **Current size:** ~3.2 MB models
        - **Inference time:** ~115 ms
        - **Platforms:** iOS (Core ML), Android (TFLite), Web (ONNX)
        - **Optimized:** Can reduce to ~8 MB, ~40 ms with minimal accuracy loss

        ### 📚 Documentation

        - `README.md` - Complete setup and technical approach
        - `EDGE_PLAN.md` - Mobile deployment strategy
        - `ERROR_ANALYSIS.md` - Detailed failure analysis

        ### 🔗 Repository

        **GitHub:** [https://github.com/Mummayiz/Assignment](https://github.com/Mummayiz/Assignment)

        ### 👨‍💻 Created For

        **ArvyaX Machine Learning Internship Assignment**
        """)

        st.markdown("---")
        st.info("💡 **Tip:** Try the 'Make Prediction' page to test the system with your own journal entries!")


if __name__ == "__main__":
    main()
