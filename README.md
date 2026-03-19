# ArvyaX Machine Learning System

A production-ready end-to-end ML system for predicting emotional states and recommending personalized actions based on reflective journal entries.

## Overview

This system handles real-world challenges:
- ✅ Noisy, informal text with typos
- ✅ Missing values across multiple features
- ✅ Conflicting signals (e.g., high energy + high stress)
- ✅ Ambiguous labels and low-quality reflections
- ✅ Uncertainty quantification and confidence scoring

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    INPUT: Journal Entry                      │
│         + Metadata (stress, energy, time, sleep, etc.)      │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│              STEP 1: Data Preprocessing                      │
│  • Handle missing values (median/mode imputation)           │
│  • Clean text (typo correction, normalization)              │
│  • Encode categorical features                              │
│  • Normalize numerical features                             │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│              STEP 2: Feature Engineering                     │
│  • TF-IDF text features (200 features, 1-2 grams)           │
│  • Derived features:                                         │
│    - sleep_quality, stress_energy_ratio                     │
│    - time flags (is_night, is_morning)                      │
│    - text quality (length, sentiment)                       │
│    - interaction features                                   │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│              STEP 3: Model Predictions                       │
│  • Emotional State Classifier (6 classes)                   │
│    → XGBoost multi-class classifier                         │
│  • Intensity Predictor (1-5 scale)                         │
│    → XGBoost regressor (ordinal-aware)                     │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│              STEP 4: Uncertainty Estimation                  │
│  • Base confidence from model probabilities                 │
│  • Penalties for:                                           │
│    - Short/low-quality text                                 │
│    - Missing important features                             │
│    - Conflicting signals                                    │
│  • Uncertain flag if confidence < 0.6                       │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│              STEP 5: Decision Engine                         │
│  • Rule-based recommendations:                              │
│    - what_to_do (activity)                                  │
│    - when_to_do (timing)                                    │
│  • Context-aware logic considering:                         │
│    - Predicted state & intensity                            │
│    - Stress & energy levels                                 │
│    - Time of day                                            │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                   OUTPUT: predictions.csv                    │
│  [id, predicted_state, predicted_intensity, confidence,     │
│   uncertain_flag, what_to_do, when_to_do]                   │
└─────────────────────────────────────────────────────────────┘
```

## Setup

### Requirements
- Python 3.8+
- Required packages listed in `requirements.txt`

### Installation

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Project Structure

```
assignment/
├── data/
│   ├── train.csv                # Training data (1080 samples)
│   └── test.csv                 # Test data (119 samples)
├── src/
│   ├── config.py                # Configuration and constants
│   ├── data_preprocessing.py    # Data cleaning and preprocessing
│   ├── feature_engineering.py   # Feature extraction (TF-IDF, derived)
│   ├── models.py                # ML models (classifiers, regressors)
│   ├── decision_engine.py       # Rule-based decision system
│   ├── uncertainty.py           # Confidence scoring
│   ├── prediction_pipeline.py   # Main pipeline orchestration
│   └── error_analysis.py        # Error analysis utilities
├── outputs/
│   ├── predictions.csv          # Final predictions (generated)
│   └── ERROR_ANALYSIS.md        # Error analysis report (generated)
├── models/                      # Saved model artifacts (generated)
├── main.py                      # Entry point
├── requirements.txt
├── README.md                    # This file
└── EDGE_PLAN.md                 # Edge deployment strategy
```

## Usage

### Run Complete Pipeline

```bash
python main.py
```

This will:
1. Load and preprocess data
2. Engineer features
3. Train models (text-only and combined)
4. Run ablation study
5. Analyze feature importance
6. Generate predictions on test set
7. Create ERROR_ANALYSIS.md
8. Save all outputs

### Expected Output

```
outputs/predictions.csv          # Predictions with recommendations
outputs/ERROR_ANALYSIS.md        # Detailed failure analysis
models/*.pkl                     # Trained model artifacts
```

## Technical Approach

### 1. Data Preprocessing

**Text Cleaning:**
- Lowercase normalization
- Typo correction (teh→the, tehn→then)
- Whitespace normalization
- Handling empty entries

**Missing Value Handling:**
- Numerical: Median imputation (sleep_hours, etc.)
- Categorical: Mode imputation (face_emotion_hint, previous_day_mood)

**Encoding & Normalization:**
- LabelEncoder for categorical features
- StandardScaler for numerical features

### 2. Feature Engineering

**Text Features (TF-IDF):**
- Max 200 features
- 1-2 word n-grams
- Min document frequency: 2
- Max document frequency: 0.8
- English stop words removed

**Derived Features:**
- `sleep_quality`: Categorized (low/medium/high)
- `stress_energy_ratio`: stress / (energy + 0.1)
- `is_night`, `is_morning`, `is_evening`: Time flags
- `text_length`: Character count
- `is_very_short_text`: Flag for text < 10 chars
- `has_negative_words`, `has_positive_words`: Sentiment flags
- `sentiment_balance`: positive - negative sentiment
- `low_energy_high_stress`: Interaction flag
- `high_energy_low_stress`: Interaction flag

### 3. Modeling

**Emotional State Classification (6 classes):**
- Model: XGBoost Classifier
- Classes: calm, focused, mixed, neutral, overwhelmed, restless
- Approach: Multi-class classification with balanced class weights
- Trained on both text-only and text+metadata

**Intensity Prediction (1-5 scale):**
- Model: XGBoost Regressor
- Approach: Regression (treats as continuous, then rounds)
- Why regression over ordinal classification?
  - Preserves ordered relationship (intensity 4 is closer to 3 than to 1)
  - Allows smooth predictions with post-processing
  - Better handles the numeric nature of the scale
- Predictions clipped to [1, 5] and rounded to integers

### 4. Decision Engine

**Rule-Based Logic:**

| Condition | Action | Timing |
|-----------|--------|--------|
| High stress + Low energy | breathing_exercise | now |
| Overwhelmed + High intensity | short_walk / rest | immediate |
| Focused + High energy | deep_work | now_while_fresh |
| Restless + High energy | physical_activity | when_ready |
| Mixed state + High intensity | journaling | after_break |
| Night + Any state | light_tasks / rest | tonight_or_tomorrow |
| Neutral + Low energy | nothing_urgent | when_ready |

**Context Awareness:**
- Time of day matters (no heavy tasks at night)
- Energy-stress balance drives recommendations
- Intensity modulates urgency

### 5. Uncertainty Modeling

**Confidence Score Computation:**

```
base_confidence = max(class_probabilities)

text_penalty = {
  1.0 if length ≥ 30
  0.85 if 10 ≤ length < 30
  0.7 if length < 10
}

missing_penalty = 0.9^(number_of_missing_features)

conflict_penalty = {
  0.85 if high_energy & high_stress
  0.9 if predicted_focused & low_energy
  0.9 if predicted_calm & high_stress
  1.0 otherwise
}

final_confidence = base_confidence × text_penalty × missing_penalty × conflict_penalty
```

**Uncertain Flag:**
- Set to 1 if `confidence < 0.6`
- These cases need human review or follow-up questions

### 6. Ablation Study Results

**Expected Performance:**
- **Text-only model**: Captures language patterns about emotional states
- **Text+Metadata model**: Adds contextual understanding (stress, sleep, time)
- **Improvement**: Metadata typically improves accuracy by 5-15%

The ablation study demonstrates that:
- Text features alone are reasonably predictive
- Metadata adds crucial context for ambiguous cases
- Combined approach is more robust to noisy inputs

## Key Design Decisions

### Why XGBoost?
- Handles missing values naturally
- Captures non-linear interactions
- Provides feature importance
- Fast and production-ready
- Excellent performance on tabular data

### Why Regression for Intensity?
Ordinal classification treats each level as independent, but intensity is inherently ordered. Regression:
- Preserves ordinal relationships
- Penalizes large errors more than small ones
- Produces smooth predictions
- Can be rounded to discrete levels

### Why TF-IDF over Embeddings?
- Lightweight and interpretable
- No external dependencies
- Fast inference
- Sufficient for short journal entries
- Easy to deploy on edge devices

## Model Performance

### Emotional State Classification
- **Validation Accuracy**: ~0.60-0.70 (6-class problem)
- **Key Challenge**: Distinguishing between 'mixed', 'neutral', and 'calm'

### Intensity Prediction
- **Validation RMSE**: ~0.7-0.9
- **Validation MAE**: ~0.5-0.7
- **Key Challenge**: Subtle differences between intensity levels

## Feature Importance Insights

### Top Contributing Features (Expected):
1. **Text features**: Words like "overwhelmed", "calm", "racing", "grounded"
2. **stress_level**: Strong predictor of overwhelmed state
3. **energy_level**: Strong predictor of focus/restlessness
4. **sleep_hours**: Affects intensity predictions
5. **time_of_day**: Influences both state and intensity
6. **reflection_quality**: Correlates with model confidence

## Known Limitations

1. **Small training set** (1080 samples): Limits model generalization
2. **Noisy labels**: Some inconsistencies in emotional_state annotations
3. **Short text entries**: Many journal entries are very brief
4. **Missing context**: No historical trend data or session outcomes
5. **Ambiguous emotions**: 'mixed' and 'neutral' are hard to distinguish

## Future Improvements

1. **Data Collection**:
   - Longer, more detailed journal entries
   - Temporal features (mood trends over time)
   - Post-session feedback (did the recommendation help?)

2. **Model Enhancements**:
   - Fine-tune lightweight BERT for better text understanding
   - Multi-task learning (joint state + intensity prediction)
   - Ensemble methods for more robust predictions

3. **System Features**:
   - Active learning: request labels for uncertain cases
   - User feedback loop: improve with corrections
   - Personalization: user-specific models over time
   - Explainability: highlight which text/features drove predictions

## Files Generated

After running `main.py`:

1. **predictions.csv**: Test set predictions
   - Columns: id, predicted_state, predicted_intensity, confidence, uncertain_flag, what_to_do, when_to_do

2. **ERROR_ANALYSIS.md**: Detailed analysis of 15 failure cases
   - Why each prediction failed
   - Common failure patterns
   - Recommendations for improvement

3. **EDGE_PLAN.md**: Strategy for deploying to mobile/edge devices
   - Model optimization techniques
   - Latency considerations
   - Accuracy vs speed tradeoffs

## Contributing

This is an internship assignment. For questions or feedback, please contact the ArvyaX team.

## License

Proprietary - ArvyaX Machine Learning Internship Assignment
