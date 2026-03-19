"""
Configuration file for the ArvyaX ML System
"""

import os

# Paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')

TRAIN_PATH = os.path.join(DATA_DIR, 'train.csv')
TEST_PATH = os.path.join(DATA_DIR, 'test.csv')
PREDICTIONS_PATH = os.path.join(OUTPUT_DIR, 'predictions.csv')

# Feature columns
TEXT_COLUMN = 'journal_text'
CATEGORICAL_FEATURES = [
    'ambience_type',
    'time_of_day',
    'previous_day_mood',
    'face_emotion_hint',
    'reflection_quality'
]
NUMERICAL_FEATURES = [
    'duration_min',
    'sleep_hours',
    'energy_level',
    'stress_level'
]

# Target columns
STATE_TARGET = 'emotional_state'
INTENSITY_TARGET = 'intensity'

# Emotional states (for classification)
EMOTIONAL_STATES = ['calm', 'focused', 'mixed', 'neutral', 'overwhelmed', 'restless']

# TF-IDF parameters
TFIDF_MAX_FEATURES = 200
TFIDF_MIN_DF = 2
TFIDF_MAX_DF = 0.8
TFIDF_NGRAM_RANGE = (1, 2)

# Model parameters
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Uncertainty threshold
CONFIDENCE_THRESHOLD = 0.6

# Decision engine rules configuration
ENERGY_LOW_THRESHOLD = 2
ENERGY_HIGH_THRESHOLD = 4
STRESS_LOW_THRESHOLD = 2
STRESS_HIGH_THRESHOLD = 4

# Text cleaning parameters
MIN_TEXT_LENGTH = 10  # Minimum text length to be considered valid
