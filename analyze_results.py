"""
Analysis Script
Provides insights into predictions and model behavior
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import pandas as pd
import numpy as np
from config import PREDICTIONS_PATH, TRAIN_PATH

def analyze_predictions():
    """Generate insights from predictions"""

    print("\n" + "="*70)
    print(" "*20 + "PREDICTION ANALYSIS")
    print("="*70 + "\n")

    # Load predictions
    pred_df = pd.read_csv(PREDICTIONS_PATH)

    print(f"Total Predictions: {len(pred_df)}\n")

    # 1. Emotional State Distribution
    print("="*50)
    print("EMOTIONAL STATE DISTRIBUTION")
    print("="*50)
    state_counts = pred_df['predicted_state'].value_counts()
    for state, count in state_counts.items():
        pct = count / len(pred_df) * 100
        print(f"{state:12s}: {count:3d} ({pct:5.1f}%)")

    # 2. Intensity Distribution
    print("\n" + "="*50)
    print("INTENSITY DISTRIBUTION")
    print("="*50)
    intensity_counts = pred_df['predicted_intensity'].value_counts().sort_index()
    for intensity, count in intensity_counts.items():
        pct = count / len(pred_df) * 100
        bar = "#" * int(pct / 2)
        print(f"Level {intensity}: {count:3d} ({pct:5.1f}%) {bar}")

    # 3. Confidence Analysis
    print("\n" + "="*50)
    print("CONFIDENCE ANALYSIS")
    print("="*50)
    print(f"Mean Confidence:   {pred_df['confidence'].mean():.4f}")
    print(f"Median Confidence: {pred_df['confidence'].median():.4f}")
    print(f"Std Confidence:    {pred_df['confidence'].std():.4f}")

    # Confidence bins
    print("\nConfidence Distribution:")
    bins = [0, 0.4, 0.6, 0.8, 1.0]
    labels = ['Low (<0.4)', 'Medium (0.4-0.6)', 'High (0.6-0.8)', 'Very High (>0.8)']
    pred_df['confidence_bin'] = pd.cut(pred_df['confidence'], bins=bins, labels=labels)

    for label in labels:
        count = (pred_df['confidence_bin'] == label).sum()
        pct = count / len(pred_df) * 100
        print(f"  {label:20s}: {count:3d} ({pct:5.1f}%)")

    # 4. Uncertainty Analysis
    print("\n" + "="*50)
    print("UNCERTAINTY ANALYSIS")
    print("="*50)
    uncertain_count = pred_df['uncertain_flag'].sum()
    certain_count = len(pred_df) - uncertain_count
    print(f"Confident predictions: {certain_count} ({certain_count/len(pred_df)*100:.1f}%)")
    print(f"Uncertain predictions: {uncertain_count} ({uncertain_count/len(pred_df)*100:.1f}%)")

    print("\nUncertain cases by state:")
    uncertain_df = pred_df[pred_df['uncertain_flag'] == 1]
    for state in pred_df['predicted_state'].unique():
        state_uncertain = (uncertain_df['predicted_state'] == state).sum()
        state_total = (pred_df['predicted_state'] == state).sum()
        if state_total > 0:
            pct = state_uncertain / state_total * 100
            print(f"  {state:12s}: {state_uncertain:2d}/{state_total:2d} ({pct:5.1f}%)")

    # 5. Recommendation Analysis
    print("\n" + "="*50)
    print("ACTION RECOMMENDATIONS")
    print("="*50)
    action_counts = pred_df['what_to_do'].value_counts()
    print("\nTop recommendations:")
    for action, count in action_counts.head(8).items():
        pct = count / len(pred_df) * 100
        print(f"  {action:25s}: {count:3d} ({pct:5.1f}%)")

    print("\n" + "="*50)
    print("TIMING RECOMMENDATIONS")
    print("="*50)
    timing_counts = pred_df['when_to_do'].value_counts()
    for timing, count in timing_counts.items():
        pct = count / len(pred_df) * 100
        print(f"  {timing:30s}: {count:3d} ({pct:5.1f}%)")

    # 6. State-Action Patterns
    print("\n" + "="*50)
    print("STATE -> ACTION PATTERNS")
    print("="*50)
    for state in pred_df['predicted_state'].unique():
        state_df = pred_df[pred_df['predicted_state'] == state]
        top_action = state_df['what_to_do'].mode()[0] if len(state_df) > 0 else 'N/A'
        print(f"{state:12s} -> {top_action}")

    # 7. High vs Low Intensity Patterns
    print("\n" + "="*50)
    print("INTENSITY PATTERNS")
    print("="*50)
    low_intensity = pred_df[pred_df['predicted_intensity'] <= 2]
    high_intensity = pred_df[pred_df['predicted_intensity'] >= 4]

    print(f"\nLow Intensity (<=2): {len(low_intensity)} cases")
    print(f"  Most common state: {low_intensity['predicted_state'].mode()[0] if len(low_intensity) > 0 else 'N/A'}")
    print(f"  Most common action: {low_intensity['what_to_do'].mode()[0] if len(low_intensity) > 0 else 'N/A'}")

    print(f"\nHigh Intensity (>=4): {len(high_intensity)} cases")
    print(f"  Most common state: {high_intensity['predicted_state'].mode()[0] if len(high_intensity) > 0 else 'N/A'}")
    print(f"  Most common action: {high_intensity['what_to_do'].mode()[0] if len(high_intensity) > 0 else 'N/A'}")

    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    analyze_predictions()
