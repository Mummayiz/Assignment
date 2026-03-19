"""
Main Entry Point for ArvyaX ML System
Orchestrates the complete pipeline and generates all deliverables
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from prediction_pipeline import PredictionPipeline
from error_analysis import ErrorAnalyzer
from config import OUTPUT_DIR


def main():
    """
    Execute complete ML system pipeline
    """
    print("\n" + "="*70)
    print(" " * 15 + "ARVYAX ML SYSTEM")
    print(" " * 10 + "Machine Learning Internship Assignment")
    print("="*70 + "\n")

    # Initialize pipeline
    pipeline = PredictionPipeline()

    # Run full pipeline
    results = pipeline.run_full_pipeline()

    # Error Analysis
    print("\n" + "="*60)
    print("GENERATING ERROR ANALYSIS")
    print("="*60)

    analyzer = ErrorAnalyzer(pipeline)
    failure_cases = analyzer.find_failure_cases(
        results['features_dict'],
        results['train_processed'],
        n_cases=15
    )

    error_report_path = os.path.join(OUTPUT_DIR, 'ERROR_ANALYSIS.md')
    analyzer.generate_error_analysis_report(failure_cases, error_report_path)

    # Generate summary statistics
    print("\n" + "="*60)
    print("PREDICTION SUMMARY")
    print("="*60)

    output_df = results['predictions']

    print(f"\nTotal predictions: {len(output_df)}")
    print(f"\nEmotional State Distribution:")
    print(output_df['predicted_state'].value_counts().to_string())

    print(f"\nIntensity Distribution:")
    print(output_df['predicted_intensity'].value_counts().sort_index().to_string())

    print(f"\nConfidence Statistics:")
    print(f"  Mean: {output_df['confidence'].mean():.4f}")
    print(f"  Median: {output_df['confidence'].median():.4f}")
    print(f"  Min: {output_df['confidence'].min():.4f}")
    print(f"  Max: {output_df['confidence'].max():.4f}")

    print(f"\nUncertainty:")
    print(f"  Uncertain cases: {output_df['uncertain_flag'].sum()} ({output_df['uncertain_flag'].mean()*100:.1f}%)")

    print(f"\nTop Recommendations:")
    print(output_df['what_to_do'].value_counts().head(5).to_string())

    print("\n" + "="*60)
    print("ALL DELIVERABLES GENERATED")
    print("="*60)
    print(f"\nFiles created:")
    print(f"  - {os.path.join(OUTPUT_DIR, 'predictions.csv')}")
    print(f"  - {error_report_path}")
    print(f"  - README.md")
    print(f"  - EDGE_PLAN.md")
    print(f"\nModels saved in: models/")
    print("\nSystem ready for deployment!\n")


if __name__ == "__main__":
    main()
