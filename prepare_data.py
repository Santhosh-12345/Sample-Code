"""
Standalone script to prepare training data
Run this first to generate training_data.csv
"""
import argparse
import os
import config
import data_loader
import data_preparation


def main():
    parser = argparse.ArgumentParser(description='Prepare training data from MIMIC-III')
    parser.add_argument('--sample_size', type=int, default=None,
                       help='Number of ICU stays to sample')
    parser.add_argument('--use_biobart', action='store_true', default=True,
                       help='Use BioBART for text conversion')
    parser.add_argument('--output_path', type=str, default=None,
                       help='Output path for training data CSV (default: outputs/training_data.csv)')
    
    args = parser.parse_args()
    
    print("=" * 50)
    print("Data Preparation Script")
    print("=" * 50)
    
    # Determine output path
    if args.output_path:
        output_path = args.output_path
    else:
        output_path = os.path.join(config.OUTPUT_DIR, 'training_data.csv')
    
    # Load raw data
    print("\nStep 1: Loading MIMIC-III data...")
    raw_data = data_loader.load_and_prepare_data(sample_size=args.sample_size)
    
    # Check if we have any data
    if len(raw_data['icustays']) == 0:
        print("\n" + "=" * 50)
        print("ERROR: No ICU stays found with both vitals and notes!")
        print("=" * 50)
        print("\nPossible reasons:")
        print("1. Data files are missing or inaccessible")
        print("2. Column names don't match expected format")
        print("3. No overlap between chartevents and noteevents")
        print("\nTry running: python check_data.py")
        return
    
    # Prepare training data
    print("\nStep 2: Preparing training examples...")
    training_examples = data_preparation.prepare_training_data(
        raw_data,
        sample_size=None,  # Already sampled in load_and_prepare_data
        use_biobart=args.use_biobart
    )
    
    # Check if we got any training examples
    if len(training_examples) == 0:
        print("\n" + "=" * 50)
        print("ERROR: No training examples generated!")
        print("=" * 50)
        print("\nPossible reasons:")
        print("1. No vital signs found for the ICU stays")
        print("2. No clinical notes found for the ICU stays")
        print("3. Data preprocessing issues")
        return
    
    # Save to file
    print(f"\nStep 3: Saving training data to {output_path}...")
    data_preparation.save_training_data(training_examples, output_path)
    
    print("\n" + "=" * 50)
    print("Data preparation complete!")
    print(f"Generated {len(training_examples)} training examples")
    print(f"Saved to: {output_path}")
    print("=" * 50)
    print("\nNext step: Run training with:")
    print(f"  python train_only.py --data_path {output_path}")


if __name__ == "__main__":
    main()

