"""
Script to check if MIMIC-III data files are accessible
"""
import os
import pandas as pd
import config


def check_data_files():
    """
    Check if all required data files exist and are readable
    """
    print("=" * 50)
    print("Checking MIMIC-III Data Files")
    print("=" * 50)
    
    required_files = {
        'CHARTEVENTS': config.CHARTEVENTS_PATH,
        'D_ITEMS': config.D_ITEMS_PATH,
        'NOTEEVENTS': config.NOTEEVENTS_PATH,
        'ICUSTAYS': config.ICUSTAYS_PATH,
        'ADMISSIONS': config.ADMISSIONS_PATH
    }
    
    all_ok = True
    
    for file_name, file_path in required_files.items():
        print(f"\nChecking {file_name}...")
        if os.path.exists(file_path):
            print(f"  ✓ File exists: {file_path}")
            try:
                # Try to read first few rows
                df = pd.read_csv(file_path, nrows=5, low_memory=False)
                print(f"  ✓ File is readable")
                print(f"  ✓ Columns: {len(df.columns)}")
                print(f"  ✓ Sample columns: {list(df.columns[:5])}")
            except Exception as e:
                print(f"  ✗ Error reading file: {e}")
                all_ok = False
        else:
            print(f"  ✗ File not found: {file_path}")
            all_ok = False
    
    print("\n" + "=" * 50)
    if all_ok:
        print("✓ All data files are accessible!")
        print("=" * 50)
        return True
    else:
        print("✗ Some data files are missing or inaccessible")
        print("=" * 50)
        print("\nPlease check:")
        print(f"1. Dataset path in config.py: {config.BASE_DATA_PATH}")
        print("2. CSV files are in the correct location")
        print("3. You have read permissions")
        return False


if __name__ == "__main__":
    check_data_files()

