"""
Data loading and ETL module for MIMIC-III dataset
Handles loading CHARTEVENTS, D_ITEMS, NOTEEVENTS with case-insensitive column handling
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import config
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize column names to lowercase for consistency
    """
    df.columns = df.columns.str.lower()
    return df


def load_d_items() -> pd.DataFrame:
    """
    Load D_ITEMS.csv to map itemid to vital sign names
    """
    print("Loading D_ITEMS...")
    df = pd.read_csv(config.D_ITEMS_PATH, low_memory=False)
    df = normalize_column_names(df)
    return df


def load_chartevents_filtered(icustay_ids: Optional[set] = None, 
                               vital_itemids: Optional[Dict[str, List[int]]] = None) -> pd.DataFrame:
    """
    Load CHARTEVENTS.csv in chunks, filtering early to save memory
    
    Args:
        icustay_ids: Set of ICU stay IDs to filter (if None, loads all)
        vital_itemids: Dictionary of vital itemids to filter (if None, loads all)
    """
    print("Loading CHARTEVENTS (this may take a while for large files)...")
    
    # Get itemids to filter if provided
    filter_itemids = None
    if vital_itemids:
        all_itemids = []
        for itemids in vital_itemids.values():
            all_itemids.extend(itemids)
        filter_itemids = set(all_itemids)
        print(f"  Filtering to {len(filter_itemids)} vital sign itemids")
    
    # Read in chunks to avoid memory issues
    chunk_size = 50000  # Read 50k rows at a time
    chunks = []
    total_rows = 0
    kept_rows = 0
    
    try:
        for chunk in pd.read_csv(config.CHARTEVENTS_PATH, chunksize=chunk_size, low_memory=False):
            chunk = normalize_column_names(chunk)
            total_rows += len(chunk)
            
            # Early filtering to save memory
            if filter_itemids and 'itemid' in chunk.columns:
                chunk = chunk[chunk['itemid'].isin(filter_itemids)].copy()
            
            if icustay_ids and 'icustay_id' in chunk.columns:
                chunk = chunk[chunk['icustay_id'].isin(icustay_ids)].copy()
            
            if len(chunk) == 0:
                continue
            
            # Convert charttime to datetime
            if 'charttime' in chunk.columns:
                chunk['charttime'] = pd.to_datetime(chunk['charttime'], errors='coerce')
            
            chunks.append(chunk)
            kept_rows += len(chunk)
            
            if total_rows % 500000 == 0:
                print(f"  Processed {total_rows:,} rows, kept {kept_rows:,} rows...")
        
        print(f"  Total rows processed: {total_rows:,}")
        print(f"  Rows kept after filtering: {kept_rows:,}")
        
        if len(chunks) == 0:
            print("  Warning: No data matched the filters")
            return pd.DataFrame()
        
        df = pd.concat(chunks, ignore_index=True)
        print(f"  Concatenated into single DataFrame with {len(df):,} rows")
        
    except MemoryError:
        print("ERROR: Out of memory loading CHARTEVENTS.csv")
        print("This file is very large. Consider:")
        print("1. Using a smaller sample_size")
        print("2. Using a machine with more RAM")
        raise
    
    return df


def load_chartevents(sample_size: Optional[int] = None) -> pd.DataFrame:
    """
    Load CHARTEVENTS.csv (legacy function for compatibility)
    For large files, use load_chartevents_filtered instead
    """
    return load_chartevents_filtered(icustay_ids=None, vital_itemids=None)


def load_noteevents_filtered(hadm_ids: Optional[set] = None) -> pd.DataFrame:
    """
    Load NOTEEVENTS.csv in chunks, filtering early to save memory
    
    Args:
        hadm_ids: Set of hadm_ids to filter (if None, loads all)
    """
    print("Loading NOTEEVENTS...")
    
    if hadm_ids:
        print(f"  Filtering to {len(hadm_ids)} hospital admissions")
    
    # Read in chunks to avoid memory issues
    chunk_size = 10000  # Notes are smaller, can read more at once
    chunks = []
    total_rows = 0
    kept_rows = 0
    
    try:
        for chunk in pd.read_csv(config.NOTEEVENTS_PATH, chunksize=chunk_size, low_memory=False):
            chunk = normalize_column_names(chunk)
            total_rows += len(chunk)
            
            # Early filtering to save memory
            if hadm_ids and 'hadm_id' in chunk.columns:
                chunk = chunk[chunk['hadm_id'].isin(hadm_ids)].copy()
            
            if len(chunk) == 0:
                continue
            
            # Convert charttime to datetime
            if 'charttime' in chunk.columns:
                chunk['charttime'] = pd.to_datetime(chunk['charttime'], errors='coerce')
            
            chunks.append(chunk)
            kept_rows += len(chunk)
            
            if total_rows % 100000 == 0:
                print(f"  Processed {total_rows:,} rows, kept {kept_rows:,} rows...")
        
        print(f"  Total rows processed: {total_rows:,}")
        print(f"  Rows kept after filtering: {kept_rows:,}")
        
        if len(chunks) == 0:
            print("  Warning: No data matched the filters")
            return pd.DataFrame()
        
        df = pd.concat(chunks, ignore_index=True)
        print(f"  Concatenated into single DataFrame with {len(df):,} rows")
        
    except MemoryError:
        print("ERROR: Out of memory loading NOTEEVENTS.csv")
        raise
    
    return df


def load_noteevents(sample_size: Optional[int] = None) -> pd.DataFrame:
    """
    Load NOTEEVENTS.csv (legacy function for compatibility)
    For large files, use load_noteevents_filtered instead
    """
    return load_noteevents_filtered(hadm_ids=None)


def load_icustays() -> pd.DataFrame:
    """
    Load ICUSTAYS.csv to get ICU stay information
    """
    print("Loading ICUSTAYS...")
    df = pd.read_csv(config.ICUSTAYS_PATH, low_memory=False)
    df = normalize_column_names(df)
    
    # Convert datetime columns
    if 'intime' in df.columns:
        df['intime'] = pd.to_datetime(df['intime'], errors='coerce')
    if 'outtime' in df.columns:
        df['outtime'] = pd.to_datetime(df['outtime'], errors='coerce')
    
    return df


def load_admissions() -> pd.DataFrame:
    """
    Load ADMISSIONS.csv for patient admission information
    """
    print("Loading ADMISSIONS...")
    df = pd.read_csv(config.ADMISSIONS_PATH, low_memory=False)
    df = normalize_column_names(df)
    
    # Convert datetime columns
    if 'admittime' in df.columns:
        df['admittime'] = pd.to_datetime(df['admittime'], errors='coerce')
    if 'dischtime' in df.columns:
        df['dischtime'] = pd.to_datetime(df['dischtime'], errors='coerce')
    
    return df


def get_vital_itemids(d_items: pd.DataFrame) -> Dict[str, List[int]]:
    """
    Map vital sign names to itemids from D_ITEMS
    Returns dictionary mapping vital names to list of itemids
    """
    vital_itemids = {}
    
    # Normalize label column for searching
    if 'label' in d_items.columns:
        d_items['label_upper'] = d_items['label'].str.upper()
        
        for vital_name, search_terms in config.KEY_VITALS.items():
            itemids = []
            for term in search_terms:
                # Search for term in label
                matches = d_items[d_items['label_upper'].str.contains(term.upper(), na=False)]
                itemids.extend(matches['itemid'].tolist())
            
            # Remove duplicates
            vital_itemids[vital_name] = list(set(itemids))
            print(f"Found {len(vital_itemids[vital_name])} itemids for {vital_name}")
    
    return vital_itemids


def filter_vital_chartevents(chartevents: pd.DataFrame, 
                             vital_itemids: Dict[str, List[int]]) -> pd.DataFrame:
    """
    Filter CHARTEVENTS to only include key vital signs
    """
    # Get all relevant itemids
    all_itemids = []
    for itemids in vital_itemids.values():
        all_itemids.extend(itemids)
    all_itemids = list(set(all_itemids))
    
    # Filter chartevents
    filtered = chartevents[chartevents['itemid'].isin(all_itemids)].copy()
    
    # Add vital name mapping
    vital_name_map = {}
    for vital_name, itemids in vital_itemids.items():
        for itemid in itemids:
            vital_name_map[itemid] = vital_name
    
    filtered['vital_name'] = filtered['itemid'].map(vital_name_map)
    
    return filtered


def prepare_patient_data(chartevents: pd.DataFrame,
                         noteevents: pd.DataFrame,
                         icustays: pd.DataFrame,
                         sample_size: Optional[int] = None) -> Dict:
    """
    Prepare patient-level data by merging chartevents, noteevents, and icustays
    """
    print("Preparing patient data...")
    
    # Get unique ICU stays
    icu_stays = icustays[['icustay_id', 'hadm_id', 'intime', 'outtime']].copy()
    
    print(f"Total ICU stays: {len(icu_stays)}")
    
    # Get unique icustay_ids from chartevents (those with vital signs)
    if 'icustay_id' in chartevents.columns:
        icustay_ids_with_vitals = set(chartevents['icustay_id'].dropna().unique())
        print(f"ICU stays with vital signs: {len(icustay_ids_with_vitals)}")
    else:
        print("Warning: icustay_id not found in chartevents")
        print(f"Available columns in chartevents: {list(chartevents.columns)[:10]}")
        icustay_ids_with_vitals = set()
    
    # Get unique hadm_ids from noteevents (those with notes)
    if 'hadm_id' in noteevents.columns:
        hadm_ids_with_notes = set(noteevents['hadm_id'].dropna().unique())
        print(f"Hospital admissions with notes: {len(hadm_ids_with_notes)}")
    else:
        print("Warning: hadm_id not found in noteevents")
        print(f"Available columns in noteevents: {list(noteevents.columns)[:10]}")
        hadm_ids_with_notes = set()
    
    # Find ICU stays that have both vitals and notes
    # First, get icustay_ids that have vitals
    # Then, check if their hadm_id has notes
    valid_icustay_ids = []
    for icustay_id in icustay_ids_with_vitals:
        # Get hadm_id for this icustay_id
        icustay_row = icu_stays[icu_stays['icustay_id'] == icustay_id]
        if len(icustay_row) > 0:
            hadm_id = icustay_row.iloc[0]['hadm_id']
            if hadm_id in hadm_ids_with_notes:
                valid_icustay_ids.append(icustay_id)
    
    print(f"ICU stays with both vitals and notes: {len(valid_icustay_ids)}")
    
    # Sample if requested
    if sample_size and len(valid_icustay_ids) > sample_size:
        import random
        random.seed(42)
        valid_icustay_ids = random.sample(valid_icustay_ids, sample_size)
        print(f"Sampled to {len(valid_icustay_ids)} ICU stays")
    else:
        valid_icustay_ids = valid_icustay_ids
    
    if len(valid_icustay_ids) == 0:
        print("WARNING: No ICU stays found with both vitals and notes!")
        print("This might be due to:")
        print("1. Data sampling issues")
        print("2. Missing columns in data files")
        print("3. No overlap between chartevents and noteevents")
        return {
            'chartevents': pd.DataFrame(),
            'noteevents': pd.DataFrame(),
            'icustays': pd.DataFrame()
        }
    
    # Filter data to valid ICU stays
    valid_icu_stays = icu_stays[icu_stays['icustay_id'].isin(valid_icustay_ids)].copy()
    valid_hadm_ids = set(valid_icu_stays['hadm_id'].unique())
    
    # Filter chartevents
    chartevents_filtered = chartevents[chartevents['icustay_id'].isin(valid_icustay_ids)].copy()
    
    # Merge chartevents with icustays to get hadm_id, intime, outtime
    chartevents_merged = chartevents_filtered.merge(
        valid_icu_stays[['icustay_id', 'hadm_id', 'intime', 'outtime']],
        on='icustay_id',
        how='inner'
    )
    
    # Filter noteevents by hadm_id
    noteevents_filtered = noteevents[noteevents['hadm_id'].isin(valid_hadm_ids)].copy()
    
    # Merge noteevents with icustays to get icustay_id
    noteevents_merged = noteevents_filtered.merge(
        valid_icu_stays[['icustay_id', 'hadm_id', 'intime', 'outtime']],
        on='hadm_id',
        how='inner'
    )
    
    print(f"Final chartevents rows: {len(chartevents_merged)}")
    print(f"Final noteevents rows: {len(noteevents_merged)}")
    
    return {
        'chartevents': chartevents_merged,
        'noteevents': noteevents_merged,
        'icustays': valid_icu_stays
    }


def load_and_prepare_data(sample_size: Optional[int] = None) -> Dict:
    """
    Main function to load and prepare all data
    
    Args:
        sample_size: Number of ICU stays to sample (not rows)
    """
    print("=" * 50)
    print("Loading MIMIC-III Dataset")
    print("=" * 50)
    
    # Load metadata first (small files)
    print("\nStep 1: Loading metadata files...")
    d_items = load_d_items()
    icustays = load_icustays()
    
    # Get vital itemids
    print("\nStep 2: Identifying vital sign itemids...")
    vital_itemids = get_vital_itemids(d_items)
    
    # First pass: Find ICU stays that might have both vitals and notes
    # We'll do a quick scan to identify potential matches
    print("\nStep 3: Identifying ICU stays with data...")
    
    # Get unique icustay_ids from a sample of chartevents
    # This is a two-pass approach: first identify which ICU stays to load
    print("  Scanning CHARTEVENTS for ICU stays with vital signs...")
    chunk_size = 100000
    icustay_ids_with_vitals = set()
    for chunk in pd.read_csv(config.CHARTEVENTS_PATH, chunksize=chunk_size, low_memory=False):
        chunk = normalize_column_names(chunk)
        # Filter to vital itemids
        all_itemids = []
        for itemids in vital_itemids.values():
            all_itemids.extend(itemids)
        if 'itemid' in chunk.columns and 'icustay_id' in chunk.columns:
            vital_chunk = chunk[chunk['itemid'].isin(all_itemids)]
            icustay_ids_with_vitals.update(vital_chunk['icustay_id'].dropna().unique())
        if len(icustay_ids_with_vitals) > 0 and len(icustay_ids_with_vitals) % 1000 == 0:
            print(f"    Found {len(icustay_ids_with_vitals)} ICU stays so far...")
    
    print(f"  Found {len(icustay_ids_with_vitals)} ICU stays with vital signs")
    
    # Get hadm_ids for these ICU stays
    matching_icustays = icustays[icustays['icustay_id'].isin(icustay_ids_with_vitals)]
    hadm_ids_to_check = set(matching_icustays['hadm_id'].unique())
    print(f"  Checking {len(hadm_ids_to_check)} hospital admissions for notes...")
    
    # Scan noteevents for matching hadm_ids
    hadm_ids_with_notes = set()
    for chunk in pd.read_csv(config.NOTEEVENTS_PATH, chunksize=10000, low_memory=False):
        chunk = normalize_column_names(chunk)
        if 'hadm_id' in chunk.columns:
            matching = chunk[chunk['hadm_id'].isin(hadm_ids_to_check)]
            hadm_ids_with_notes.update(matching['hadm_id'].dropna().unique())
    
    print(f"  Found {len(hadm_ids_with_notes)} hospital admissions with notes")
    
    # Find ICU stays that have both
    valid_icustay_ids = []
    for icustay_id in icustay_ids_with_vitals:
        icustay_row = icustays[icustays['icustay_id'] == icustay_id]
        if len(icustay_row) > 0:
            hadm_id = icustay_row.iloc[0]['hadm_id']
            if hadm_id in hadm_ids_with_notes:
                valid_icustay_ids.append(icustay_id)
    
    print(f"  Found {len(valid_icustay_ids)} ICU stays with both vitals and notes")
    
    # Sample if requested
    if sample_size and len(valid_icustay_ids) > sample_size:
        import random
        random.seed(42)
        valid_icustay_ids = random.sample(valid_icustay_ids, sample_size)
        print(f"  Sampled to {len(valid_icustay_ids)} ICU stays")
    
    if len(valid_icustay_ids) == 0:
        print("\nWARNING: No ICU stays found with both vitals and notes!")
        return {
            'vital_itemids': vital_itemids,
            'chartevents': pd.DataFrame(),
            'noteevents': pd.DataFrame(),
            'icustays': pd.DataFrame()
        }
    
    # Now load only the data we need
    print("\nStep 4: Loading filtered data...")
    valid_icustay_ids_set = set(valid_icustay_ids)
    valid_icu_stays = icustays[icustays['icustay_id'].isin(valid_icustay_ids_set)]
    valid_hadm_ids = set(valid_icu_stays['hadm_id'].unique())
    
    # Load chartevents filtered to these ICU stays and vital itemids
    chartevents = load_chartevents_filtered(
        icustay_ids=valid_icustay_ids_set,
        vital_itemids=vital_itemids
    )
    
    # Add vital name mapping
    if len(chartevents) > 0:
        vital_name_map = {}
        for vital_name, itemids in vital_itemids.items():
            for itemid in itemids:
                vital_name_map[itemid] = vital_name
        chartevents['vital_name'] = chartevents['itemid'].map(vital_name_map)
    
    # Load noteevents filtered to these hadm_ids
    noteevents = load_noteevents_filtered(hadm_ids=valid_hadm_ids)
    
    # Merge with icustays to add metadata
    if len(chartevents) > 0:
        chartevents_merged = chartevents.merge(
            valid_icu_stays[['icustay_id', 'hadm_id', 'intime', 'outtime']],
            on='icustay_id',
            how='inner'
        )
    else:
        chartevents_merged = pd.DataFrame()
    
    if len(noteevents) > 0:
        noteevents_merged = noteevents.merge(
            valid_icu_stays[['icustay_id', 'hadm_id', 'intime', 'outtime']],
            on='hadm_id',
            how='inner'
        )
    else:
        noteevents_merged = pd.DataFrame()
    
    print(f"\nFinal data:")
    print(f"  Chartevents: {len(chartevents_merged)} rows")
    print(f"  Noteevents: {len(noteevents_merged)} rows")
    print(f"  ICU stays: {len(valid_icu_stays)} rows")
    
    return {
        'vital_itemids': vital_itemids,
        'chartevents': chartevents_merged,
        'noteevents': noteevents_merged,
        'icustays': valid_icu_stays
    }

