"""
Data preparation for training
Creates dataset with vital signs, clinical notes, and risk labels
"""
import pandas as pd
import numpy as np
from datetime import timedelta
from typing import Dict, List, Tuple, Optional
import data_loader
import vital_preprocessing
import text_conversion
import config


def prepare_clinical_notes(noteevents: pd.DataFrame, 
                           icustay_id: int,
                           reference_time: pd.Timestamp) -> str:
    """
    Prepare clinical notes for a specific ICU stay
    
    Args:
        noteevents: DataFrame with note events
        icustay_id: ICU stay ID
        reference_time: Reference time point
    
    Returns:
        Combined clinical notes text
    """
    # Filter for this ICU stay
    stay_notes = noteevents[noteevents['icustay_id'] == icustay_id].copy()
    
    if len(stay_notes) == 0:
        return "No clinical notes available."
    
    # Filter notes before reference time
    stay_notes = stay_notes[stay_notes['charttime'] <= reference_time].copy()
    
    if len(stay_notes) == 0:
        return "No clinical notes available before reference time."
    
    # Sort by time
    stay_notes = stay_notes.sort_values('charttime')
    
    # Combine notes
    if 'text' in stay_notes.columns:
        note_texts = stay_notes['text'].dropna().tolist()
    elif 'note_text' in stay_notes.columns:
        note_texts = stay_notes['note_text'].dropna().tolist()
    else:
        return "No text column found in notes."
    
    # Combine all notes
    combined_text = "\n\n".join(note_texts)
    
    # Truncate if too long
    max_chars = config.MODEL_CONFIG['max_length_clinical_notes'] * 4  # Rough estimate
    if len(combined_text) > max_chars:
        combined_text = combined_text[:max_chars]
    
    return combined_text


def create_risk_label(icustay: pd.Series, 
                     admissions: pd.DataFrame) -> float:
    """
    Create risk label for a patient
    For now, using mortality as a proxy (can be customized)
    
    Args:
        icustay: ICU stay row
        admissions: Admissions dataframe
    
    Returns:
        Risk score (0.0 to 1.0)
    """
    # Simple risk calculation based on ICU length of stay and mortality
    # This is a placeholder - you should customize based on your actual risk definition
    
    if 'hadm_id' in icustay.index:
        hadm_id = icustay['hadm_id']
        admission = admissions[admissions['hadm_id'] == hadm_id]
        
        if len(admission) > 0:
            # Check for mortality
            if 'hospital_expire_flag' in admission.columns:
                mortality = admission['hospital_expire_flag'].iloc[0]
                if pd.notna(mortality) and mortality == 1:
                    return 1.0
            
            # Check for ICU length of stay
            if 'intime' in icustay.index and 'outtime' in icustay.index:
                if pd.notna(icustay['intime']) and pd.notna(icustay['outtime']):
                    los = (icustay['outtime'] - icustay['intime']).total_seconds() / 3600
                    # Normalize LOS to risk (longer stay = higher risk)
                    # Max LOS considered: 30 days = 720 hours
                    risk = min(los / 720.0, 1.0)
                    return risk
    
    # Default risk
    return 0.5


def prepare_training_data(data: Dict, 
                         sample_size: Optional[int] = None,
                         use_biobart: bool = True) -> List[Dict]:
    """
    Prepare training data with vital signs, clinical notes, and risk labels
    
    Args:
        data: Dictionary with chartevents, noteevents, icustays
        sample_size: Optional sample size for faster processing
        use_biobart: Whether to use BioBART for text conversion
    
    Returns:
        List of training examples
    """
    print("=" * 50)
    print("Preparing Training Data")
    print("=" * 50)
    
    chartevents = data['chartevents']
    noteevents = data['noteevents']
    icustays = data['icustays']
    
    # Load admissions for risk labels
    admissions = data_loader.load_admissions()
    
    # Initialize BioBART converter if needed
    if use_biobart:
        try:
            converter = text_conversion.VitalToTextConverter()
        except:
            print("BioBART not available, using simple conversion")
            use_biobart = False
            converter = None
    else:
        converter = None
    
    # Get unique ICU stays
    icustay_ids = icustays['icustay_id'].unique().tolist()
    
    if sample_size:
        icustay_ids = icustay_ids[:sample_size]
    
    print(f"Processing {len(icustay_ids)} ICU stays...")
    
    training_examples = []
    
    for idx, icustay_id in enumerate(icustay_ids):
        if (idx + 1) % 100 == 0:
            print(f"Processed {idx + 1}/{len(icustay_ids)} ICU stays...")
        
        # Get ICU stay info
        icustay = icustays[icustays['icustay_id'] == icustay_id].iloc[0]
        
        # Use outtime as reference, or intime + 24 hours if outtime is missing
        if pd.notna(icustay.get('outtime')):
            reference_time = icustay['outtime']
        elif pd.notna(icustay.get('intime')):
            reference_time = icustay['intime'] + timedelta(hours=24)
        else:
            continue
        
        # Preprocess vitals
        vitals_df = vital_preprocessing.preprocess_vitals_for_patient(
            chartevents,
            icustay_id,
            reference_time,
            hours=config.TIME_WINDOW_HOURS,
            aggregate=True
        )
        
        # Convert vitals to text
        vital_text = vital_preprocessing.format_vitals_as_text(vitals_df)
        
        # Convert to natural language if BioBART available
        if use_biobart and converter:
            try:
                vital_text = converter.convert_to_text(vital_text)
            except:
                vital_text = text_conversion.convert_vitals_to_text_simple(vital_text)
        else:
            vital_text = text_conversion.convert_vitals_to_text_simple(vital_text)
        
        # Get clinical notes
        note_text = prepare_clinical_notes(noteevents, icustay_id, reference_time)
        
        # Create risk label
        risk_label = create_risk_label(icustay, admissions)
        
        # Store example
        training_examples.append({
            'icustay_id': icustay_id,
            'vital_text': vital_text,
            'note_text': note_text,
            'risk_label': risk_label
        })
    
    print(f"Prepared {len(training_examples)} training examples")
    
    return training_examples


def save_training_data(training_examples: List[Dict], filepath: str):
    """
    Save training data to CSV
    """
    df = pd.DataFrame(training_examples)
    df.to_csv(filepath, index=False)
    print(f"Saved training data to {filepath}")


def load_training_data(filepath: str) -> pd.DataFrame:
    """
    Load training data from CSV
    """
    df = pd.DataFrame(pd.read_csv(filepath))
    return df

