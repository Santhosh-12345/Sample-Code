"""
Inference script for risk prediction
Optimized to use preprocessed data when available
"""
import torch
import pandas as pd
import argparse
import os
import config
from cross_modal_model import RiskPredictionModel
import data_loader
import vital_preprocessing
import text_conversion
import data_preparation


def predict_risk(icustay_id: int, 
                 model_path: str,
                 use_biobart: bool = True,
                 use_preprocessed: bool = True) -> float:
    """
    Predict risk score for a specific ICU stay
    
    Args:
        icustay_id: ICU stay ID
        model_path: Path to trained model
        use_biobart: Whether to use BioBART for text conversion
        use_preprocessed: If True, try to use preprocessed training data first
    
    Returns:
        Risk score (0.0 to 1.0)
    """
    # Device
    device = torch.device(config.TRAIN_CONFIG['device'])
    
    # Load model
    print(f"Loading model from {model_path}...")
    checkpoint = torch.load(model_path, map_location=device)
    
    # Initialize model
    model = RiskPredictionModel(
        hidden_size=checkpoint['config']['hidden_size'],
        num_heads=checkpoint['config']['num_attention_heads'],
        num_layers=checkpoint['config']['num_layers'],
        dropout=checkpoint['config']['dropout'],
        text_encoder_model=checkpoint['config'].get('text_encoder', config.MODEL_CONFIG['text_encoder'])
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # Try to use preprocessed data first (much faster)
    training_data_path = os.path.join(config.OUTPUT_DIR, 'training_data.csv')
    vital_text = None
    note_text = None
    
    if use_preprocessed and os.path.exists(training_data_path):
        print("Checking preprocessed training data...")
        try:
            train_df = pd.read_csv(training_data_path)
            if 'icustay_id' in train_df.columns:
                patient_data = train_df[train_df['icustay_id'] == icustay_id]
                if len(patient_data) > 0:
                    print(f"✓ Found preprocessed data for ICU stay {icustay_id}")
                    vital_text = str(patient_data.iloc[0]['vital_text'])
                    note_text = str(patient_data.iloc[0]['note_text'])
        except Exception as e:
            print(f"Could not load preprocessed data: {e}")
    
    # If not found in preprocessed data, load from raw data (slower)
    if vital_text is None or note_text is None:
        print(f"ICU stay {icustay_id} not in preprocessed data. Loading from raw data...")
        print("(This will take a few minutes - consider adding this ICU stay to training data)")
        
        # Load only what we need - get ICU stay info first
        print("Loading ICU stay information...")
        icustays = data_loader.load_icustays()
        icustay = icustays[icustays['icustay_id'] == icustay_id]
        
        if len(icustay) == 0:
            raise ValueError(f"ICU stay ID {icustay_id} not found in ICUSTAYS")
        
        icustay = icustay.iloc[0]
        hadm_id = icustay['hadm_id']
        
        # Determine reference time
        if pd.notna(icustay.get('outtime')):
            reference_time = icustay['outtime']
        elif pd.notna(icustay.get('intime')):
            reference_time = icustay['intime'] + pd.Timedelta(hours=24)
        else:
            raise ValueError(f"Cannot determine reference time for ICU stay {icustay_id}")
        
        # Load only this ICU stay's data (not entire dataset)
        print("Loading vital signs for this ICU stay...")
        d_items = data_loader.load_d_items()
        vital_itemids = data_loader.get_vital_itemids(d_items)
        
        # Load chartevents filtered to this ICU stay only
        chartevents = data_loader.load_chartevents_filtered(
            icustay_ids={icustay_id},
            vital_itemids=vital_itemids
        )
        
        if len(chartevents) > 0:
            # Add vital name mapping
            vital_name_map = {}
            for vital_name, itemids in vital_itemids.items():
                for itemid in itemids:
                    vital_name_map[itemid] = vital_name
            chartevents['vital_name'] = chartevents['itemid'].map(vital_name_map)
            
            # Merge with icustays to get metadata
            icustay_df = icustays[icustays['icustay_id'] == icustay_id][['icustay_id', 'hadm_id', 'intime', 'outtime']].copy()
            chartevents = chartevents.merge(icustay_df, on='icustay_id', how='inner')
        
        # Load noteevents filtered to this hadm_id only
        print("Loading clinical notes for this admission...")
        noteevents = data_loader.load_noteevents_filtered(hadm_ids={hadm_id})
        
        if len(noteevents) > 0:
            # Merge with icustays
            noteevents = noteevents.merge(
                icustays[icustays['icustay_id'] == icustay_id][['icustay_id', 'hadm_id', 'intime', 'outtime']],
                on='hadm_id',
                how='inner'
            )
        
        # Preprocess vitals
        print("Preprocessing vital signs...")
        vitals_df = vital_preprocessing.preprocess_vitals_for_patient(
            chartevents,
            icustay_id,
            reference_time,
            hours=config.TIME_WINDOW_HOURS,
            aggregate=True
        )
        
        # Convert vitals to text
        vital_text = vital_preprocessing.format_vitals_as_text(vitals_df)
        
        # Convert to natural language
        if use_biobart:
            try:
                converter = text_conversion.VitalToTextConverter()
                vital_text = converter.convert_to_text(vital_text)
            except:
                vital_text = text_conversion.convert_vitals_to_text_simple(vital_text)
        else:
            vital_text = text_conversion.convert_vitals_to_text_simple(vital_text)
        
        # Get clinical notes
        print("Preparing clinical notes...")
        note_text = data_preparation.prepare_clinical_notes(
            noteevents,
            icustay_id,
            reference_time
        )
    
    # Predict
    print("Predicting risk score...")
    with torch.no_grad():
        risk_score = model([vital_text], [note_text])
        if risk_score.dim() == 0:
            risk_score = risk_score.item()
        else:
            risk_score = risk_score.squeeze().item()
    
    return risk_score


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Predict risk score for ICU stay')
    parser.add_argument('--model_path', type=str, 
                       default=os.path.join(config.MODEL_SAVE_DIR, 'best_model.pt'),
                       help='Path to trained model')
    parser.add_argument('--icustay_id', type=int, required=True,
                       help='ICU stay ID to predict')
    parser.add_argument('--no_biobart', action='store_true',
                       help='Do not use BioBART for text conversion')
    parser.add_argument('--no_preprocessed', action='store_true',
                       help='Do not use preprocessed training data (slower)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.model_path):
        print(f"Error: Model file not found at {args.model_path}")
        print("Please train a model first using train_only.py")
        exit(1)
    
    try:
        risk_score = predict_risk(
            args.icustay_id,
            args.model_path,
            use_biobart=not args.no_biobart,
            use_preprocessed=not args.no_preprocessed
        )
        
        print("\n" + "=" * 50)
        print(f"Risk Prediction for ICU Stay {args.icustay_id}")
        print("=" * 50)
        print(f"Predicted Risk Score: {risk_score:.4f}")
        print(f"Risk Level: {'HIGH' if risk_score > 0.7 else 'MEDIUM' if risk_score > 0.4 else 'LOW'}")
        print("=" * 50)
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
