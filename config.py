"""
Configuration file for Cross-Modal Attention Framework
"""
import os

# Dataset paths
BASE_DATA_PATH = r"D:\mimic-iii-clinical-database-1.4"
CHARTEVENTS_PATH = os.path.join(BASE_DATA_PATH, "CHARTEVENTS.csv")
D_ITEMS_PATH = os.path.join(BASE_DATA_PATH, "D_ITEMS.csv")
NOTEEVENTS_PATH = os.path.join(BASE_DATA_PATH, "NOTEEVENTS.csv")
ICUSTAYS_PATH = os.path.join(BASE_DATA_PATH, "ICUSTAYS.csv")
ADMISSIONS_PATH = os.path.join(BASE_DATA_PATH, "ADMISSIONS.csv")

# Key vital signs to extract
KEY_VITALS = {
    'HEART RATE': ['Heart Rate', 'HR', 'heart rate'],
    'SYSTOLIC BP': ['Systolic Blood Pressure', 'SBP', 'Systolic', 'Arterial Blood Pressure systolic'],
    'DIASTOLIC BP': ['Diastolic Blood Pressure', 'DBP', 'Diastolic', 'Arterial Blood Pressure diastolic'],
    'MEAN BP': ['Mean Blood Pressure', 'MBP', 'Mean arterial pressure', 'Arterial Blood Pressure mean'],
    'SPO2': ['O2 Saturation', 'SpO2', 'O2 sat', 'Oxygen Saturation'],
    'RESPIRATORY RATE': ['Respiratory Rate', 'RR', 'Respiratory rate', 'f/VT'],
    'TEMPERATURE': ['Temperature', 'Temp', 'Temperature C', 'Temperature F'],
    'GLASGOW COMA SCALE': ['GCS Total', 'GCS', 'Glasgow Coma Scale']
}

# Time windowing
TIME_WINDOW_HOURS = 24  # Last 24 hours of vital signs

# Model configuration
MODEL_CONFIG = {
    'biobart_model': 'GanjinZero/biobart-v2-base',  # BioBART for time-series to text
    'text_encoder': 'emilyalsentzer/Bio_ClinicalBERT',  # ClinicalBERT for text encoding
    'max_length_vitals_text': 512,
    'max_length_clinical_notes': 512,
    'hidden_size': 768,
    'num_attention_heads': 12,
    'num_layers': 6,
    'dropout': 0.1,
    'learning_rate': 2e-5,
    'batch_size': 8,
    'num_epochs': 10,
    'warmup_steps': 1000
}

# Training configuration
TRAIN_CONFIG = {
    'train_split': 0.7,
    'val_split': 0.15,
    'test_split': 0.15,
    'random_seed': 42,
    'device': 'cuda' if os.environ.get('CUDA_VISIBLE_DEVICES') else 'cpu'
}

# Output paths
OUTPUT_DIR = './outputs'
MODEL_SAVE_DIR = os.path.join(OUTPUT_DIR, 'models')
LOG_DIR = os.path.join(OUTPUT_DIR, 'logs')

# Create output directories
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

