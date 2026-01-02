# Cross-Modal Attention Framework for Risk Prediction

This project implements a multimodal deep learning pipeline for predicting risk scores using vital signs and clinical notes from the MIMIC-III dataset. The framework uses a novel text-to-text fusion approach where vital signs are converted to text using BioBART, then both vitals and clinical notes are encoded and fused using cross-modal attention.

## 🔹 Project Overview

### Core Idea
Instead of signal + text fusion directly, we perform **text–text fusion**:
1. **Vital-sign preprocessing & ETL**: Extract key vitals (HR, BP, SpO₂, RR, etc.) with time-windowing
2. **Time-Series → Text Conversion**: Use BioBART model to convert vitals to natural language
3. **Text Encoding**: Use ClinicalBERT/BioBERT to encode both vitals text and clinical notes
4. **Cross-Modal Attention**: Learn interactions between vitals and notes using transformer attention
5. **Prediction Head**: Predict risk score in range [0, 1]

## 📁 Project Structure

```
Programs/
├── config.py                 # Configuration file
├── data_loader.py            # Data loading and ETL
├── vital_preprocessing.py    # Vital signs preprocessing
├── text_conversion.py         # Time-series to text (BioBART)
├── text_encoding.py          # Text encoding (ClinicalBERT)
├── cross_modal_model.py      # Cross-modal attention model
├── data_preparation.py       # Training data preparation
├── train.py                  # Main training script
├── inference.py              # Inference script
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## 🚀 Setup Instructions

### 1. Create Virtual Environment

Open PowerShell or Command Prompt in the `Programs` directory and run:

```powershell
# Create virtual environment
python -m venv venv

# Activate virtual environment
.\venv\Scripts\Activate.ps1
```

**Note**: If you get an execution policy error, run:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### 2. Install Dependencies

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Verify Dataset Path

Make sure your MIMIC-III dataset is located at:
```
D:\mimic-iii-clinical-database-1.4\
```

The following CSV files should be present:
- `CHARTEVENTS.csv`
- `D_ITEMS.csv`
- `NOTEEVENTS.csv`
- `ICUSTAYS.csv`
- `ADMISSIONS.csv`

If your dataset is in a different location, update `BASE_DATA_PATH` in `config.py`.

## 📊 Usage

### Step 1: Prepare Data (Run Once)

This step processes the MIMIC-III data and creates training_data.csv. You only need to run this once (or when you want to regenerate data).

```powershell
# Quick test with 50 ICU stays
python prepare_data.py --sample_size 50

# Full dataset (takes longer)
python prepare_data.py
```

**Arguments:**
- `--sample_size`: Number of ICU stays to sample (for faster processing)
- `--use_biobart`: Use BioBART for text conversion (default: True)
- `--output_path`: Custom output path (default: outputs/training_data.csv)

### Step 2: Train Model (Can Run Multiple Times)

Once you have training_data.csv, you can train the model without re-processing data:

```powershell
# Basic training
python train_only.py --epochs 10 --batch_size 8

# Custom parameters
python train_only.py --epochs 20 --batch_size 16 --lr 1e-5

# Use custom data path
python train_only.py --data_path outputs/training_data.csv --epochs 5
```

**Arguments:**
- `--data_path`: Path to training data CSV (default: outputs/training_data.csv)
- `--epochs`: Number of training epochs
- `--batch_size`: Batch size
- `--lr`: Learning rate
- `--model_save_path`: Custom path to save model

### Legacy: All-in-One Training

You can still use the original `train.py` which does both steps:

```powershell
python train.py --sample_size 50 --epochs 1 --batch_size 1 --no_cache
```

### Inference

```powershell
python inference.py --model_path outputs/models/best_model.pt --icustay_id <ICUSTAY_ID>
```

## 🔧 Configuration

Edit `config.py` to customize:

- **Dataset paths**: Update `BASE_DATA_PATH` if needed
- **Key vitals**: Modify `KEY_VITALS` dictionary
- **Time windowing**: Change `TIME_WINDOW_HOURS` (default: 24 hours)
- **Model configuration**: Adjust model hyperparameters
- **Training configuration**: Modify train/val/test splits, batch size, etc.

## 📈 Model Architecture

1. **Data Loading**: Loads CHARTEVENTS, D_ITEMS, NOTEEVENTS with case-insensitive column handling
2. **Vital Preprocessing**: 
   - Extracts key vitals in time window
   - Cleans and normalizes values
   - Handles missing values
   - Aggregates by time windows
3. **Text Conversion**: BioBART converts vital time-series to natural language
4. **Text Encoding**: ClinicalBERT encodes both vitals text and clinical notes
5. **Cross-Modal Attention**: Transformer learns bidirectional attention between modalities
6. **Prediction**: Sigmoid activation outputs risk score [0, 1]

## 📝 Output Files

Training generates:
- `outputs/models/best_model.pt`: Best model checkpoint
- `outputs/logs/training_history.json`: Training history
- `outputs/training_data.csv`: Preprocessed training data (cached)

## ⚠️ Important Notes

1. **Memory Requirements**: The MIMIC-III dataset is large. Consider using `--sample_size` for initial testing.

2. **GPU Recommended**: Training is much faster on GPU. The code automatically uses CUDA if available.

3. **Model Downloads**: On first run, the code will download:
   - BioBART model (~500MB)
   - ClinicalBERT model (~400MB)
   - Ensure stable internet connection

4. **Data Processing**: First-time data preparation may take several hours depending on dataset size. The processed data is cached for subsequent runs.

5. **Risk Labels**: The current implementation uses a simple risk calculation based on mortality and length of stay. **You should customize the `create_risk_label()` function in `data_preparation.py`** based on your specific risk definition.

## 🐛 Troubleshooting

### Out of Memory Errors
- Reduce `batch_size` in config or command line
- Use `--sample_size` to process fewer patients
- Reduce `max_length_vitals_text` and `max_length_clinical_notes` in config

### Model Download Errors
- Check internet connection
- Models will fallback to standard BERT/BART if specialized models fail to load

### Data Loading Errors
- Verify CSV files exist at the specified path
- Check that column names match MIMIC-III schema
- The code handles case-insensitive column names automatically

## 📚 References

- MIMIC-III Dataset: https://mimic.physionet.org/
- BioBART: https://huggingface.co/GanjinZero/biobart-v2-base
- ClinicalBERT: https://huggingface.co/emilyalsentzer/Bio_ClinicalBERT

## 📄 License

This project is for research purposes. Please ensure you have proper access to the MIMIC-III dataset and comply with its data use agreement.


