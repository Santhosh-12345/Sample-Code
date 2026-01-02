# Quick Start Guide

## Step 1: Setup Virtual Environment

### Option A: Using PowerShell Script (Recommended)
```powershell
.\setup_env.ps1
```

### Option B: Manual Setup
```powershell
# Create virtual environment
python -m venv venv

# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

## Step 2: Verify Dataset Path

Make sure your MIMIC-III CSV files are in:
```
D:\mimic-iii-clinical-database-1.4\
```

If different, edit `config.py` and update `BASE_DATA_PATH`.

## Step 3: Prepare Training Data (Run Once)

For a quick test with a small sample:
```powershell
python prepare_data.py --sample_size 50
```

This will:
- Load 50 ICU stays
- Process vital signs and clinical notes
- Save to `outputs/training_data.csv`

**Note:** This step can take 10-30 minutes depending on your system. Once done, you can train multiple times without re-running this.

## Step 4: Train Model (Can Run Multiple Times)

Once you have the training data, train the model:
```powershell
python train_only.py --epochs 1 --batch_size 1
```

If you get errors during training, you can fix them and re-run this step without re-processing data!

## Step 5: Full Training

For full dataset:
```powershell
# Prepare full data (run once, takes longer)
python prepare_data.py

# Train (can run multiple times)
python train_only.py --epochs 10 --batch_size 8
```

## Step 5: Make Predictions

```powershell
python inference.py --icustay_id <ICUSTAY_ID>
```

Replace `<ICUSTAY_ID>` with an actual ICU stay ID from your dataset.

## Troubleshooting

### "Execution Policy" Error
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Out of Memory
- Reduce batch size: `--batch_size 2`
- Use smaller sample: `--sample_size 500`

### Slow Data Loading
- First run processes all data (can take hours)
- Subsequent runs use cached data (much faster)
- Use `--sample_size` for faster initial testing

## Next Steps

1. **Customize Risk Labels**: Edit `create_risk_label()` in `data_preparation.py`
2. **Adjust Hyperparameters**: Edit `config.py`
3. **Experiment with Models**: Try different text encoders in `config.py`

