# Workflow Guide

## Two-Step Workflow

This project uses a **two-step workflow** to save time when debugging:

### Step 1: Data Preparation (Run Once)
**Script:** `prepare_data.py`

Processes MIMIC-III data and creates `training_data.csv`. This step:
- Loads and filters CHARTEVENTS and NOTEEVENTS
- Preprocesses vital signs
- Converts vitals to text using BioBART
- Prepares clinical notes
- Creates risk labels
- Saves everything to CSV

**Time:** 10-30 minutes (depending on sample size)

**Run when:**
- First time setup
- Want to change sample size
- Want to regenerate data

### Step 2: Training (Can Run Multiple Times)
**Script:** `train_only.py`

Trains the model using the prepared data. This step:
- Loads `training_data.csv`
- Splits into train/val/test
- Initializes model
- Trains for specified epochs
- Saves best model

**Time:** Minutes to hours (depending on epochs and data size)

**Run when:**
- Fixing model bugs
- Experimenting with hyperparameters
- Training different model configurations

## Example Workflow

```powershell
# 1. Prepare data (once)
python prepare_data.py --sample_size 50

# 2. Train model (can run many times)
python train_only.py --epochs 1 --batch_size 1

# If you get an error, fix it and run step 2 again (no need to re-run step 1!)

# 3. Try different hyperparameters
python train_only.py --epochs 5 --batch_size 4 --lr 1e-5

# 4. Train on full dataset
python prepare_data.py  # Regenerate with full data
python train_only.py --epochs 10 --batch_size 8
```

## Benefits

✅ **Faster iteration**: Fix training bugs without re-processing data  
✅ **Experiment freely**: Try different hyperparameters quickly  
✅ **Save time**: Data preparation only runs once  
✅ **Debug easily**: Separate data issues from training issues

## File Locations

- **Training data**: `outputs/training_data.csv`
- **Saved models**: `outputs/models/best_model.pt`
- **Training logs**: `outputs/logs/training_history.json`

