# What's Next? - Next Steps Guide

## ✅ Training Completed Successfully!

Your model has been trained and saved. Here are your options:

---

## Option 1: Train for More Epochs (Recommended)

Your model trained for only 1 epoch. Train longer to improve performance:

```powershell
python train_only.py --epochs 10 --batch_size 4
```

**Why:** More epochs = better learning. Your validation loss was 0.0444, which is good, but more training can improve it further.

---

## Option 2: Make Predictions on New Data

Use the trained model to predict risk scores for ICU stays:

```powershell
python inference.py --icustay_id <ICUSTAY_ID>
```

**Example:**
```powershell
# First, find an ICU stay ID from your data
python -c "import pandas as pd; df = pd.read_csv('outputs/training_data.csv'); print('Sample ICU stay IDs:'); print(df['icustay_id'].head().tolist())"

# Then use one of those IDs
python inference.py --icustay_id 200001
```

---

## Option 3: Train on More Data

Currently trained on 50 ICU stays. Train on more for better generalization:

```powershell
# Prepare more data (takes longer)
python prepare_data.py --sample_size 500

# Then train
python train_only.py --epochs 10 --batch_size 8
```

---

## Option 4: Experiment with Hyperparameters

Try different learning rates, batch sizes, etc.:

```powershell
# Lower learning rate for fine-tuning
python train_only.py --epochs 5 --batch_size 4 --lr 1e-5

# Larger batch size (faster training)
python train_only.py --epochs 10 --batch_size 8 --lr 2e-5
```

---

## Option 5: Analyze Training Results

Check your training history:

```powershell
# View training history
python -c "import json; data = json.load(open('outputs/logs/training_history.json')); print('Train losses:', data['train_losses']); print('Val losses:', data['val_losses']); print('Test metrics:', data['test_metrics'])"
```

---

## Option 6: View Model Performance

Check your model's predictions vs actual labels:

```powershell
python -c "import pandas as pd; import json; df = pd.read_csv('outputs/training_data.csv'); print('Risk label distribution:'); print(df['risk_label'].describe()); print('\nSample predictions would be in range [0, 1]')"
```

---

## Recommended Next Steps (In Order)

### Step 1: Train Longer (Most Important)
```powershell
python train_only.py --epochs 10 --batch_size 4
```
This will improve your model significantly.

### Step 2: Prepare More Data
```powershell
python prepare_data.py --sample_size 200
```

### Step 3: Train on Larger Dataset
```powershell
python train_only.py --epochs 10 --batch_size 8
```

### Step 4: Make Predictions
```powershell
python inference.py --icustay_id <ICUSTAY_ID>
```

---

## Quick Reference

**Most Common Next Steps:**
```powershell
# Train longer
python train_only.py --epochs 10 --batch_size 4

# More data + train
python prepare_data.py --sample_size 200
python train_only.py --epochs 10 --batch_size 8

# Make predictions
python inference.py --icustay_id <ID>
```

**Check Results:**
- Model saved: `outputs/models/best_model.pt`
- Training history: `outputs/logs/training_history.json`
- Training data: `outputs/training_data.csv`

---

## Current Model Performance

- **Train Loss:** 0.1286
- **Validation Loss:** 0.0444 ✅ (Good!)
- **Test Loss:** 0.1001
- **Test MAE:** 0.2521 (Mean Absolute Error)
- **Test RMSE:** 0.3164 (Root Mean Squared Error)

**Interpretation:**
- Lower validation loss than train loss suggests the model is learning well
- RMSE of 0.3164 means predictions are off by ~0.32 on average (on a 0-1 scale)
- More training should improve these metrics

