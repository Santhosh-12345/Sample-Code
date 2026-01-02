# Step-by-Step Guide for VSCode Terminal

Follow these steps **one by one** in the VSCode integrated terminal (PowerShell).

## Prerequisites Check

### Step 1: Verify Python Installation
```powershell
python --version
```
**Expected:** Python 3.8 or higher

### Step 2: Navigate to Project Directory
```powershell
cd D:\mimic-iii-clinical-database-1.4\Programs
```

---

## Setup Virtual Environment

### Step 3: Create Virtual Environment
```powershell
python -m venv venv
```
**Wait for:** Command to complete (may take 30 seconds)

### Step 4: Activate Virtual Environment
```powershell
.\venv\Scripts\Activate.ps1
```
**Expected:** You should see `(venv)` at the start of your prompt

**If you get an execution policy error, run this first:**
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```
Then try Step 4 again.

### Step 5: Upgrade pip
```powershell
python -m pip install --upgrade pip
```

### Step 6: Install Dependencies
```powershell
pip install -r requirements.txt
```
**Wait for:** All packages to install (5-10 minutes)

---

## Verify Data Files

### Step 7: Check Data Files
```powershell
python check_data.py
```
**Expected:** Should show "✓ All data files are accessible!"

---

## Prepare Training Data (Run Once)

### Step 8: Prepare Training Data with Small Sample
```powershell
python prepare_data.py --sample_size 50
```
**Wait for:** 
- Data loading (5-10 minutes)
- BioBART model download (1-2 minutes on first run)
- Data processing (5-10 minutes)

**Expected output:** "Data preparation complete! Generated 50 training examples"

**Note:** This step only needs to run once. If you get errors later, you can skip this and go directly to training.

---

## Train the Model

### Step 9: Train the Model
```powershell
python train_only.py --epochs 1 --batch_size 1
```
**Wait for:**
- Model initialization (1-2 minutes for first run - downloads ClinicalBERT)
- Training (5-15 minutes per epoch)

**Expected output:** Training progress bars and loss values

---

## (Optional) Full Training

### Step 10: Prepare Full Dataset (Optional)
```powershell
python prepare_data.py
```
**Note:** This processes the entire dataset (can take 1-2 hours). Only run if you want to train on all data.

### Step 11: Train on Full Dataset (Optional)
```powershell
python train_only.py --epochs 10 --batch_size 8
```

---

## Troubleshooting Commands

### If you get "No training data found":
```powershell
python prepare_data.py --sample_size 50
```

### If you get "Out of memory" errors:
```powershell
python prepare_data.py --sample_size 20
python train_only.py --epochs 1 --batch_size 1
```

### If you want to check what files were created:
```powershell
dir outputs
dir outputs\models
dir outputs\logs
```

### To see training data:
```powershell
python -c "import pandas as pd; df = pd.read_csv('outputs/training_data.csv'); print(f'Rows: {len(df)}'); print(df.head())"
```

---

## Quick Reference

**First Time Setup:**
```powershell
cd D:\mimic-iii-clinical-database-1.4\Programs
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python check_data.py
python prepare_data.py --sample_size 50
python train_only.py --epochs 1 --batch_size 1
```

**Subsequent Runs (if data already prepared):**
```powershell
cd D:\mimic-iii-clinical-database-1.4\Programs
.\venv\Scripts\Activate.ps1
python train_only.py --epochs 1 --batch_size 1
```

---

## Expected File Structure After Running

```
Programs/
├── outputs/
│   ├── training_data.csv          (after Step 8)
│   ├── models/
│   │   └── best_model.pt          (after Step 9)
│   └── logs/
│       └── training_history.json   (after Step 9)
```

---

## Notes

- **Each step must complete** before moving to the next
- **Wait for prompts** - some steps take several minutes
- **Don't close terminal** between steps (keeps venv activated)
- **If an error occurs**, read the error message and check the troubleshooting section above


