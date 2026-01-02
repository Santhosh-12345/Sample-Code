"""
Main training script for Cross-Modal Attention Framework
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import os
import json
from datetime import datetime

import config
from cross_modal_model import RiskPredictionModel
import data_loader
import data_preparation


class RiskPredictionDataset(Dataset):
    """
    Dataset for risk prediction
    """
    
    def __init__(self, data: pd.DataFrame):
        """
        Initialize dataset
        
        Args:
            data: DataFrame with 'vital_text', 'note_text', 'risk_label' columns
        """
        self.data = data.reset_index(drop=True)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        return {
            'vital_text': str(row['vital_text']),
            'note_text': str(row['note_text']),
            'risk_label': float(row['risk_label'])
        }


def collate_fn(batch):
    """
    Collate function for DataLoader
    """
    vital_texts = [item['vital_text'] for item in batch]
    note_texts = [item['note_text'] for item in batch]
    risk_labels = torch.tensor([item['risk_label'] for item in batch], dtype=torch.float32)
    
    return {
        'vital_texts': vital_texts,
        'note_texts': note_texts,
        'risk_labels': risk_labels
    }


def train_epoch(model, dataloader, optimizer, criterion, device):
    """
    Train for one epoch
    """
    model.train()
    total_loss = 0
    num_batches = 0
    
    progress_bar = tqdm(dataloader, desc="Training")
    
    for batch in progress_bar:
        vital_texts = batch['vital_texts']
        note_texts = batch['note_texts']
        risk_labels = batch['risk_labels'].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        predictions = model(vital_texts, note_texts).squeeze()
        
        # Compute loss
        loss = criterion(predictions, risk_labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        
        progress_bar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0
    return avg_loss


def validate(model, dataloader, criterion, device):
    """
    Validate model
    """
    model.eval()
    total_loss = 0
    num_batches = 0
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            vital_texts = batch['vital_texts']
            note_texts = batch['note_texts']
            risk_labels = batch['risk_labels'].to(device)
            
            # Forward pass
            predictions = model(vital_texts, note_texts).squeeze()
            
            # Compute loss
            loss = criterion(predictions, risk_labels)
            
            total_loss += loss.item()
            num_batches += 1
            
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(risk_labels.cpu().numpy())
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0
    
    # Compute metrics
    predictions_array = np.array(all_predictions)
    labels_array = np.array(all_labels)
    
    mae = np.mean(np.abs(predictions_array - labels_array))
    mse = np.mean((predictions_array - labels_array) ** 2)
    rmse = np.sqrt(mse)
    
    return avg_loss, mae, mse, rmse


def train_model(data_path: str = None,
                load_from_cache: bool = True,
                sample_size: int = None,
                num_epochs: int = None,
                batch_size: int = None,
                learning_rate: float = None):
    """
    Main training function
    
    Args:
        data_path: Path to preprocessed training data CSV (optional)
        load_from_cache: Whether to load from cache or regenerate
        sample_size: Sample size for data loading (for faster processing)
        num_epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
    """
    print("=" * 50)
    print("Cross-Modal Attention Framework - Training")
    print("=" * 50)
    
    # Use config defaults if not provided
    num_epochs = num_epochs or config.MODEL_CONFIG['num_epochs']
    batch_size = batch_size or config.MODEL_CONFIG['batch_size']
    learning_rate = learning_rate or config.MODEL_CONFIG['learning_rate']
    
    # Device
    device = torch.device(config.TRAIN_CONFIG['device'])
    print(f"Using device: {device}")
    
    # Load or prepare data
    cache_path = os.path.join(config.OUTPUT_DIR, 'training_data.csv')
    
    if data_path and os.path.exists(data_path):
        print(f"Loading training data from {data_path}")
        try:
            train_data = pd.read_csv(data_path)
            if len(train_data) == 0:
                print("Warning: Data file is empty. Regenerating...")
                train_data = None
        except Exception as e:
            print(f"Error loading data file: {e}. Regenerating...")
            train_data = None
    elif load_from_cache and os.path.exists(cache_path):
        print(f"Loading training data from cache: {cache_path}")
        try:
            # Check file size first
            file_size = os.path.getsize(cache_path)
            if file_size == 0:
                print("Warning: Cache file is empty. Regenerating...")
                os.remove(cache_path)
                train_data = None
            else:
                train_data = pd.read_csv(cache_path)
                if len(train_data) == 0:
                    print("Warning: Cache file has no data rows. Regenerating...")
                    os.remove(cache_path)
                    train_data = None
        except pd.errors.EmptyDataError:
            print("Warning: Cache file is empty or invalid. Regenerating...")
            try:
                os.remove(cache_path)
            except:
                pass
            train_data = None
        except Exception as e:
            print(f"Error loading cache file: {e}. Regenerating...")
            # Delete invalid cache file
            try:
                os.remove(cache_path)
                print(f"Deleted invalid cache file: {cache_path}")
            except:
                pass
            train_data = None
    else:
        train_data = None
    
    if train_data is None:
        print("Preparing training data...")
        # Load raw data
        raw_data = data_loader.load_and_prepare_data(sample_size=sample_size)
        
        # Check if we have any data
        if len(raw_data['icustays']) == 0:
            print("\n" + "=" * 50)
            print("ERROR: No ICU stays found with both vitals and notes!")
            print("=" * 50)
            print("\nPossible reasons:")
            print("1. Data files are missing or inaccessible")
            print("2. Column names don't match expected format")
            print("3. No overlap between chartevents and noteevents")
            print("\nTry running: python check_data.py")
            return
        
        # Prepare training data
        # Note: sample_size already applied in load_and_prepare_data
        training_examples = data_preparation.prepare_training_data(
            raw_data,
            sample_size=None,  # Don't sample again - already done in load_and_prepare_data
            use_biobart=True
        )
        
        # Check if we got any training examples
        if len(training_examples) == 0:
            print("\n" + "=" * 50)
            print("ERROR: No training examples generated!")
            print("=" * 50)
            print("\nPossible reasons:")
            print("1. No vital signs found for the ICU stays")
            print("2. No clinical notes found for the ICU stays")
            print("3. Data preprocessing issues")
            return
        
        # Save to cache
        data_preparation.save_training_data(training_examples, cache_path)
        train_data = pd.DataFrame(training_examples)
    
    print(f"Loaded {len(train_data)} training examples")
    
    # Check if we have any data
    if len(train_data) == 0:
        print("\n" + "=" * 50)
        print("ERROR: No training data found!")
        print("=" * 50)
        print("\nPossible reasons:")
        print("1. No ICU stays have both vital signs and clinical notes")
        print("2. Data files are missing or inaccessible")
        print("3. Column names don't match expected format")
        print("\nTry running: python check_data.py")
        print("Or increase sample_size if you used one")
        return
    
    # Split data
    train_df, temp_df = train_test_split(
        train_data,
        test_size=1 - config.TRAIN_CONFIG['train_split'],
        random_state=config.TRAIN_CONFIG['random_seed']
    )
    
    val_size = config.TRAIN_CONFIG['val_split'] / (config.TRAIN_CONFIG['val_split'] + config.TRAIN_CONFIG['test_split'])
    val_df, test_df = train_test_split(
        temp_df,
        test_size=1 - val_size,
        random_state=config.TRAIN_CONFIG['random_seed']
    )
    
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    # Create datasets
    train_dataset = RiskPredictionDataset(train_df)
    val_dataset = RiskPredictionDataset(val_df)
    test_dataset = RiskPredictionDataset(test_df)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0  # Set to 0 for Windows compatibility
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )
    
    # Initialize model
    print("Initializing model...")
    model = RiskPredictionModel(
        hidden_size=config.MODEL_CONFIG['hidden_size'],
        num_heads=config.MODEL_CONFIG['num_attention_heads'],
        num_layers=config.MODEL_CONFIG['num_layers'],
        dropout=config.MODEL_CONFIG['dropout'],
        text_encoder_model=config.MODEL_CONFIG['text_encoder']
    )
    model.to(device)
    
    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.01
    )
    
    # Training loop
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []
    
    print("\nStarting training...")
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        print("-" * 50)
        
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        train_losses.append(train_loss)
        
        # Validate
        val_loss, val_mae, val_mse, val_rmse = validate(model, val_loader, criterion, device)
        val_losses.append(val_loss)
        
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f}, MAE: {val_mae:.4f}, RMSE: {val_rmse:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model_path = os.path.join(config.MODEL_SAVE_DIR, 'best_model.pt')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'config': config.MODEL_CONFIG
            }, model_path)
            print(f"Saved best model to {model_path}")
    
    # Test evaluation
    print("\n" + "=" * 50)
    print("Final Test Evaluation")
    print("=" * 50)
    test_loss, test_mae, test_mse, test_rmse = validate(model, test_loader, criterion, device)
    print(f"Test Loss: {test_loss:.4f}, MAE: {test_mae:.4f}, RMSE: {test_rmse:.4f}")
    
    # Save training history
    history = {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'test_metrics': {
            'loss': float(test_loss),
            'mae': float(test_mae),
            'mse': float(test_mse),
            'rmse': float(test_rmse)
        }
    }
    
    history_path = os.path.join(config.LOG_DIR, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"Saved training history to {history_path}")
    
    print("\nTraining completed!")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train Cross-Modal Attention Model')
    parser.add_argument('--data_path', type=str, default=None, help='Path to preprocessed data CSV')
    parser.add_argument('--no_cache', action='store_true', help='Do not load from cache')
    parser.add_argument('--sample_size', type=int, default=None, help='Sample size for data loading')
    parser.add_argument('--epochs', type=int, default=None, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=None, help='Batch size')
    parser.add_argument('--lr', type=float, default=None, help='Learning rate')
    
    args = parser.parse_args()
    
    train_model(
        data_path=args.data_path,
        load_from_cache=not args.no_cache,
        sample_size=args.sample_size,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr
    )

