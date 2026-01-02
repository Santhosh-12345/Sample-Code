"""
Text Encoding Module
Uses ClinicalBERT/BioBERT/PubMedBERT to encode both vital signs text and clinical notes
"""
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
import config
from typing import Optional, Tuple


class TextEncoder(nn.Module):
    """
    Single encoder for both vital signs text and clinical notes
    Uses ClinicalBERT/BioBERT/PubMedBERT
    """
    
    def __init__(self, model_name: Optional[str] = None, max_length: int = 512):
        """
        Initialize text encoder
        
        Args:
            model_name: HuggingFace model name (defaults to config)
            max_length: Maximum sequence length
        """
        super(TextEncoder, self).__init__()
        
        self.model_name = model_name or config.MODEL_CONFIG['text_encoder']
        self.max_length = max_length
        
        print(f"Loading text encoder: {self.model_name}")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.encoder = AutoModel.from_pretrained(self.model_name)
            
            # Add padding token if it doesn't exist
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            self.hidden_size = self.encoder.config.hidden_size
        except Exception as e:
            print(f"Warning: Could not load {self.model_name}. Using fallback.")
            print(f"Error: {e}")
            # Fallback to bert-base-uncased
            self.model_name = "bert-base-uncased"
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.encoder = AutoModel.from_pretrained(self.model_name)
            self.hidden_size = self.encoder.config.hidden_size
    
    def encode(self, texts: list, return_pooled: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode a batch of texts
        
        Args:
            texts: List of text strings
            return_pooled: If True, return pooled embeddings (CLS token)
                          If False, return sequence embeddings
        
        Returns:
            Tuple of (embeddings, attention_mask)
        """
        # Tokenize
        encoded = self.tokenizer(
            texts,
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )
        
        input_ids = encoded['input_ids'].to(next(self.encoder.parameters()).device)
        attention_mask = encoded['attention_mask'].to(next(self.encoder.parameters()).device)
        
        # Encode
        with torch.no_grad() if not self.training else torch.enable_grad():
            outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
        
        # Get embeddings
        if return_pooled:
            # Use CLS token embedding
            embeddings = outputs.last_hidden_state[:, 0, :]  # [batch_size, hidden_size]
        else:
            # Use all token embeddings
            embeddings = outputs.last_hidden_state  # [batch_size, seq_len, hidden_size]
        
        return embeddings, attention_mask
    
    def forward(self, texts: list, return_pooled: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass
        """
        return self.encode(texts, return_pooled)


class DualTextEncoder(nn.Module):
    """
    Encoder for both vital signs text and clinical notes
    Uses the same encoder for both modalities
    """
    
    def __init__(self, model_name: Optional[str] = None, 
                 max_length_vitals: int = 512,
                 max_length_notes: int = 512):
        """
        Initialize dual text encoder
        
        Args:
            model_name: HuggingFace model name
            max_length_vitals: Max length for vital signs text
            max_length_notes: Max length for clinical notes
        """
        super(DualTextEncoder, self).__init__()
        
        # Use same encoder for both
        self.encoder = TextEncoder(model_name, max_length=max(max_length_vitals, max_length_notes))
        self.max_length_vitals = max_length_vitals
        self.max_length_notes = max_length_notes
        self.hidden_size = self.encoder.hidden_size
    
    def encode_vitals(self, vital_texts: list) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode vital signs text
        
        Args:
            vital_texts: List of vital signs text strings
        
        Returns:
            Tuple of (embeddings, attention_mask)
        """
        # Temporarily set max_length
        original_max_length = self.encoder.max_length
        self.encoder.max_length = self.max_length_vitals
        
        embeddings, attention_mask = self.encoder(vital_texts, return_pooled=False)
        
        # Restore original max_length
        self.encoder.max_length = original_max_length
        
        return embeddings, attention_mask
    
    def encode_notes(self, note_texts: list) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode clinical notes
        
        Args:
            note_texts: List of clinical note text strings
        
        Returns:
            Tuple of (embeddings, attention_mask)
        """
        # Temporarily set max_length
        original_max_length = self.encoder.max_length
        self.encoder.max_length = self.max_length_notes
        
        embeddings, attention_mask = self.encoder(note_texts, return_pooled=False)
        
        # Restore original max_length
        self.encoder.max_length = original_max_length
        
        return embeddings, attention_mask
    
    def forward(self, vital_texts: list, note_texts: list) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass for both modalities
        
        Returns:
            Tuple of (vitals_embeddings, vitals_attention_mask, notes_embeddings, notes_attention_mask)
        """
        vitals_emb, vitals_mask = self.encode_vitals(vital_texts)
        notes_emb, notes_mask = self.encode_notes(note_texts)
        
        return vitals_emb, vitals_mask, notes_emb, notes_mask

