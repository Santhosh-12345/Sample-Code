"""
Cross-Modal Attention Transformer Model
Learns interactions between vital signs text and clinical notes
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional
from text_encoding import DualTextEncoder
import config


class CrossModalAttention(nn.Module):
    """
    Cross-modal attention mechanism
    Allows vitals to attend to notes and notes to attend to vitals
    """
    
    def __init__(self, hidden_size: int, num_heads: int = 12, dropout: float = 0.1):
        """
        Initialize cross-modal attention
        
        Args:
            hidden_size: Hidden dimension size
            num_heads: Number of attention heads
            dropout: Dropout rate
        """
        super(CrossModalAttention, self).__init__()
        
        assert hidden_size % num_heads == 0, "hidden_size must be divisible by num_heads"
        
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        # Query, Key, Value projections
        self.Wq = nn.Linear(hidden_size, hidden_size)
        self.Wk = nn.Linear(hidden_size, hidden_size)
        self.Wv = nn.Linear(hidden_size, hidden_size)
        
        # Output projection
        self.Wo = nn.Linear(hidden_size, hidden_size)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size)
    
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                query_mask: Optional[torch.Tensor] = None,
                key_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Cross-modal attention forward pass
        
        Args:
            query: Query tensor [batch_size, seq_len_q, hidden_size]
            key: Key tensor [batch_size, seq_len_k, hidden_size]
            value: Value tensor [batch_size, seq_len_k, hidden_size]
            query_mask: Attention mask for query [batch_size, seq_len_q]
            key_mask: Attention mask for key [batch_size, seq_len_k]
        
        Returns:
            Attended output [batch_size, seq_len_q, hidden_size]
        """
        batch_size, seq_len_q, _ = query.shape
        seq_len_k = key.shape[1]
        
        # Save residual
        residual = query
        
        # Project to Q, K, V
        Q = self.Wq(query)  # [batch_size, seq_len_q, hidden_size]
        K = self.Wk(key)    # [batch_size, seq_len_k, hidden_size]
        V = self.Wv(value)  # [batch_size, seq_len_k, hidden_size]
        
        # Reshape for multi-head attention
        Q = Q.view(batch_size, seq_len_q, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len_k, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len_k, self.num_heads, self.head_dim).transpose(1, 2)
        # Now shapes: [batch_size, num_heads, seq_len, head_dim]
        
        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # [batch_size, num_heads, seq_len_q, seq_len_k]
        
        # Apply masks
        # scores shape: [batch_size, num_heads, seq_len_q, seq_len_k]
        if key_mask is not None:
            # key_mask shape: [batch_size, seq_len_k]
            # Expand to: [batch_size, 1, 1, seq_len_k] to match scores last dimension
            key_mask_expanded = key_mask.unsqueeze(1).unsqueeze(1)  # [batch_size, 1, 1, seq_len_k]
            # Mask out positions where key_mask is 0 (padding tokens)
            scores = scores.masked_fill(key_mask_expanded == 0, float('-inf'))
        
        if query_mask is not None:
            # query_mask shape: [batch_size, seq_len_q]
            # Expand to: [batch_size, 1, seq_len_q, 1] to match scores third dimension
            query_mask_expanded = query_mask.unsqueeze(1).unsqueeze(-1)  # [batch_size, 1, seq_len_q, 1]
            # Mask out positions where query_mask is 0 (padding tokens)
            scores = scores.masked_fill(query_mask_expanded == 0, float('-inf'))
        
        # Softmax
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        attended = torch.matmul(attention_weights, V)
        # [batch_size, num_heads, seq_len_q, head_dim]
        
        # Concatenate heads
        attended = attended.transpose(1, 2).contiguous()
        attended = attended.view(batch_size, seq_len_q, self.hidden_size)
        
        # Output projection
        output = self.Wo(attended)
        output = self.dropout(output)
        
        # Residual connection and layer norm
        output = self.layer_norm(output + residual)
        
        return output


class CrossModalTransformer(nn.Module):
    """
    Cross-Modal Attention Transformer
    Processes both vital signs and clinical notes with cross-modal attention
    """
    
    def __init__(self, 
                 hidden_size: int = 768,
                 num_heads: int = 12,
                 num_layers: int = 6,
                 dropout: float = 0.1,
                 text_encoder_model: Optional[str] = None):
        """
        Initialize cross-modal transformer
        
        Args:
            hidden_size: Hidden dimension size
            num_heads: Number of attention heads
            num_layers: Number of transformer layers
            dropout: Dropout rate
            text_encoder_model: Text encoder model name
        """
        super(CrossModalTransformer, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_layers = num_layers
        
        # Text encoder for both modalities
        self.text_encoder = DualTextEncoder(
            model_name=text_encoder_model,
            max_length_vitals=config.MODEL_CONFIG['max_length_vitals_text'],
            max_length_notes=config.MODEL_CONFIG['max_length_clinical_notes']
        )
        
        # Projection layers to match hidden_size
        encoder_hidden_size = self.text_encoder.hidden_size
        if encoder_hidden_size != hidden_size:
            self.vitals_proj = nn.Linear(encoder_hidden_size, hidden_size)
            self.notes_proj = nn.Linear(encoder_hidden_size, hidden_size)
        else:
            self.vitals_proj = nn.Identity()
            self.notes_proj = nn.Identity()
        
        # Cross-modal attention layers
        self.cross_attention_layers = nn.ModuleList([
            CrossModalAttention(hidden_size, num_heads, dropout)
            for _ in range(num_layers)
        ])
        
        # Feed-forward networks
        self.ffn_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, hidden_size * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size * 4, hidden_size),
                nn.Dropout(dropout),
                nn.LayerNorm(hidden_size)
            )
            for _ in range(num_layers)
        ])
        
        # Final fusion layer
        self.fusion_layer = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_size)
        )
    
    def forward(self, vital_texts: list, note_texts: list) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            vital_texts: List of vital signs text strings
            note_texts: List of clinical note text strings
        
        Returns:
            Fused representations [batch_size, hidden_size]
        """
        # Encode texts
        vitals_emb, vitals_mask, notes_emb, notes_mask = self.text_encoder(
            vital_texts, note_texts
        )
        
        # Project to hidden_size
        vitals_emb = self.vitals_proj(vitals_emb)
        notes_emb = self.notes_proj(notes_emb)
        
        # Apply cross-modal attention layers
        vitals_attended = vitals_emb
        notes_attended = notes_emb
        
        for i, (cross_attn, ffn) in enumerate(zip(self.cross_attention_layers, self.ffn_layers)):
            # Vitals attend to notes
            vitals_attended = cross_attn(
                query=vitals_attended,
                key=notes_attended,
                value=notes_attended,
                query_mask=vitals_mask,
                key_mask=notes_mask
            )
            
            # Notes attend to vitals
            notes_attended = cross_attn(
                query=notes_attended,
                key=vitals_attended,
                value=vitals_attended,
                query_mask=notes_mask,
                key_mask=vitals_mask
            )
            
            # Feed-forward
            vitals_attended = ffn(vitals_attended)
            notes_attended = ffn(notes_attended)
        
        # Pool representations (mean pooling with mask)
        vitals_pooled = self._masked_mean_pool(vitals_attended, vitals_mask)
        notes_pooled = self._masked_mean_pool(notes_attended, notes_mask)
        
        # Fuse
        fused = torch.cat([vitals_pooled, notes_pooled], dim=-1)
        fused = self.fusion_layer(fused)
        
        return fused
    
    def _masked_mean_pool(self, embeddings: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Mean pooling with attention mask
        
        Args:
            embeddings: [batch_size, seq_len, hidden_size]
            mask: [batch_size, seq_len]
        
        Returns:
            Pooled embeddings [batch_size, hidden_size]
        """
        # Expand mask
        mask_expanded = mask.unsqueeze(-1).float()  # [batch_size, seq_len, 1]
        
        # Sum embeddings
        summed = (embeddings * mask_expanded).sum(dim=1)  # [batch_size, hidden_size]
        
        # Divide by sum of mask
        mask_sum = mask_expanded.sum(dim=1)  # [batch_size, 1]
        mask_sum = torch.clamp(mask_sum, min=1e-9)  # Avoid division by zero
        
        pooled = summed / mask_sum
        
        return pooled


class RiskPredictionModel(nn.Module):
    """
    Complete model for risk prediction
    Combines cross-modal transformer with prediction head
    """
    
    def __init__(self,
                 hidden_size: int = 768,
                 num_heads: int = 12,
                 num_layers: int = 6,
                 dropout: float = 0.1,
                 text_encoder_model: Optional[str] = None):
        """
        Initialize risk prediction model
        
        Args:
            hidden_size: Hidden dimension size
            num_heads: Number of attention heads
            num_layers: Number of transformer layers
            dropout: Dropout rate
            text_encoder_model: Text encoder model name
        """
        super(RiskPredictionModel, self).__init__()
        
        # Cross-modal transformer
        self.cross_modal_transformer = CrossModalTransformer(
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
            text_encoder_model=text_encoder_model
        )
        
        # Prediction head
        self.prediction_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, hidden_size // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 4, 1),
            nn.Sigmoid()  # Output risk score in range [0, 1]
        )
    
    def forward(self, vital_texts: list, note_texts: list) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            vital_texts: List of vital signs text strings
            note_texts: List of clinical note text strings
        
        Returns:
            Risk scores [batch_size, 1] in range [0, 1]
        """
        # Get fused representations
        fused_repr = self.cross_modal_transformer(vital_texts, note_texts)
        
        # Predict risk score
        risk_score = self.prediction_head(fused_repr)
        
        return risk_score

