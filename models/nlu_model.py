"""
PyTorch-based Intent Classification Model.
Uses Embedding + BiLSTM + Attention architecture.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional

class AttentionLayer(nn.Module):
    """Self-attention mechanism for focusing on relevant words"""
    
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.attention = nn.Linear(hidden_dim * 2, 1)  # *2 for bidirectional
        
    def forward(self, lstm_output: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        lstm_output: (batch, seq_len, hidden*2)
        mask: (batch, seq_len) - 1 for real tokens, 0 for padding
        """
        # Calculate attention scores
        scores = self.attention(lstm_output).squeeze(-1)  # (batch, seq_len)
        scores = scores.masked_fill(mask == 0, float('-inf'))
        weights = F.softmax(scores, dim=1)  # (batch, seq_len)
        
        # Apply attention
        context = torch.bmm(weights.unsqueeze(1), lstm_output).squeeze(1)  # (batch, hidden*2)
        
        return context, weights


class IntentClassifier(nn.Module):
    """
    BiLSTM with Attention for Intent Classification.
    Lightweight and effective for desktop assistant use case.
    """
    
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_layers: int = 2,
        dropout: float = 0.3,
        max_length: int = 50
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.max_length = max_length
        
        # Embedding layer
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0  # Assuming 0 is PAD
        )
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)
        
        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Attention mechanism
        self.attention = AttentionLayer(hidden_dim)
        
        # Classification head
        classifier_input = hidden_dim * 2  # Bidirectional
        self.classifier = nn.Sequential(
            nn.Linear(classifier_input, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Xavier initialization for better convergence"""
        for name, param in self.lstm.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
                
    def forward(
        self, 
        x: torch.Tensor, 
        lengths: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: (batch_size, seq_len) token indices
            lengths: (batch_size) actual lengths before padding
            
        Returns:
            Dictionary with logits, probabilities, and attention weights
        """
        batch_size, seq_len = x.shape
        
        # Create mask (1 for real tokens, 0 for padding)
        if lengths is not None:
            mask = torch.arange(seq_len, device=x.device).unsqueeze(0) < lengths.unsqueeze(1)
        else:
            mask = (x != 0).float()
        
        # Embedding
        embedded = self.dropout(self.embedding(x))  # (batch, seq_len, embedding_dim)
        
        # LSTM
        lstm_out, (hidden, cell) = self.lstm(embedded)
        # lstm_out: (batch, seq_len, hidden*2)
        
        # Self-attention
        context, attn_weights = self.attention(lstm_out, mask)
        
        # Classification
        logits = self.classifier(context)
        probs = F.softmax(logits, dim=1)
        
        return {
            'logits': logits,
            'probs': probs,
            'attention': attn_weights,
            'context': context
        }
    
    def predict(self, x: torch.Tensor) -> Tuple[int, float]:
        """Get prediction and confidence for single input"""
        self.eval()
        with torch.no_grad():
            outputs = self.forward(x.unsqueeze(0))
            probs = outputs['probs'][0]
            pred_idx = int(torch.argmax(probs).item())  # Cast to int
            confidence = float(probs[pred_idx].item())  # Cast to float
        return pred_idx, confidence
    
    def get_attention_map(self, x: torch.Tensor, tokenizer) -> List[Tuple[str, float]]:
        """Get word importance scores for interpretability"""
        self.eval()
        with torch.no_grad():
            outputs = self.forward(x.unsqueeze(0))
            attn_weights = outputs['attention'][0].cpu().numpy()
            
        tokens = tokenizer.decode(x.tolist()).split()
        scores = attn_weights[:len(tokens)]
        
        return list(zip(tokens, scores))


class NLUPipeline:
    """Complete NLU pipeline: tokenizer + model"""
    
    def __init__(self, model_path: Optional[str] = None):
        self.tokenizer = None
        self.model = None
        self.intent_names = []
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        if model_path:
            self.load(model_path)
    
    def build(self, texts: List[str], labels: List[int], intent_names: List[str], config):
        """Initialize and build the pipeline"""
        from utils.text_processing import Tokenizer
        
        # Build tokenizer
        self.tokenizer = Tokenizer(
            max_vocab_size=config.MAX_VOCAB_SIZE,
            max_length=config.MAX_SEQ_LENGTH
        )
        self.tokenizer.build_vocab(texts)
        
        # Initialize model
        num_classes = len(set(labels))
        self.model = IntentClassifier(
            vocab_size=len(self.tokenizer.word_to_idx),
            embedding_dim=config.EMBEDDING_DIM,
            hidden_dim=config.HIDDEN_DIM,
            num_classes=num_classes,
            num_layers=config.NUM_LAYERS,
            dropout=config.DROPOUT,
            max_length=config.MAX_SEQ_LENGTH
        ).to(self.device)
        
        self.intent_names = intent_names
        
    def predict_intent(self, text: str) -> Dict:
        """
        Full prediction pipeline.
        
        Returns:
            {
                'intent': str,
                'confidence': float,
                'all_probs': Dict[str, float],
                'attention': List[Tuple[str, float]]
            }
        """
        if self.model is None or self.tokenizer is None:
            raise ValueError("Model not loaded or built")
        
        # Encode
        indices = self.tokenizer.encode(text)
        x = torch.tensor(indices, device=self.device)
        
        # Predict
        pred_idx, confidence = self.model.predict(x)
        intent = self.intent_names[pred_idx] if pred_idx < len(self.intent_names) else "unknown"
        
        # Get all probabilities
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(x.unsqueeze(0))
            probs = outputs['probs'][0].cpu().numpy()
        
        all_probs = {
            name: float(prob) 
            for name, prob in zip(self.intent_names, probs)
        }
        
        # Get attention map
        attention = self.model.get_attention_map(x, self.tokenizer)
        
        return {
            'intent': intent,
            'confidence': confidence,
            'all_probs': all_probs,
            'attention': attention
        }
    
    def save(self, path: str):
        """Save complete pipeline"""
        import os
        import json
        
        if self.model is None:
            raise ValueError("Model is not initialized")
        if self.tokenizer is None:
            raise ValueError("Tokenizer is not initialized")
        
        os.makedirs(path, exist_ok=True)
        
        # Save model weights
        torch.save(self.model.state_dict(), f"{path}/model.pt")
        
        # Save tokenizer
        self.tokenizer.save(f"{path}/tokenizer.json")
        
        # Save metadata
        metadata = {
            'intent_names': self.intent_names,
            'model_config': {
                'vocab_size': len(self.tokenizer.word_to_idx),
                'embedding_dim': self.model.embedding.embedding_dim,
                'hidden_dim': self.model.hidden_dim,
                'num_classes': len(self.intent_names)
            }
        }
        with open(f"{path}/metadata.json", 'w') as f:
            json.dump(metadata, f)
        
    def load(self, path: str):
        """Load complete pipeline"""
        from utils.text_processing import Tokenizer
        
        # Load metadata
        import json
        with open(f"{path}/metadata.json", 'r') as f:
            metadata = json.load(f)
        
        self.intent_names = metadata['intent_names']
        config = metadata['model_config']
        
        # Load tokenizer
        self.tokenizer = Tokenizer()
        self.tokenizer.load(f"{path}/tokenizer.json")
        
        # Initialize and load model
        self.model = IntentClassifier(
            vocab_size=config['vocab_size'],
            embedding_dim=config['embedding_dim'],
            hidden_dim=config['hidden_dim'],
            num_classes=config['num_classes'],
            num_layers=2,  # Default, could be saved in metadata
            dropout=0.3,
            max_length=self.tokenizer.max_length
        ).to(self.device)
        
        self.model.load_state_dict(torch.load(f"{path}/model.pt", map_location=self.device))
        self.model.eval()