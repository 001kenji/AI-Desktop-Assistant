"""
Configuration module for the AI Assistant.
All sensitive settings should be overridden via environment variables.
"""
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional

# Base paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models" / "saved"

# Ensure directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

@dataclass
class SecurityConfig:
    """Security and permission settings"""
    # Whitelist of allowed applications (empty = all allowed with confirmation)
    ALLOWED_APPS: List[str] = field(default_factory=list)
    
    # Require confirmation for these action categories
    REQUIRES_CONFIRMATION: List[str] = field(default_factory=lambda: [
        "system_control",
        "compose_message", 
        "delete_file",
        "execute_command"
    ])
    
    # Maximum messages per hour (rate limiting)
    MAX_MESSAGES_PER_HOUR: int = 10
    
    # Enable audit logging
    ENABLE_AUDIT_LOG: bool = True
    
    def __post_init__(self):
        if self.ALLOWED_APPS is None:
            self.ALLOWED_APPS = []  # Empty means prompt for all
        
        if self.REQUIRES_CONFIRMATION is None:
            self.REQUIRES_CONFIRMATION = [
                "system_control",
                "compose_message", 
                "delete_file",
                "execute_command"
            ]

@dataclass  
class ModelConfig:
    """NLU Model configuration"""
    # Model architecture
    EMBEDDING_DIM: int = 128
    HIDDEN_DIM: int = 256
    NUM_LAYERS: int = 2
    DROPOUT: float = 0.3
    
    # Training
    BATCH_SIZE: int = 32
    LEARNING_RATE: float = 1e-3
    EPOCHS: int = 50
    EARLY_STOPPING_PATIENCE: int = 5
    
    # Vocabulary
    MAX_VOCAB_SIZE: int = 5000
    MAX_SEQ_LENGTH: int = 50

# Initialize configs
SECURITY = SecurityConfig()
MODEL = ModelConfig()

# Intent to action mapping
INTENT_ACTION_MAP = {
    "open_app": "action_open_application",
    "close_app": "action_close_application", 
    "system_control": "action_system_control",
    "compose_message": "action_compose_message",
    "query_time": "action_query_time",
    "query_weather": "action_query_weather",
    "set_reminder": "action_set_reminder",
    "search_web": "action_search_web",
    "greeting": "action_greeting",
    "goodbye": "action_goodbye",
    "help": "action_help",
    "unknown": "action_fallback"
}