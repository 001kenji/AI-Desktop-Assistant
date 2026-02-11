"""
Text preprocessing and tokenization utilities.
Uses simple but effective approach suitable for intent classification.
"""
import re
import json
import random
from typing import List, Dict, Tuple, Optional
from collections import Counter
import numpy as np

class Tokenizer:
    """
    Simple word-level tokenizer with vocabulary management.
    For production, consider using HuggingFace Tokenizers or spaCy.
    """
    
    def __init__(self, max_vocab_size: int = 5000, max_length: int = 50):
        self.max_vocab_size = max_vocab_size
        self.max_length = max_length
        
        # Special tokens
        self.PAD_TOKEN = "<PAD>"
        self.UNK_TOKEN = "<UNK>"
        self.SLOT_TOKEN = "<SLOT>"  # Replaces slot placeholders
        
        self.word_to_idx = {}
        self.idx_to_word = {}
        self.vocab_built = False
        
    def _clean_text(self, text: str) -> str:
        """Normalize and clean input text"""
        text = text.lower().strip()
        # Replace slot placeholders like {app_name} with special token
        text = re.sub(r'\{[^}]+\}', self.SLOT_TOKEN, text)
        # Remove punctuation except apostrophes
        text = re.sub(r'[^\w\s\']', ' ', text)
        # Collapse whitespace
        text = ' '.join(text.split())
        return text
    
    def tokenize(self, text: str) -> List[str]:
        """Split text into tokens"""
        text = self._clean_text(text)
        return text.split()
    
    def build_vocab(self, texts: List[str]):
        """Build vocabulary from corpus"""
        all_tokens = []
        for text in texts:
            all_tokens.extend(self.tokenize(text))
        
        # Count frequencies
        counter = Counter(all_tokens)
        most_common = counter.most_common(self.max_vocab_size - 3)  # Reserve space for special tokens
        
        # Build vocab
        self.word_to_idx = {
            self.PAD_TOKEN: 0,
            self.UNK_TOKEN: 1,
            self.SLOT_TOKEN: 2
        }
        
        for word, _ in most_common:
            if word not in self.word_to_idx:
                self.word_to_idx[word] = len(self.word_to_idx)
        
        self.idx_to_word = {v: k for k, v in self.word_to_idx.items()}
        self.vocab_built = True
        
        print(f"Vocabulary built: {len(self.word_to_idx)} tokens")
        
    def encode(self, text: str) -> List[int]:
        """Convert text to sequence of indices"""
        if not self.vocab_built:
            raise ValueError("Vocabulary not built. Call build_vocab() first.")
        
        tokens = self.tokenize(text)
        indices = []
        
        for token in tokens:
            idx = self.word_to_idx.get(token, self.word_to_idx[self.UNK_TOKEN])
            indices.append(idx)
        
        # Pad or truncate
        if len(indices) < self.max_length:
            indices.extend([self.word_to_idx[self.PAD_TOKEN]] * (self.max_length - len(indices)))
        else:
            indices = indices[:self.max_length]
            
        return indices
    
    def decode(self, indices: List[int]) -> str:
        """Convert indices back to text"""
        words = []
        for idx in indices:
            if idx == self.word_to_idx[self.PAD_TOKEN]:
                break
            word = self.idx_to_word.get(idx, self.UNK_TOKEN)
            if word != self.UNK_TOKEN:
                words.append(word)
        return ' '.join(words)
    
    def save(self, path: str):
        """Save tokenizer state"""
        state = {
            'word_to_idx': self.word_to_idx,
            'max_length': self.max_length,
            'max_vocab_size': self.max_vocab_size
        }
        with open(path, 'w') as f:
            json.dump(state, f)
    
    def load(self, path: str):
        """Load tokenizer state"""
        with open(path, 'r') as f:
            state = json.load(f)
        self.word_to_idx = state['word_to_idx']
        self.idx_to_word = {v: k for k, v in self.word_to_idx.items()}
        self.max_length = state['max_length']
        self.max_vocab_size = state['max_vocab_size']
        self.vocab_built = True


class DatasetLoader:
    """Load and prepare training data from intents.json"""
    
    def __init__(self, data_path: str = "data/intents.json"):
        self.data_path = data_path
        self.intents = []
        self.intent_to_idx = {}
        self.idx_to_intent = {}
        
    def load(self) -> Tuple[List[str], List[int], List[str]]:
        """
        Returns: (texts, labels, intent_names)
        """
        with open(self.data_path, 'r') as f:
            data = json.load(f)
        
        texts = []
        labels = []
        intent_names = []
        
        for idx, intent_data in enumerate(data['intents']):
            intent_name = intent_data['intent']
            self.intent_to_idx[intent_name] = idx
            self.idx_to_intent[idx] = intent_name
            intent_names.append(intent_name)
            
            # Expand slot templates with dummy values
            for example in intent_data['examples']:
                expanded = self._expand_slots(example)
                texts.extend(expanded)
                labels.extend([idx] * len(expanded))
        
        # Shuffle
        combined = list(zip(texts, labels))
        random.shuffle(combined)
        texts, labels = zip(*combined)
        
        return list(texts), list(labels), intent_names
    
    def _expand_slots(self, template: str, num_variations: int = 3) -> List[str]:
        """
        Replace slot placeholders with realistic dummy values
        to increase training data diversity.
        """
        slot_values = {
            'app_name': ['chrome', 'spotify', 'vscode', 'word', 'calculator', 
                        'terminal', 'settings', 'notepad', 'slack', 'discord'],
            'contact_name': ['john', 'sarah', 'mom', 'dad', 'boss', 'alice',
                           'team', 'support', 'doctor'],
            'message_body': ['hello there', 'running late', 'meeting at 3', 
                           'call me back', 'urgent update needed', 'thanks'],
            'query': ['python tutorial', 'weather today', 'nearest restaurant',
                     'stock price', 'news headlines'],
            'task': ['buy groceries', 'call dentist', 'submit report',
                    'take medicine', 'water plants'],
            'time': ['3pm', 'tomorrow morning', 'in 30 minutes', '5 oclock',
                    'noon', 'evening'],
            'duration': ['10 minutes', '1 hour', '30 seconds', '2 days'],
            'location': ['new york', 'london', 'tokyo', 'paris'],
            'setting_type': ['volume', 'brightness', 'wifi', 'bluetooth'],
            'value': ['high', 'low', '50 percent', 'maximum', 'minimum', 'on', 'off']
        }
        
        variations = [template]
        
        # Find slots in template
        slots = re.findall(r'\{([^}]+)\}', template)
        
        if not slots:
            return variations
        
        # Generate variations
        for _ in range(num_variations):
            text = template
            for slot in slots:
                if slot in slot_values:
                    value = random.choice(slot_values[slot])
                    text = text.replace(f'{{{slot}}}', value, 1)
            variations.append(text)
        
        return list(set(variations))  # Remove duplicates
    
    def get_intent_name(self, idx: int) -> str:
        return self.idx_to_intent.get(idx, "unknown")
    
    def get_intent_idx(self, name: str) -> int:
        return self.intent_to_idx.get(name, -1)