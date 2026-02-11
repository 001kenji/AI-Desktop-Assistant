"""
Training script for the Intent Classification model.
Includes data splitting, training loop, validation, and checkpointing.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import json
import os
from tqdm import tqdm
import matplotlib.pyplot as plt

from models.nlu_model import IntentClassifier, NLUPipeline
from utils.text_processing import DatasetLoader, Tokenizer
from config.settings import MODEL, MODELS_DIR


class IntentDataset(Dataset):
    """PyTorch Dataset for intent classification"""
    
    def __init__(self, texts: list, labels: list, tokenizer: Tokenizer):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        # Encode text
        encoded = self.tokenizer.encode(text)
        
        # Calculate actual length (for masking)
        length = len([t for t in encoded if t != 0])
        
        return {
            'input_ids': torch.tensor(encoded, dtype=torch.long),
            'length': torch.tensor(length, dtype=torch.long),
            'label': torch.tensor(label, dtype=torch.long)
        }


def collate_fn(batch):
    """Custom collate function for DataLoader"""
    input_ids = torch.stack([item['input_ids'] for item in batch])
    lengths = torch.stack([item['length'] for item in batch])
    labels = torch.stack([item['label'] for item in batch])
    
    return {
        'input_ids': input_ids,
        'lengths': lengths,
        'labels': labels
    }


class EarlyStopping:
    """Early stopping to prevent overfitting"""
    
    def __init__(self, patience: int = 5, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        
    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0


def train_epoch(model, dataloader, optimizer, criterion, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch in tqdm(dataloader, desc="Training"):
        input_ids = batch['input_ids'].to(device)
        lengths = batch['lengths'].to(device)
        labels = batch['labels'].to(device)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(input_ids, lengths)
        logits = outputs['logits']
        
        # Calculate loss
        loss = criterion(logits, labels)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        # Update weights
        optimizer.step()
        
        # Statistics
        total_loss += loss.item()
        _, predicted = torch.max(logits, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100 * correct / total
    
    return avg_loss, accuracy


def validate(model, dataloader, criterion, device):
    """Validate the model"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validation"):
            input_ids = batch['input_ids'].to(device)
            lengths = batch['lengths'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids, lengths)
            logits = outputs['logits']
            
            loss = criterion(logits, labels)
            total_loss += loss.item()
            
            _, predicted = torch.max(logits, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100 * correct / total
    
    return avg_loss, accuracy, all_preds, all_labels


def plot_training_history(history, save_path):
    """Plot training curves"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss plot
    ax1.plot(history['train_loss'], label='Train Loss')
    ax1.plot(history['val_loss'], label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Accuracy plot
    ax2.plot(history['train_acc'], label='Train Acc')
    ax2.plot(history['val_acc'], label='Val Acc')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def main():
    """Main training function"""
    print("🚀 Starting NLU Model Training")
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    print("\n📊 Loading dataset...")
    loader = DatasetLoader("data/intents.json")
    texts, labels, intent_names = loader.load()
    
    print(f"Total samples: {len(texts)}")
    print(f"Intents: {intent_names}")
    
    # Split data
    train_texts, temp_texts, train_labels, temp_labels = train_test_split(
        texts, labels, test_size=0.3, random_state=42, stratify=labels
    )
    val_texts, test_texts, val_labels, test_labels = train_test_split(
        temp_texts, temp_labels, test_size=0.5, random_state=42, stratify=temp_labels
    )
    
    print(f"Train: {len(train_texts)}, Val: {len(val_texts)}, Test: {len(test_texts)}")
    
    # Build tokenizer
    print("\n🔤 Building tokenizer...")
    tokenizer = Tokenizer(max_vocab_size=MODEL.MAX_VOCAB_SIZE, max_length=MODEL.MAX_SEQ_LENGTH)
    tokenizer.build_vocab(train_texts)
    
    # Create datasets
    train_dataset = IntentDataset(train_texts, train_labels, tokenizer)
    val_dataset = IntentDataset(val_texts, val_labels, tokenizer)
    test_dataset = IntentDataset(test_texts, test_labels, tokenizer)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=MODEL.BATCH_SIZE, 
        shuffle=True,
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=MODEL.BATCH_SIZE,
        collate_fn=collate_fn
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=MODEL.BATCH_SIZE,
        collate_fn=collate_fn
    )
    
    # Initialize model
    print("\n🧠 Initializing model...")
    num_classes = len(intent_names)
    model = IntentClassifier(
        vocab_size=len(tokenizer.word_to_idx),
        embedding_dim=MODEL.EMBEDDING_DIM,
        hidden_dim=MODEL.HIDDEN_DIM,
        num_classes=num_classes,
        num_layers=MODEL.NUM_LAYERS,
        dropout=MODEL.DROPOUT,
        max_length=MODEL.MAX_SEQ_LENGTH
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=MODEL.LEARNING_RATE, weight_decay=0.01)
    
    # Learning rate scheduler
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2
    )
    
    # Early stopping
    early_stopping = EarlyStopping(patience=MODEL.EARLY_STOPPING_PATIENCE)
    
    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    best_val_loss = float('inf')
    
    # Training loop
    print("\n🏋️ Starting training...")
    for epoch in range(MODEL.EPOCHS):
        print(f"\nEpoch {epoch+1}/{MODEL.EPOCHS}")
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        
        # Validate
        val_loss, val_acc, _, _ = validate(model, val_loader, criterion, device)
        
        # Update scheduler
        scheduler.step(val_loss)
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), f"{MODELS_DIR}/best_model.pt")
            print("✅ Saved best model")
        
        # Early stopping check
        early_stopping(val_loss)
        if early_stopping.early_stop:
            print("🛑 Early stopping triggered")
            break
    
    # Plot history
    plot_training_history(history, f"{MODELS_DIR}/training_history.png")
    
    # Final evaluation on test set
    print("\n🧪 Final evaluation on test set...")
    model.load_state_dict(torch.load(f"{MODELS_DIR}/best_model.pt"))
    test_loss, test_acc, preds, labels = validate(model, test_loader, criterion, device)
    
    print(f"\nTest Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")
    print("\nClassification Report:")
    print(classification_report(labels, preds, target_names=intent_names))
    
    # Save complete pipeline
    print("\n💾 Saving complete pipeline...")
    pipeline = NLUPipeline()
    pipeline.tokenizer = tokenizer
    pipeline.model = model
    pipeline.intent_names = intent_names
    pipeline.device = device
    
    save_path = f"{MODELS_DIR}/nlu_pipeline"
    pipeline.save(save_path)
    
    print(f"\n✅ Training complete! Model saved to {save_path}")
    print(f"📈 Training plot saved to {MODELS_DIR}/training_history.png")
    
    # Test some examples
    print("\n🎯 Testing predictions:")
    test_examples = [
        "Open Chrome",
        "Send a message to John",
        "What's the weather like",
        "Set a reminder for 3pm",
        "Hello there"
    ]
    
    for text in test_examples:
        result = pipeline.predict_intent(text)
        print(f"\nInput: '{text}'")
        print(f"  Intent: {result['intent']} (confidence: {result['confidence']:.2%})")


if __name__ == "__main__":
    main()