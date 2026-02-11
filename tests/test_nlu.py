"""
Unit tests for the NLU pipeline and intent dispatcher.
"""
import unittest
import torch
import json
import tempfile
import shutil
from pathlib import Path

from models.nlu_model import IntentClassifier, NLUPipeline
from utils.text_processing import Tokenizer, DatasetLoader
from core.intent_dispatcher import IntentDispatcher, EntityExtractor


class TestTokenizer(unittest.TestCase):
    """Test text tokenization and encoding."""
    
    def setUp(self):
        self.tokenizer = Tokenizer(max_vocab_size=100, max_length=20)
        self.sample_texts = [
            "open chrome",
            "launch vscode",
            "set volume to high"
        ]
        self.tokenizer.build_vocab(self.sample_texts)
    
    def test_tokenize(self):
        """Test basic tokenization."""
        tokens = self.tokenizer.tokenize("Open Chrome")
        self.assertEqual(tokens, ["open", "chrome"])
    
    def test_encode_decode(self):
        """Test encoding and decoding roundtrip."""
        text = "launch vscode"
        encoded = self.tokenizer.encode(text)
        self.assertEqual(len(encoded), 20)  # max_length
        self.assertEqual(encoded[0], self.tokenizer.word_to_idx["launch"])
        
        decoded = self.tokenizer.decode(encoded)
        self.assertEqual(decoded, "launch vscode")
    
    def test_save_load(self):
        """Test tokenizer persistence."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "tokenizer.json"
            self.tokenizer.save(str(path))
            
            new_tokenizer = Tokenizer()
            new_tokenizer.load(str(path))
            
            self.assertEqual(
                self.tokenizer.word_to_idx,
                new_tokenizer.word_to_idx
            )


class TestIntentClassifier(unittest.TestCase):
    """Test the PyTorch intent classification model."""
    
    def setUp(self):
        self.vocab_size = 50
        self.num_classes = 3
        self.model = IntentClassifier(
            vocab_size=self.vocab_size,
            embedding_dim=32,
            hidden_dim=64,
            num_classes=self.num_classes,
            num_layers=1,
            dropout=0.1,
            max_length=20
        )
    
    def test_forward_pass(self):
        """Test model forward pass."""
        batch_size = 4
        seq_len = 10
        
        x = torch.randint(0, self.vocab_size, (batch_size, seq_len))
        outputs = self.model(x)
        
        self.assertIn('logits', outputs)
        self.assertIn('probs', outputs)
        self.assertEqual(outputs['logits'].shape, (batch_size, self.num_classes))
        self.assertEqual(outputs['probs'].shape, (batch_size, self.num_classes))
        
        # Check probabilities sum to 1
        probs_sum = outputs['probs'].sum(dim=1)
        self.assertTrue(torch.allclose(probs_sum, torch.ones(batch_size), atol=1e-6))
    
    def test_predict(self):
        """Test single prediction."""
        x = torch.randint(0, self.vocab_size, (10,))
        pred_idx, confidence = self.model.predict(x)
        
        self.assertIsInstance(pred_idx, int)
        self.assertIsInstance(confidence, float)
        self.assertGreaterEqual(confidence, 0.0)
        self.assertLessEqual(confidence, 1.0)


class TestNLUPipeline(unittest.TestCase):
    """Test complete NLU pipeline."""
    
    def setUp(self):
        self.pipeline = NLUPipeline()
        
        # Create minimal test data
        self.texts = [
            "hello there", "hi", "good morning",
            "open chrome", "launch app",
            "send message", "text john"
        ]
        self.labels = [0, 0, 0, 1, 1, 2, 2]
        self.intent_names = ["greeting", "open_app", "compose_message"]
        
        from config.settings import ModelConfig
        config = ModelConfig()
        config.MAX_VOCAB_SIZE = 50
        config.MAX_SEQ_LENGTH = 10
        config.EMBEDDING_DIM = 16
        config.HIDDEN_DIM = 32
        config.NUM_LAYERS = 1
        config.DROPOUT = 0.1
        
        self.pipeline.build(self.texts, self.labels, self.intent_names, config)
    
    def test_predict_intent(self):
        """Test intent prediction."""
        result = self.pipeline.predict_intent("open chrome")
        
        self.assertIn('intent', result)
        self.assertIn('confidence', result)
        self.assertIn('all_probs', result)
        self.assertIn('attention', result)
        
        self.assertIsInstance(result['confidence'], float)
        self.assertEqual(len(result['all_probs']), 3)
    
    def test_save_load(self):
        """Test pipeline persistence."""
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "pipeline"
            self.pipeline.save(str(save_path))
            
            # Load in new pipeline
            new_pipeline = NLUPipeline(str(save_path))
            
            # Test prediction
            result1 = self.pipeline.predict_intent("hello")
            result2 = new_pipeline.predict_intent("hello")
            
            self.assertEqual(result1['intent'], result2['intent'])


class TestEntityExtractor(unittest.TestCase):
    """Test entity extraction from text."""
    
    def setUp(self):
        self.extractor = EntityExtractor()
    
    def test_extract_app_name(self):
        """Test app name extraction."""
        params = self.extractor.extract("Open Chrome", "open_app")
        self.assertEqual(params.get('app_name'), 'chrome')
    
    def test_extract_contact(self):
        """Test contact name extraction."""
        params = self.extractor.extract("Send message to John saying hello", "compose_message")
        self.assertEqual(params.get('contact_name'), 'john')
        self.assertEqual(params.get('message_body'), 'hello')


class TestIntentDispatcher(unittest.TestCase):
    """Test intent dispatching to handlers."""
    
    def setUp(self):
        self.dispatcher = IntentDispatcher()
    
    def test_dispatch_greeting(self):
        """Test dispatching greeting intent."""
        nlu_result = {
            'intent': 'greeting',
            'confidence': 0.95,
            'all_probs': {'greeting': 0.95},
            'attention': []
        }
        
        result = self.dispatcher.dispatch(nlu_result, "Hello there")
        
        self.assertIn('success', result)
        self.assertIn('message', result)
        self.assertTrue(result['success'])
    
    def test_dispatch_unknown_intent(self):
        """Test dispatching unknown intent falls back gracefully."""
        nlu_result = {
            'intent': 'unknown_intent',
            'confidence': 0.3,
            'all_probs': {},
            'attention': []
        }
        
        result = self.dispatcher.dispatch(nlu_result, "Something random")
        
        # Should not raise, should fallback
        self.assertIn('success', result)
        self.assertIn('message', result)
    
    def test_dispatch_needs_confirmation(self):
        """Test that risky actions require confirmation."""
        nlu_result = {
            'intent': 'compose_message',
            'confidence': 0.9,
            'all_probs': {},
            'attention': []
        }
        
        result = self.dispatcher.dispatch(nlu_result, "Text mom saying hello")
        
        # Should request confirmation due to security
        self.assertEqual(result.get('status'), 'needs_confirmation')
        self.assertIn('action_id', result)


if __name__ == '__main__':
    unittest.main()