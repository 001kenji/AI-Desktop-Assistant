#!/usr/bin/env python3
"""
AI Assistant - Main Entry Point
A secure, extensible desktop AI assistant with natural language understanding.
"""
import os
import sys
import json
import argparse
from pathlib import Path
from typing import Optional, Dict, Any

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from models.nlu_model import NLUPipeline
from core.intent_dispatcher import IntentDispatcher
from core.security_layer import SecurityManager
from config.settings import MODELS_DIR


class AIAssistant:
    """
    Main assistant class coordinating NLU and action execution.
    """
    
    def __init__(self, model_path: Optional[str] = None):
        self.nlu = None
        self.dispatcher = IntentDispatcher()
        self.security = SecurityManager()
        self.conversation_history = []
        self.pending_confirmations: Dict[str, Any] = {}  # Store pending actions
        
        # Load or initialize model
        if model_path is None:
            model_path = str(MODELS_DIR / "nlu_pipeline")
        
        if Path(model_path).exists():
            print("🧠 Loading NLU model...")
            self.nlu = NLUPipeline(model_path)
            print("✅ Model loaded successfully")
        else:
            print("⚠️  No trained model found. Please run training first:")
            print("   python -m models.train_nlu")
            self.nlu = None
    
    def process(self, user_input: str) -> dict:
        """
        Process user input through the complete pipeline.
        """
        if not self.nlu:
            return {
                "success": False,
                "message": "Model not loaded. Cannot process input."
            }
        
        # Add to history
        self.conversation_history.append({"role": "user", "content": user_input})
        
        # Step 1: NLU
        nlu_result = self.nlu.predict_intent(user_input)
        
        print(f"\n🎯 Intent: {nlu_result['intent']} ({nlu_result['confidence']:.2%})")
        
        # Step 2: Dispatch to action (pass nlu_result dict and raw text)
        result = self.dispatcher.dispatch(nlu_result, user_input)
        
        # Step 3: Handle response
        if result.get('status') == 'needs_confirmation':
            # Store the pending action for later execution
            action_id = result.get('action_id')
            
            # Ensure action_id exists and is a string
            if action_id is None:
                return {
                    "success": False,
                    "message": "Error: Action ID missing from confirmation request."
                }
            
            # Convert to string to ensure type safety
            action_id = str(action_id)
            
            self.pending_confirmations[action_id] = {
                'nlu_result': nlu_result,
                'user_input': user_input,
                'action_type': result.get('action_type'),
                'description': result.get('description')
            }
            
            # Security confirmation required
            print(f"\n⚠️  CONFIRMATION REQUIRED")
            print(f"Action: {result['description']}")
            print(f"Risk Level: {result['risk_level']}")
            
            # In interactive mode, ask user
            response = input("Approve? (yes/no): ").strip().lower()
            approved = response in ['yes', 'y', 'sure', 'ok']
            
            # Execute or cancel based on user response
            if approved:
                result = self._execute_pending_action(action_id, approved)
            else:
                # Clean up pending action
                del self.pending_confirmations[action_id]
                result = {
                    "success": False,
                    "message": "Action cancelled by user."
                }
        
        # Format response
        response_text = result.get('message', 'Task completed.')
        
        # Add to history
        self.conversation_history.append({"role": "assistant", "content": response_text})
        
        return {
            "success": result.get('success', True),
            "response": response_text,
            "details": result
        }
    
    def _execute_pending_action(self, action_id: str, approved: bool) -> dict:
        """
        Execute a pending action after user confirmation.
        """
        if action_id not in self.pending_confirmations:
            return {
                "success": False,
                "message": "Action expired or not found."
            }
        
        pending = self.pending_confirmations[action_id]
        
        # Create action request for security logging
        from core.security_layer import ActionRequest
        from datetime import datetime
        
        request = ActionRequest(
            action_type=pending['action_type'],
            action_id=action_id,
            parameters=pending['nlu_result'],  # Simplified
            intent=pending['nlu_result']['intent'],
            confidence=pending['nlu_result']['confidence'],
            timestamp=datetime.now(),
            risk_level="high"  # Was pending, so it was high/medium risk
        )
        
        # Record the confirmation
        self.security.confirm_action(request, approved)
        
        # Remove from pending
        del self.pending_confirmations[action_id]
        
        if approved:
            print("Action approved and executed.")
            # Re-run the dispatch to actually execute
            return self.dispatcher.dispatch(pending['nlu_result'], pending['user_input'])
        else:
            return {
                "success": False,
                "message": "Action cancelled."
            }
    
    def interactive_mode(self):
        """Run in interactive CLI mode"""
        print("\n" + "="*50)
        print("🤖 AI Assistant Ready")
        print("="*50)
        print("Type 'exit', 'quit', or 'bye' to exit")
        print("Type 'help' to see capabilities")
        print("-"*50 + "\n")
        
        while True:
            try:
                user_input = input("You: ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() in ['exit', 'quit', 'bye', 'goodbye']:
                    farewell = self.process("goodbye")
                    print(f"\nAssistant: {farewell['response']}")
                    break
                
                result = self.process(user_input)
                print(f"\nAssistant: {result['response']}")
                
                # Show additional details if available
                if not result['success'] and 'error' in result.get('details', {}):
                    print(f"   [Error: {result['details']['error']}]")
                
                print()
                
            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")
                import traceback
                traceback.print_exc()
    
    def single_command(self, command: str):
        """Execute single command and exit"""
        result = self.process(command)
        print(result['response'])
        return result['success']


def setup_environment():
    """Create necessary directories and files"""
    dirs = ['data', 'logs', 'models/saved']
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
    
    # Create .env template if not exists
    env_file = Path('.env')
    if not env_file.exists():
        env_content = """# AI Assistant Configuration
# Copy this to .env and fill in your values

# Twilio (for SMS/WhatsApp)
TWILIO_ACCOUNT_SID=your_account_sid_here
TWILIO_AUTH_TOKEN=your_auth_token_here
TWILIO_PHONE_NUMBER=your_twilio_number_here

# Telegram Bot
TELEGRAM_BOT_TOKEN=your_bot_token_here

# Weather API
OPENWEATHER_API_KEY=your_openweather_key_here
"""
        with open(env_file, 'w') as f:
            f.write(env_content)
        print("Created .env template file. Please configure your API keys.")


def main():
    parser = argparse.ArgumentParser(description='AI Desktop Assistant')
    parser.add_argument('--train', action='store_true', help='Train the NLU model')
    parser.add_argument('--command', '-c', type=str, help='Execute single command')
    parser.add_argument('--setup', action='store_true', help='Setup environment')
    args = parser.parse_args()
    
    if args.setup:
        setup_environment()
        return
    
    if args.train:
        print("Starting training...")
        from models.train_nlu import main as train_main
        train_main()
        return
    
    # Initialize assistant
    assistant = AIAssistant()
    
    if args.command:
        success = assistant.single_command(args.command)
        sys.exit(0 if success else 1)
    else:
        assistant.interactive_mode()


if __name__ == "__main__":
    main()