"""
Intent Dispatcher - Maps classified intents to action handlers.
Includes entity extraction and parameter mapping.
"""
import re
import json
from typing import Dict, Callable, Any, Optional
from dataclasses import dataclass

from config.settings import INTENT_ACTION_MAP
from core.security_layer import SecurityManager, SecureActionWrapper, ActionRequest, PermissionStatus
from datetime import datetime


@dataclass
class ParsedCommand:
    """Structured command after entity extraction"""
    intent: str
    confidence: float
    action_type: str
    parameters: Dict[str, Any]
    raw_text: str


class EntityExtractor:
    """Extract entities (slots) from text using patterns and context"""
    
    def __init__(self):
        self.patterns = {
            'app_name': [
                r'(?:open|launch|start|close|quit)\s+([a-zA-Z0-9\s]+?)(?:\s+(?:please|now|for me))?$',
                r'(?:app|application)\s+(?:called\s+)?([a-zA-Z0-9\s]+)'
            ],
            'contact_name': [
                r'(?:to|for)\s+([a-zA-Z\s]+?)(?:\s+(?:saying|that|about|regarding))',
                r'(?:message|text)\s+([a-zA-Z\s]+?)(?:\s+(?:and|saying|that))'
            ],
            'message_body': [
                r'(?:saying|that|message|text)\s+(.+?)(?:\s+(?:via|using|on)\s|$)',
                r'(?:say|tell them)\s+(.+?)(?:\s+(?:via|using|on)\s|$)'
            ],
            'setting_type': [
                r'(volume|brightness|wifi|bluetooth|dark mode|night light)',
                r'turn\s+(?:up|down|on|off)\s+(?:the\s+)?(\w+)'
            ],
            'value': [
                r'(\d+)\s*(?:percent|%|)',
                r'(high|low|medium|max|maximum|min|minimum|on|off|up|down)'
            ],
            'query': [
                r'(?:search for|google|look up|find)\s+(.+?)(?:\s+(?:on|in)\s|$)',
                r'(?:what is|who is|how to)\s+(.+?)(?:\s+in\s|$)'
            ],
            'task': [
                r'remind\s+(?:me\s+)?to\s+(.+?)(?:\s+(?:at|in|by)\s|$)',
                r'reminder\s+(?:for\s+)?(.+?)(?:\s+(?:at|in|by)\s|$)'
            ],
            'time': [
                r'(?:at|for)\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)',
                r'(?:in)\s+(\d+\s*(?:minutes?|hours?|days?))',
                r'(tomorrow|today|tonight|morning|afternoon|evening)'
            ],
            'platform': [
                r'(?:via|using|on|through)\s+(\w+)',
                r'(whatsapp|telegram|sms|text|email)'
            ]
        }
        
        # Context-based defaults
        self.defaults = {
            'open_app': {'app_name': None},
            'close_app': {'app_name': None},
            'system_control': {'setting_type': 'volume', 'value': 'medium'},
            'compose_message': {'platform': 'default', 'contact_name': None, 'message_body': None},
            'search_web': {'query': None},
            'set_reminder': {'task': None, 'time': None}
        }
    
    def extract(self, text: str, intent: str) -> Dict[str, Any]:
        """
        Extract entities based on intent type.
        """
        params = {}
        
        # Get default parameters for this intent
        if intent in self.defaults:
            params.update(self.defaults[intent])
        
        # Apply pattern matching based on intent
        extractors = {
            'open_app': ['app_name'],
            'close_app': ['app_name'],
            'system_control': ['setting_type', 'value'],
            'compose_message': ['contact_name', 'message_body', 'platform'],
            'search_web': ['query'],
            'set_reminder': ['task', 'time'],
            'query_time': [],
            'query_weather': [],
            'greeting': [],
            'goodbye': [],
            'help': []
        }
        
        slots_to_extract = extractors.get(intent, [])
        
        for slot in slots_to_extract:
            if slot in self.patterns:
                for pattern in self.patterns[slot]:
                    match = re.search(pattern, text, re.IGNORECASE)
                    if match:
                        value = match.group(1).strip()
                        # Clean up extracted value
                        value = self._clean_value(value, slot)
                        if value:
                            params[slot] = value
                            break
        
        # Post-processing
        params = self._post_process(params, intent, text)
        
        return params
    
    def _clean_value(self, value: str, slot_type: str) -> str:
        """Clean extracted values"""
        value = value.strip().lower()
        
        if slot_type == 'app_name':
            # Normalize app names
            app_mapping = {
                'chrome': 'chrome', 'google chrome': 'chrome',
                'vscode': 'vscode', 'visual studio code': 'vscode', 'code': 'vscode',
                'spotify': 'spotify',
                'terminal': 'terminal', 'iterm': 'terminal', 'command line': 'terminal',
                'calculator': 'calculator', 'calc': 'calculator',
                'settings': 'settings', 'preferences': 'settings', 'system preferences': 'settings',
                'slack': 'slack',
                'discord': 'discord',
                'notepad': 'notepad', 'textedit': 'notepad', 'notes': 'notepad'
            }
            return app_mapping.get(value, value)
        
        elif slot_type == 'platform':
            platform_mapping = {
                'whatsapp': 'twilio',  # Map to provider name
                'sms': 'twilio',
                'text': 'twilio',
                'telegram': 'telegram',
                'email': 'email'
            }
            return platform_mapping.get(value, value)
        
        return value
    
    def _post_process(self, params: Dict, intent: str, text: str) -> Dict:
        """Additional context-aware processing"""
        # Infer platform from context if not specified
        if intent == 'compose_message' and params.get('platform') == 'default':
            if 'whatsapp' in text.lower():
                params['platform'] = 'twilio'
            elif 'telegram' in text.lower():
                params['platform'] = 'telegram'
            else:
                params['platform'] = 'twilio'  # Default fallback
        
        # Normalize system control values
        if intent == 'system_control':
            if 'volume' in text.lower() or 'sound' in text.lower():
                params['setting_type'] = 'volume'
            elif 'brightness' in text.lower() or 'screen' in text.lower():
                params['setting_type'] = 'brightness'
            
            # Extract numeric values
            if 'percent' in text.lower() or '%' in text:
                match = re.search(r'(\d+)', text)
                if match:
                    params['value'] = match.group(1)
            elif any(word in text.lower() for word in ['up', 'higher', 'louder', 'brighter']):
                params['value'] = 'high'
            elif any(word in text.lower() for word in ['down', 'lower', 'quieter', 'dimmer']):
                params['value'] = 'low'
            elif 'mute' in text.lower() or 'silent' in text.lower():
                params['setting_type'] = 'mute'
        
        return params


class IntentDispatcher:
    """
    Central dispatcher that routes intents to actions with security checks.
    """
    
    def __init__(self):
        self.security = SecurityManager()
        self.action_wrapper = SecureActionWrapper(self.security)
        self.entity_extractor = EntityExtractor()
        self.handlers = {}
        self._register_handlers()
    
    def _register_handlers(self):
        """Import and register all action handlers"""
        from core.action_handlers.system_actions import action_system_control
        from core.action_handlers.app_actions import action_open_application, action_close_application
        from core.action_handlers.info_actions import action_query_time, action_query_weather, action_search_web
        from core.action_handlers.utility_actions import action_set_reminder, action_greeting, action_goodbye, action_help, action_fallback
        
        # # Note: messaging_actions may not exist, handle gracefully
        # try:
        #     from core.action_handlers.messaging_actions import action_compose_message
        # except ImportError:
        #     # Create a fallback if messaging is not configured
        #     def action_compose_message(params: Dict) -> Dict:
        #         return {
        #             "success": False,
        #             "message": "Messaging not configured. Please set up API keys.",
        #             "requires_setup": True
        #         }
        
        # Helper to create handler that accepts (nlu_result, params) for direct use
        # These bypass security wrapper for simple, safe actions
        def make_handler(simple_handler):
            """Convert simple handler(params) to handler(nlu_result, params)"""
            def handler(nlu_result, params):
                return simple_handler(params)
            return handler
        
        # Register handlers
        # Complex actions that need security go through action_wrapper
        # Simple actions use make_handler to adapt their signature
        
        self.handlers = {
            'action_system_control': self.action_wrapper.wrap(action_system_control, 'action_system_control'),
            'action_open_application': self.action_wrapper.wrap(action_open_application, 'action_open_application'),
            'action_close_application': self.action_wrapper.wrap(action_close_application, 'action_close_application'),
            # 'action_compose_message': self.action_wrapper.wrap(action_compose_message, 'action_compose_message'),
            
            # Simple actions - adapt signature to (nlu_result, params)
            'action_query_time': make_handler(action_query_time),
            'action_query_weather': make_handler(action_query_weather),
            'action_search_web': make_handler(action_search_web),
            'action_set_reminder': self.action_wrapper.wrap(action_set_reminder, 'action_set_reminder'),
            'action_greeting': make_handler(action_greeting),
            'action_goodbye': make_handler(action_goodbye),
            'action_help': make_handler(action_help),
            'action_fallback': make_handler(action_fallback)
        }
    
    def dispatch(self, nlu_result: Dict, raw_text: str) -> Dict:
        """
        Main dispatch method.
        
        Args:
            nlu_result: Output from NLU model (intent, confidence, etc.)
            raw_text: Original user input
        
        Returns:
            Action result or confirmation request
        """
        intent = nlu_result['intent']
        confidence = nlu_result['confidence']
        
        # Map intent to action
        action_type = INTENT_ACTION_MAP.get(intent, 'action_fallback')
        
        # Extract entities
        params = self.entity_extractor.extract(raw_text, intent)
        
        # Create parsed command
        command = ParsedCommand(
            intent=intent,
            confidence=confidence,
            action_type=action_type,
            parameters=params,
            raw_text=raw_text
        )
        
        # Get handler
        handler = self.handlers.get(action_type, self.handlers['action_fallback'])
        
        # Execute (handler now consistently accepts (nlu_result, params))
        result = handler(nlu_result, params)
        
        # Add command context to result
        result['command'] = {
            'intent': intent,
            'action_type': action_type,
            'parameters': params,
            'confidence': confidence
        }
        
        return result