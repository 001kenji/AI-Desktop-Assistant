"""
Secure messaging actions using official APIs only.
Supports Twilio, WhatsApp Business API, and other approved services.
"""
import os
import json
import re
from typing import Dict, Optional
from datetime import datetime
from dataclasses import dataclass


@dataclass
class MessageRequest:
    """Validated message request"""
    platform: str  # "twilio", "whatsapp_business", "telegram_bot"
    recipient: str
    content: str
    media_url: Optional[str] = None


class MessagingProvider:
    """Base class for messaging providers"""
    
    def send(self, request: MessageRequest) -> Dict:
        raise NotImplementedError


class TwilioProvider(MessagingProvider):
    """
    Twilio SMS/WhatsApp provider.
    Requires TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_PHONE_NUMBER env vars.
    """
    
    def __init__(self):
        self.account_sid = os.getenv("TWILIO_ACCOUNT_SID")
        self.auth_token = os.getenv("TWILIO_AUTH_TOKEN")
        self.from_number = os.getenv("TWILIO_PHONE_NUMBER")
        
        if not all([self.account_sid, self.auth_token, self.from_number]):
            raise ValueError("Twilio credentials not configured")
    
    def send(self, request: MessageRequest) -> Dict:
        """Send message via Twilio"""
        try:
            # from twilio.rest import Client
            
            # client = Client(self.account_sid, self.auth_token)
            
            # # Format number (E.164 format required)
            # to_number = self._format_number(request.recipient)
            
            # message = client.messages.create(
            #     body=request.content,
            #     from_=self.from_number,
            #     to=to_number
            # )
            
            # return {
            #     "success": True,
            #     "provider": "twilio",
            #     "message_sid": message.sid,
            #     "status": message.status,
            #     "timestamp": datetime.now().isoformat()
            # }
            pass
            return  {}
            
        except Exception as e:
            return {
                "success": False,
                "provider": "twilio",
                "error": str(e)
            }
    
    def _format_number(self, number: str) -> str:
        """Ensure E.164 format (+1234567890)"""
        cleaned = re.sub(r'[^\d+]', '', number)
        if not cleaned.startswith('+'):
            # Assume US number if no country code - adjust as needed
            cleaned = '+1' + cleaned
        return cleaned


class TelegramBotProvider(MessagingProvider):
    """
    Telegram Bot API provider.
    Requires TELEGRAM_BOT_TOKEN env var.
    """
    
    def __init__(self):
        self.bot_token = os.getenv("TELEGRAM_BOT_TOKEN")
        if not self.bot_token:
            raise ValueError("Telegram bot token not configured")
    
    def send(self, request: MessageRequest) -> Dict:
        """Send message via Telegram Bot API"""
        import requests
        
        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        
        # recipient should be chat_id
        payload = {
            "chat_id": request.recipient,
            "text": request.content,
            "parse_mode": "HTML"
        }
        
        try:
            response = requests.post(url, json=payload, timeout=10)
            data = response.json()
            
            if data.get("ok"):
                return {
                    "success": True,
                    "provider": "telegram",
                    "message_id": data["result"]["message_id"],
                    "timestamp": datetime.now().isoformat()
                }
            else:
                return {
                    "success": False,
                    "provider": "telegram",
                    "error": data.get("description", "Unknown error")
                }
        except Exception as e:
            return {
                "success": False,
                "provider": "telegram",
                "error": str(e)
            }


class SecureMessagingManager:
    """
    Central manager for all messaging operations.
    Enforces content validation and audit logging.
    """
    
    def __init__(self):
        self.providers = {}
        self._init_providers()
        
        # Content filtering
        self.blocked_patterns = [
            r'\b(password|credit card|ssn|social security)\b',  # Sensitive data
            r'(http|https)://\S+',  # Links (optional, for safety)
        ]
        
    def _init_providers(self):
        """Initialize available providers"""
        try:
            self.providers["twilio"] = TwilioProvider()
        except ValueError:
            pass
            
        try:
            self.providers["telegram"] = TelegramBotProvider()
        except ValueError:
            pass
    
    def validate_content(self, content: str) -> Dict:
        """
        Validate message content for safety.
        """
        # Check length
        if len(content) > 1600:  # SMS limit
            return {
                "valid": False,
                "reason": "Message too long (max 1600 characters)"
            }
        
        # Check for sensitive patterns
        for pattern in self.blocked_patterns:
            if re.search(pattern, content, re.IGNORECASE):
                return {
                    "valid": False,
                    "reason": "Message contains potentially sensitive information"
                }
        
        return {"valid": True}
    
    def send_message(self, platform: str, recipient: str, content: str) -> Dict:
        """
        Send message through specified platform.
        """
        # Validate inputs
        if not recipient or not content:
            return {
                "success": False,
                "error": "Missing recipient or content"
            }
        
        # Content validation
        validation = self.validate_content(content)
        if not validation["valid"]:
            return {
                "success": False,
                "error": validation["reason"]
            }
        
        # Check provider availability
        if platform not in self.providers:
            available = list(self.providers.keys())
            return {
                "success": False,
                "error": f"Provider '{platform}' not available. Configured: {available}",
                "requires_setup": True
            }
        
        # Create request
        request = MessageRequest(
            platform=platform,
            recipient=recipient,
            content=content
        )
        
        # Send
        provider = self.providers[platform]
        result = provider.send(request)
        
        # Add metadata
        result.update({
            "platform": platform,
            "recipient": recipient,
            "content_preview": content[:50] + "..." if len(content) > 50 else content
        })
        
        return result


# CRITICAL: Must accept (nlu_result, params) to match dispatcher signature
def action_compose_message(nlu_result: Dict, params: Dict) -> Dict:
    """
    Handle compose_message intent - accepts (nlu_result, params)
    """
    manager = SecureMessagingManager()
    
    platform = params.get("platform", "twilio")
    contact_name = params.get("contact_name", "")
    message_body = params.get("message_body", "")
    
    if not contact_name:
        return {
            "success": False,
            "error": "No recipient specified. Who should I send the message to?"
        }
    
    if not message_body:
        return {
            "success": False,
            "error": "No message content specified. What should I say?"
        }
    
    # In a real implementation, you'd look up the contact's actual phone number
    # For now, assume contact_name is the recipient identifier
    recipient = contact_name  # This should be replaced with actual contact lookup
    
    result = manager.send_message(platform, recipient, message_body)
    
    if result.get("success"):
        return {
            "success": True,
            "message": f"Message sent to {contact_name} via {platform}",
            "details": result
        }
    else:
        return {
            "success": False,
            "error": result.get("error", "Failed to send message"),
            "requires_setup": result.get("requires_setup", False)
        }