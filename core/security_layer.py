"""
Security and permission layer for the AI Assistant.
Handles confirmation prompts, rate limiting, and action validation.
"""
import os
import time
import json
import hashlib
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from config.settings import BASE_DIR
from config.settings import SECURITY, BASE_DIR
from typing import Dict, List, Optional, Union

class PermissionStatus(Enum):
    GRANTED = "granted"
    DENIED = "denied"
    PENDING = "pending"
    RATE_LIMITED = "rate_limited"


@dataclass
class ActionRequest:
    """Represents a request to perform an action"""
    action_type: str
    action_id: str
    parameters: Dict
    intent: str
    confidence: float
    timestamp: datetime
    risk_level: str  # "low", "medium", "high"


class RateLimiter:
    """Rate limiting for sensitive actions like messaging"""
    
    def __init__(self, max_requests: int, window_seconds: int):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.requests = []
        
    def is_allowed(self) -> bool:
        """Check if action is allowed under rate limit"""
        now = datetime.now()
        cutoff = now - timedelta(seconds=self.window_seconds)
        
        # Remove old requests
        self.requests = [t for t in self.requests if t > cutoff]
        
        return len(self.requests) < self.max_requests
    
    def record_request(self):
        """Record a new request"""
        self.requests.append(datetime.now())
        
    def get_status(self) -> Dict:
        """Get current rate limit status"""
        now = datetime.now()
        cutoff = now - timedelta(seconds=self.window_seconds)
        self.requests = [t for t in self.requests if t > cutoff]
        
        return {
            "current": len(self.requests),
            "max": self.max_requests,
            "remaining": self.max_requests - len(self.requests),
            "reset_in": self.window_seconds if self.requests else 0
        }


class AuditLogger:
    """Comprehensive logging for security audit trail"""
    
    def __init__(self, log_dir: Optional[Union[str, Path]] = None):
        # Handle None case
        if log_dir is None:
            log_dir = BASE_DIR / "logs"
        
        # Ensure it's a Path object
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.current_log = self.log_dir / f"audit_{datetime.now().strftime('%Y%m')}.jsonl"
        
    def log_action(self, request: ActionRequest, status: PermissionStatus, 
                   user_response: Optional[str] = None, error: Optional[str] = None):
        """Log an action with full context"""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "action_id": request.action_id,
            "action_type": request.action_type,
            "intent": request.intent,
            "confidence": request.confidence,
            "parameters": self._sanitize_params(request.parameters),
            "risk_level": request.risk_level,
            "status": status.value,
            "user_response": user_response,
            "error": error
        }
        
        with open(self.current_log, 'a') as f:
            f.write(json.dumps(entry) + '\n')
            
    def _sanitize_params(self, params: Dict) -> Dict:
        """Remove sensitive data from logs"""
        sensitive_keys = ['api_key', 'password', 'token', 'secret', 'message_body']
        sanitized = {}
        for k, v in params.items():
            if any(sk in k.lower() for sk in sensitive_keys):
                sanitized[k] = "[REDACTED]"
            else:
                sanitized[k] = v
        return sanitized
    
    def get_recent_actions(self, hours: int = 24) -> List[Dict]:
        """Get recent actions for display or analysis"""
        cutoff = datetime.now() - timedelta(hours=hours)
        actions = []
        
        if not self.current_log.exists():
            return actions
            
        with open(self.current_log, 'r') as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    entry_time = datetime.fromisoformat(entry['timestamp'])
                    if entry_time > cutoff:
                        actions.append(entry)
                except:
                    continue
                    
        return actions

class SecurityManager:
    """
    Central security manager handling permissions, rate limits, and validation.
    """
    
    def __init__(self):
        self.rate_limiters = {
            "compose_message": RateLimiter(
                max_requests=SECURITY.MAX_MESSAGES_PER_HOUR,
                window_seconds=3600  # 1 hour
            )
        }
        self.audit_logger = AuditLogger() if SECURITY.ENABLE_AUDIT_LOG else None
        self.session_grants = {}  # Temporary permission grants
        
    def check_permission(self, request: ActionRequest) -> PermissionStatus:
        """
        Check if action is permitted based on security policies.
        """
        # 1. Check rate limits
        if request.action_type in self.rate_limiters:
            limiter = self.rate_limiters[request.action_type]
            if not limiter.is_allowed():
                self._log(request, PermissionStatus.RATE_LIMITED)
                return PermissionStatus.RATE_LIMITED
        
        # 2. Check if confirmation is required
        if request.action_type in SECURITY.REQUIRES_CONFIRMATION: 
            return PermissionStatus.PENDING
        
        # 3. Check risk level (high confidence required for risky actions)
        if request.risk_level == "high" and request.confidence < 0.8:
            return PermissionStatus.PENDING
            
        # 4. Check whitelist for apps
        if request.action_type == "action_open_application":
            app_name = request.parameters.get("app_name", "").lower()
            if SECURITY.ALLOWED_APPS and app_name not in [a.lower() for a in SECURITY.ALLOWED_APPS]:
                return PermissionStatus.PENDING
        
        return PermissionStatus.GRANTED
    
    
    def confirm_action(self, request: ActionRequest, user_approved: bool) -> PermissionStatus:
        """Record user confirmation"""
        status = PermissionStatus.GRANTED if user_approved else PermissionStatus.DENIED
        
        if user_approved:
            # Record rate limit consumption
            if request.action_type in self.rate_limiters:
                self.rate_limiters[request.action_type].record_request()
        
        self._log(request, status, user_response="approved" if user_approved else "denied")
        return status
    
    def _log(self, request: ActionRequest, status: PermissionStatus, 
             user_response: Optional[str] = None, error: Optional[str] = None):
        """Internal logging"""
        if self.audit_logger:
            self.audit_logger.log_action(request, status, user_response, error)
    
    def generate_action_id(self, action_type: str, params: Dict) -> str:
        """Generate unique action ID for tracking"""
        data = f"{action_type}:{json.dumps(params, sort_keys=True)}:{time.time()}"
        return hashlib.sha256(data.encode()).hexdigest()[:16]
    
    def assess_risk(self, intent: str, confidence: float, params: Dict) -> str:
        """Assess risk level of an action"""
        high_risk_intents = [
            "system_control", "compose_message", "delete_file", 
            "execute_command", "shutdown"
        ]
        
        if intent in high_risk_intents:
            return "high"
        elif confidence < 0.6:
            return "medium"
        else:
            return "low"


class SecureActionWrapper:
    """
    Decorator/wrapper for action handlers that enforces security.
    """
    
    def __init__(self, security_manager: SecurityManager):
        self.security = security_manager
        
    def wrap(self, handler_func: Callable, action_type: str):
        """
        Wrap an action handler with security checks.
        
        Usage:
            @security_wrapper.wrap
            def my_action(params): ...
        """
        def secured_handler(intent_result: Dict, params: Dict) -> Dict:
            # Create action request
            request = ActionRequest(
                action_type=action_type,
                action_id=self.security.generate_action_id(action_type, params),
                parameters=params,
                intent=intent_result['intent'],
                confidence=intent_result['confidence'],
                timestamp=datetime.now(),
                risk_level=self.security.assess_risk(
                    intent_result['intent'], 
                    intent_result['confidence'], 
                    params
                )
            )
            
            # Check permission
            permission = self.security.check_permission(request)
            
            if permission == PermissionStatus.PENDING:
                return {
                    "status": "needs_confirmation",
                    "action_id": request.action_id,
                    "action_type": action_type,
                    "description": self._generate_description(request),
                    "risk_level": request.risk_level,
                    "message": "This action requires your confirmation. Approve?"
                }
            
            elif permission == PermissionStatus.RATE_LIMITED:
                limiter = self.security.rate_limiters.get(action_type)
                status = limiter.get_status() if limiter else {}
                return {
                    "status": "rate_limited",
                    "message": f"Rate limit exceeded. {status.get('remaining', 0)} requests remaining.",
                    "reset_in": status.get('reset_in', 3600)
                }
            
            elif permission == PermissionStatus.DENIED:
                return {
                    "status": "denied",
                    "message": "Action blocked by security policy."
                }
            
            # Execute the actual handler
            try:
                result = handler_func(params)
                self.security._log(request, PermissionStatus.GRANTED)
                return {
                    "status": "success",
                    "result": result,
                    "action_id": request.action_id
                }
            except Exception as e:
                self.security._log(request, PermissionStatus.DENIED, error=str(e))
                return {
                    "status": "error",
                    "message": str(e),
                    "action_id": request.action_id
                }
        
        return secured_handler
    
    
    def confirm_pending(self, action_id: str, approved: bool) -> Optional[Dict]:
        """
        Confirm a pending action. This would be called by the UI layer
        when user responds to confirmation prompt.
        """
        # In a real implementation, you'd store pending actions and retrieve them here
        # For now, this is a placeholder showing the pattern
        return {
            "action_id": action_id,
            "approved": approved,
            "status": "confirmed" if approved else "cancelled"
        }
    
    def _generate_description(self, request: ActionRequest) -> str:
        """Generate human-readable description of the action"""
        action_type = request.action_type.replace("action_", "").replace("_", " ")
        
        if request.action_type == "action_open_application":
            app = request.parameters.get("app_name", "unknown")
            return f"Open application: {app}"
        
        elif request.action_type == "action_compose_message":
            contact = request.parameters.get("contact_name", "unknown")
            return f"Send message to {contact}"
        
        elif request.action_type == "action_system_control":
            setting = request.parameters.get("setting_type", "system")
            value = request.parameters.get("value", "adjust")
            return f"Change {setting} to {value}"
        
        return f"Execute: {action_type}"
    
    