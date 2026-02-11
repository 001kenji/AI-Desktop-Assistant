"""Audit logging utilities."""

import logging
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


class AuditLogger:
    """Handles audit logging for security and debugging."""

    def __init__(self, log_file: Optional[str] = None, log_level: str = "INFO"):
        """
        Initialize audit logger.

        Args:
            log_file: Path to log file
            log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        """
        self.logger = logging.getLogger("audit")
        self.logger.setLevel(getattr(logging, log_level))
        
        # Create logs directory if it doesn't exist
        if log_file:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            
            handler = logging.FileHandler(log_file)
            handler.setFormatter(logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            ))
            self.logger.addHandler(handler)
        
        # Also add console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s'
        ))
        self.logger.addHandler(console_handler)

    def log_action(self, action: str, user: Optional[str] = None, details: Optional[Dict[str, Any]] = None) -> None:
        """
        Log an action for audit trail.

        Args:
            action: Action name
            user: User who performed the action
            details: Additional details
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "action": action,
            "user": user,
            "details": details or {}
        }
        self.logger.info(json.dumps(log_entry))

    def log_error(self, error: str, action: Optional[str] = None, details: Optional[Dict[str, Any]] = None) -> None:
        """
        Log an error.

        Args:
            error: Error message
            action: Action that caused the error
            details: Additional details
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "error": error,
            "action": action,
            "details": details or {}
        }
        self.logger.error(json.dumps(log_entry))