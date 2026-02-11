"""
Utility actions - reminders, greetings, help, fallback.
"""
import json
import os
from datetime import datetime, timedelta
from typing import Dict, List
from pathlib import Path


def action_set_reminder(params: Dict) -> Dict:
    """
    Set a reminder. Stores in local JSON file.
    In production, integrate with system calendar or use scheduler.
    """
    task = params.get("task")
    time_str = params.get("time")
    
    if not task:
        return {
            "success": False,
            "error": "No reminder task specified"
        }
    
    # Parse time (simplified)
    reminder_time = None
    if time_str:
        # Try to parse various formats
        try:
            if "minute" in time_str:
                minutes = int(''.join(filter(str.isdigit, time_str)))
                reminder_time = datetime.now() + timedelta(minutes=minutes)
            elif "hour" in time_str:
                hours = int(''.join(filter(str.isdigit, time_str)))
                reminder_time = datetime.now() + timedelta(hours=hours)
            elif "tomorrow" in time_str:
                reminder_time = datetime.now() + timedelta(days=1)
                reminder_time = reminder_time.replace(hour=9, minute=0)  # Default 9 AM
            else:
                # Try to parse as specific time
                reminder_time = datetime.now()  # Default to now + 5 min for demo
                reminder_time += timedelta(minutes=5)
        except:
            reminder_time = datetime.now() + timedelta(minutes=5)
    else:
        reminder_time = datetime.now() + timedelta(minutes=5)
    
    # Store reminder
    reminders_file = Path("data/reminders.json")
    reminders = []
    
    if reminders_file.exists():
        with open(reminders_file, 'r') as f:
            reminders = json.load(f)
    
    reminder = {
        "id": len(reminders) + 1,
        "task": task,
        "time": reminder_time.isoformat(),
        "created": datetime.now().isoformat(),
        "completed": False
    }
    
    reminders.append(reminder)
    
    with open(reminders_file, 'w') as f:
        json.dump(reminders, f, indent=2)
    
    time_display = reminder_time.strftime("%I:%M %p")
    
    return {
        "success": True,
        "reminder_id": reminder["id"],
        "task": task,
        "time": time_display,
        "message": f"Reminder set for {time_display}: {task}"
    }


def action_greeting(params: Dict) -> Dict:
    """Handle greeting intent"""
    hour = datetime.now().hour
    
    if 5 <= hour < 12:
        greeting = "Good morning"
    elif 12 <= hour < 17:
        greeting = "Good afternoon"
    elif 17 <= hour < 22:
        greeting = "Good evening"
    else:
        greeting = "Hello"
    
    return {
        "success": True,
        "greeting": greeting,
        "message": f"{greeting}! I'm your AI assistant. How can I help you today?"
    }


def action_goodbye(params: Dict) -> Dict:
    """Handle goodbye intent"""
    return {
        "success": True,
        "message": "Goodbye! Have a great day. I'm here whenever you need assistance."
    }


def action_help(params: Dict) -> Dict:
    """Display help information"""
    capabilities = [
        "Open applications: 'Open Chrome', 'Launch VSCode'",
        "Control system: 'Turn up volume', 'Set brightness to 50%'",
        "Send messages: 'Text John saying hello' (requires API setup)",
        "Information: 'What time is it', 'What's the weather'",
        "Reminders: 'Remind me to call mom at 5pm'",
        "Search: 'Search for Python tutorials'",
        "System: 'Lock screen', 'Put computer to sleep'"
    ]
    
    return {
        "success": True,
        "capabilities": capabilities,
        "message": "Here are some things I can do:\n" + "\n".join(f"• {cap}" for cap in capabilities)
    }


def action_fallback(params: Dict) -> Dict:
    """Handle unknown intents"""
    return {
        "success": False,
        "message": "I'm not sure how to help with that. Try saying 'help' to see what I can do."
    }