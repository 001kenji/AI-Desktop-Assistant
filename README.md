# 🤖 AI Desktop Assistant

A secure, extensible desktop AI assistant with natural language understanding built in Python.

## Features

- **Natural Language Understanding**: PyTorch-based intent classification with BiLSTM + Attention
- **System Control**: Volume, brightness, sleep, lock screen
- **App Management**: Open/close applications (cross-platform)
- **Secure Messaging**: Twilio/WhatsApp/Telegram integration (API-based only)
- **Information**: Time, weather, web search, reminders
- **Safety First**: Confirmation prompts, rate limiting, audit logging

## Quick Start

```bash
# Setup
python main.py --setup

# Train the model
python main.py --train

# Run interactively
python main.py

# Single command
python main.py -c "what time is it"


```
Safety Features
---------------

*   Confirmation required for risky actions (messaging, system control)
    
*   Rate limiting on outgoing messages
    
*   Input validation and sanitization
    
*   Comprehensive audit logging
    
*   No browser automation or unofficial APIs
    

Requirements
------------

*   Python 3.8+
    
*   PyTorch
    
*   See requirements.txt for full list
