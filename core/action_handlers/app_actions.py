"""
Application control actions - opening and closing apps.
Uses platform-specific commands with path validation.
"""
import platform
import subprocess
import shutil
import os
from typing import Dict, List, Optional
from pathlib import Path


class AppManager:
    """
    Cross-platform application launcher with safety checks.
    """
    
    def __init__(self):
        self.platform = platform.system().lower()
        self.common_apps = self._build_app_database()
        
    def _build_app_database(self) -> Dict[str, Dict]:
        """Build database of common applications per platform"""
        apps = {
            "darwin": {
                "chrome": {"name": "Google Chrome", "bundle": "com.google.Chrome"},
                "safari": {"name": "Safari", "bundle": "com.apple.Safari"},
                "firefox": {"name": "Firefox", "bundle": "org.mozilla.firefox"},
                "vscode": {"name": "Visual Studio Code", "bundle": "com.microsoft.VSCode"},
                "terminal": {"name": "Terminal", "bundle": "com.apple.Terminal"},
                "spotify": {"name": "Spotify", "bundle": "com.spotify.client"},
                "calculator": {"name": "Calculator", "bundle": "com.apple.calculator"},
                "settings": {"name": "System Preferences", "bundle": "com.apple.systempreferences"},
                "slack": {"name": "Slack", "bundle": "com.tinyspeck.slackmacgap"},
                "discord": {"name": "Discord", "bundle": "com.hnc.Discord"},
                "file manager": {"name": "Finder", "bundle": "com.apple.finder"}
            },
            "windows": {
                "chrome": {"path": "chrome.exe", "alt": ["chrome"]},
                "firefox": {"path": "firefox.exe", "alt": ["firefox"]},
                "vscode": {"path": "Code.exe", "alt": ["code"], "shell": True},
                "notepad": {"path": "notepad.exe", "alt": ["notepad"]},
                "calculator": {"path": "calc.exe", "alt": ["calc"]},
                "terminal": {"path": "cmd.exe", "alt": ["cmd", "command prompt"]},
                "explorer": {"path": "explorer.exe", "alt": ["explorer", "file explorer", "file manager"]},
                "settings": {"path": "control.exe", "alt": ["control panel", "settings"]},
                "task manager": {"path": "taskmgr.exe", "alt": ["taskmgr"]},
                "paint": {"path": "mspaint.exe", "alt": ["mspaint"]},
                "word": {"path": "winword.exe", "alt": ["word", "microsoft word"]},
                "excel": {"path": "excel.exe", "alt": ["excel"]},
                "powerpoint": {"path": "powerpnt.exe", "alt": ["powerpoint", "ppt"]},
                "edge": {"path": "msedge.exe", "alt": ["microsoft edge", "edge"]},
                "spotify": {"path": "spotify.exe", "alt": ["spotify"]},
                "discord": {"path": "Discord.exe", "alt": ["discord"]},
                "slack": {"path": "slack.exe", "alt": ["slack"]}
            },
            "linux": {
                "chrome": {"commands": ["google-chrome", "chromium-browser", "chrome"]},
                "firefox": {"commands": ["firefox"]},
                "vscode": {"commands": ["code"]},
                "terminal": {"commands": ["gnome-terminal", "konsole", "xterm", "terminator"]},
                "calculator": {"commands": ["gnome-calculator", "kcalc"]},
                "settings": {"commands": ["gnome-control-center", "settings"]},
                "spotify": {"commands": ["spotify"]},
                "slack": {"commands": ["slack"]},
                "discord": {"commands": ["discord"]},
                "file manager": {"commands": ["nautilus", "dolphin", "thunar", "pcmanfm"]}
            }
        }
        return apps.get(self.platform, {})
    
    def open_application(self, app_name: str) -> Dict:
        """
        Open an application by name.
        """
        app_name = app_name.lower().strip()
        
        # Safety: Validate app name (prevent command injection)
        if not self._is_valid_app_name(app_name):
            return {
                "success": False,
                "error": f"Invalid application name: {app_name}"
            }
        
        # Normalize app name
        normalized_name = self._normalize_app_name(app_name)
        
        try:
            if self.platform == "darwin":  # macOS
                return self._open_macos(normalized_name)
            elif self.platform == "windows":
                return self._open_windows(normalized_name)
            elif self.platform == "linux":
                return self._open_linux(normalized_name)
            else:
                return {
                    "success": False,
                    "error": f"Unsupported platform: {self.platform}"
                }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
    
    def _normalize_app_name(self, app_name: str) -> str:
        """Normalize various names to standard app names"""
        aliases = {
            "file manager": "explorer",
            "file explorer": "explorer",
            "files": "explorer",
            "vscode": "vscode",
            "visual studio code": "vscode",
            "code": "vscode",
            "cmd": "terminal",
            "command prompt": "terminal",
            "control panel": "settings",
            "taskmanager": "task manager",
            "mspaint": "paint",
            "wordpad": "notepad",
            "internet explorer": "edge",
            "microsoft edge": "edge",
            "google chrome": "chrome",
            "ms word": "word",
            "ms excel": "excel",
            "power point": "powerpoint",
            "finder": "file manager",
            "directory": "file manager",
            "folder": "file manager"
        }
        
        if app_name in aliases:
            return aliases[app_name]
        
        return app_name
    
    def _is_valid_app_name(self, name: str) -> bool:
        """Validate app name to prevent injection attacks"""
        import re
        return bool(re.match(r'^[a-zA-Z0-9\s\.\-\_]+$', name)) and len(name) < 50
    
    def _open_windows(self, app_name: str) -> Dict:
        """Open app on Windows with multiple fallback strategies"""
        app_info = self.common_apps.get(app_name)
        
        # Strategy 1: Direct executable in database
        if app_info and "path" in app_info:
            try:
                use_shell = app_info.get("shell", False)
                subprocess.Popen(app_info["path"], shell=use_shell)
                return {
                    "success": True,
                    "app": app_name,
                    "method": "direct"
                }
            except FileNotFoundError:
                pass
        
        # Strategy 2: Try 'start' command
        try:
            subprocess.Popen(f'start "" "{app_name}"', shell=True)
            return {
                "success": True,
                "app": app_name,
                "method": "start command"
            }
        except Exception:
            pass
        
        # Strategy 3: Try to find in PATH
        try:
            subprocess.Popen([app_name])
            return {
                "success": True,
                "app": app_name,
                "method": "path"
            }
        except FileNotFoundError:
            pass
        
        # Strategy 4: Try Windows Store apps
        try:
            subprocess.Popen(["explorer.exe", f"shell:AppsFolder\\{app_name}"])
            return {
                "success": True,
                "app": app_name,
                "method": "windows store"
            }
        except Exception:
            pass
        
        return {
            "success": False,
            "error": f"Could not find application '{app_name}'. Try using the exact executable name or install the application."
        }
    
    def _open_macos(self, app_name: str) -> Dict:
        """Open app on macOS"""
        app_info = self.common_apps.get(app_name)
        
        if app_info and "bundle" in app_info:
            script = f'tell application "{app_info["name"]}" to activate'
            subprocess.run(["osascript", "-e", script], check=True)
            return {
                "success": True,
                "app": app_name,
                "method": "applescript"
            }
        else:
            app_path = f"/Applications/{app_name.title()}.app"
            if Path(app_path).exists():
                subprocess.run(["open", app_path], check=True)
                return {
                    "success": True,
                    "app": app_name,
                    "path": app_path
                }
            else:
                subprocess.run(["open", "-a", app_name], check=True)
                return {
                    "success": True,
                    "app": app_name,
                    "method": "open -a"
                }
    
    def _open_linux(self, app_name: str) -> Dict:
        """Open app on Linux"""
        app_info = self.common_apps.get(app_name)
        
        if app_info and "commands" in app_info:
            for cmd in app_info["commands"]:
                if shutil.which(cmd):
                    subprocess.Popen([cmd])
                    return {
                        "success": True,
                        "app": app_name,
                        "command": cmd
                    }
        
        try:
            subprocess.Popen([app_name])
            return {
                "success": True,
                "app": app_name,
                "method": "direct"
            }
        except FileNotFoundError:
            return {
                "success": False,
                "error": f"Application '{app_name}' not found in PATH"
            }
    
    def close_application(self, app_name: str) -> Dict:
        """
        Close/kill an application.
        """
        app_name = app_name.lower().strip()
        
        if not self._is_valid_app_name(app_name):
            return {
                "success": False,
                "error": f"Invalid application name: {app_name}"
            }
        
        try:
            if self.platform == "darwin":
                script = f'quit application "{app_name.title()}"'
                subprocess.run(["osascript", "-e", script], check=True)
                return {
                    "success": True,
                    "action": "quit",
                    "app": app_name
                }
            elif self.platform == "windows":
                try:
                    subprocess.run(["taskkill", "/IM", f"{app_name}.exe", "/F"], check=True)
                    return {
                        "success": True,
                        "action": "kill",
                        "app": app_name
                    }
                except:
                    subprocess.run(["taskkill", "/IM", app_name, "/F"], check=True)
                    return {
                        "success": True,
                        "action": "kill",
                        "app": app_name
                    }
            elif self.platform == "linux":
                subprocess.run(["killall", app_name], check=True)
                return {
                    "success": True,
                    "action": "killall",
                    "app": app_name
                }
            else:
                return {
                    "success": False,
                    "error": f"Unsupported platform: {self.platform}"
                }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }


# CRITICAL: These functions MUST accept (nlu_result, params) as arguments
def action_open_application(nlu_result: Dict, params: Dict) -> Dict:
    """Wrapper for opening apps - accepts (nlu_result, params)"""
    manager = AppManager()
    app_name = params.get("app_name", "")
    
    if not app_name:
        return {
            "success": False,
            "error": "No application name provided"
        }
    
    return manager.open_application(app_name)


def action_close_application(nlu_result: Dict, params: Dict) -> Dict:
    """Wrapper for closing apps - accepts (nlu_result, params)"""
    manager = AppManager()
    app_name = params.get("app_name", "")
    
    if not app_name:
        return {
            "success": False,
            "error": "No application name provided"
        }
    
    return manager.close_application(app_name)