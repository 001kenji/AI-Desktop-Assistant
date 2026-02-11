"""
System-level action handlers.
Controls volume, brightness, sleep, lock, etc.
Uses platform-specific commands with safety checks.
"""
import platform
import subprocess
import os
import sys
from typing import Dict, Optional
from pathlib import Path


class SystemController:
    """
    Cross-platform system control with safety validations.
    """
    
    def __init__(self):
        self.platform = platform.system().lower()
        self.supported_settings = {
            "volume": self._set_volume,
            "brightness": self._set_brightness,
            "mute": self._toggle_mute,
            "sleep": self._sleep,
            "lock": self._lock_screen,
            "shutdown": self._shutdown,
            "restart": self._restart
        }
        
    def execute(self, setting_type: str, value: Optional[str] = None) -> Dict:
        """
        Execute system command with validation.
        """
        # Validate
        if setting_type not in self.supported_settings:
            return {
                "success": False,
                "error": f"Unsupported setting: {setting_type}"
            }
        
        # Extra safety for destructive actions
        if setting_type in ["shutdown", "restart"]:
            return {
                "success": False,
                "error": f"{setting_type} blocked by safety policy. Use physical controls.",
                "requires_physical": True
            }
        
        try:
            handler = self.supported_settings[setting_type]
            result = handler(value)
            return {
                "success": True,
                "action": setting_type,
                "value": value,
                "result": result
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
    
    def _set_volume(self, value: str) -> str:
        """Set system volume (0-100 or descriptive)"""
        # Parse value
        if value is None:
            return "Volume value required"
        
        # Convert descriptive to numeric
        volume_map = {
            "high": 80, "max": 100, "maximum": 100, "loud": 90,
            "low": 20, "min": 0, "minimum": 0, "quiet": 10,
            "medium": 50, "mid": 50, "half": 50
        }
        
        if value.lower() in volume_map:
            level = volume_map[value.lower()]
        else:
            # Try to parse percentage
            try:
                level = int(value.replace("%", ""))
            except ValueError:
                return f"Invalid volume value: {value}"
        
        # Clamp
        level = max(0, min(100, level))
        
        # Platform-specific implementation
        if self.platform == "darwin":  # macOS
            # Using osascript (AppleScript)
            script = f'set volume output volume {level}'
            subprocess.run(["osascript", "-e", script], check=True)
            return f"Volume set to {level}%"
            
        elif self.platform == "windows":
            try:
                from ctypes import cast, POINTER
                from comtypes import CLSCTX_ALL
                from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
                from typing import Any
                
                devices: Any = AudioUtilities.GetSpeakers()
                interface: Any = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
                volume: Any = cast(interface, POINTER(IAudioEndpointVolume))
                volume.SetMasterVolumeLevelScalar(level / 100, None)
                return f"Volume set to {level}%"
            except Exception as e:
                return f"Could not set volume: {str(e)}"
                        
        elif self.platform == "linux":
            # Using amixer or pactl
            try:
                subprocess.run(
                    ["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{level}%"],
                    check=True
                )
                return f"Volume set to {level}%"
            except:
                subprocess.run(
                    ["amixer", "set", "Master", f"{level}%"],
                    check=True
                )
                return f"Volume set to {level}%"
        
        return f"Platform {self.platform} not fully supported"
    
    def _set_brightness(self, value: str) -> str:
        """Set screen brightness"""
        # Similar pattern to volume
        brightness_map = {
            "high": 80, "max": 100, "maximum": 100,
            "low": 20, "min": 0, "minimum": 0,
            "medium": 50, "mid": 50
        }
        
        if value and value.lower() in brightness_map:
            level = brightness_map[value.lower()]
        else:
            try:
                level = int(value.replace("%", "")) if value else 50
            except:
                level = 50
        
        level = max(0, min(100, level))
        
        if self.platform == "darwin":
            script = f'tell application "System Events" to set brightness of display 1 to {level/100}'
            subprocess.run(["osascript", "-e", script], check=True)
            return f"Brightness set to {level}%"
            
        elif self.platform == "windows":
            # Use WMI or monitor control APIs
            try:
                import wmi 
                c = wmi.WMI(namespace='wmi')
                methods = c.WmiMonitorBrightnessMethods()[0]
                methods.WmiSetBrightness(level, 0)
                return f"Brightness set to {level}%"
            except:
                return "Brightness control requires additional setup on Windows"
                
        elif self.platform == "linux":
            # Try brightnessctl or xbacklight
            try:
                subprocess.run(["brightnessctl", "set", f"{level}%"], check=True)
                return f"Brightness set to {level}%"
            except:
                try:
                    subprocess.run(["xbacklight", "-set", str(level)], check=True)
                    return f"Brightness set to {level}%"
                except:
                    return "Brightness control not available"
        
        return "Platform not supported"
    
    def _toggle_mute(self, value: Optional[str] = None) -> str:
        """Toggle mute state"""
        if self.platform == "darwin":
            script = 'set volume with output muted'
            subprocess.run(["osascript", "-e", script], check=True)
            return "Muted"
        elif self.platform == "linux":
            subprocess.run(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "toggle"], check=True)
            return "Toggled mute"
        return "Mute not implemented for this platform"
    
    def _sleep(self, value: Optional[str] = None) -> str:
        """Put computer to sleep"""
        if self.platform == "darwin":
            subprocess.run(["pmset", "sleepnow"], check=True)
        elif self.platform == "windows":
            subprocess.run(["rundll32.exe", "powrprof.dll,SetSuspendState", "0", "1", "0"])
        elif self.platform == "linux":
            subprocess.run(["systemctl", "suspend"])
        return "System going to sleep"
    
    def _lock_screen(self, value: Optional[str] = None) -> str:
        """Lock the screen"""
        if self.platform == "darwin":
            subprocess.run(["/System/Library/CoreServices/Menu Extras/User.menu/Contents/Resources/CGSession", "-suspend"])
        elif self.platform == "windows":
            subprocess.run(["rundll32.exe", "user32.dll,LockWorkStation"])
        elif self.platform == "linux":
            subprocess.run(["gnome-screensaver-command", "-l"])
            subprocess.run(["loginctl", "lock-session"])
        return "Screen locked"
    
    def _shutdown(self, value: Optional[str] = None) -> str:
        """BLOCKED: Shutdown requires physical confirmation"""
        raise PermissionError("Shutdown blocked by safety policy")
    
    def _restart(self, value: Optional[str] = None) -> str:
        """BLOCKED: Restart requires physical confirmation"""
        raise PermissionError("Restart blocked by safety policy")


# Convenience function for dispatcher
def action_system_control(params: Dict) -> Dict:
    """Wrapper for system control actions"""
    controller = SystemController()
    setting = params.get("setting_type", "volume")
    value = params.get("value")
    
    return controller.execute(setting, value)