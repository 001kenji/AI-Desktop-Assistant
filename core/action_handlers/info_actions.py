"""
Information retrieval actions - time, weather, search.
"""
import datetime
import requests
import webbrowser
from typing import Dict


def action_query_time(params: Dict) -> Dict:
    """Get current time"""
    now = datetime.datetime.now()
    
    # Format nicely
    time_str = now.strftime("%I:%M %p")  # 12-hour format
    date_str = now.strftime("%A, %B %d, %Y")
    
    return {
        "success": True,
        "time": time_str,
        "date": date_str,
        "timezone": datetime.datetime.now().astimezone().tzname(),
        "message": f"It's {time_str} on {date_str}"
    }


def action_query_weather(params: Dict) -> Dict:
    """
    Get weather information.
    Requires OPENWEATHER_API_KEY environment variable.
    """
    import os
    
    api_key = os.getenv("OPENWEATHER_API_KEY")
    location = params.get("location", "auto")  # Default to auto-detect or configured default
    
    if not api_key:
        return {
            "success": False,
            "error": "Weather API not configured. Set OPENWEATHER_API_KEY environment variable.",
            "requires_setup": True
        }
    
    try:
        # Use OpenWeatherMap API
        if location == "auto":
            # Use IP geolocation (simplified)
            geo_url = "http://ip-api.com/json/"
            geo_resp = requests.get(geo_url, timeout=5).json()
            lat, lon = geo_resp['lat'], geo_resp['lon']
            location_name = geo_resp['city']
        else:
            # Geocode location
            geo_url = f"http://api.openweathermap.org/geo/1.0/direct?q={location}&limit=1&appid={api_key}"
            geo_data = requests.get(geo_url, timeout=5).json()
            if not geo_data:
                return {"success": False, "error": f"Location '{location}' not found"}
            lat, lon = geo_data[0]['lat'], geo_data[0]['lon']
            location_name = geo_data[0]['name']
        
        # Get weather
        weather_url = f"https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={api_key}&units=metric"
        weather_data = requests.get(weather_url, timeout=5).json()
        
        temp = weather_data['main']['temp']
        feels_like = weather_data['main']['feels_like']
        description = weather_data['weather'][0]['description']
        humidity = weather_data['main']['humidity']
        
        return {
            "success": True,
            "location": location_name,
            "temperature": f"{temp:.1f}°C",
            "feels_like": f"{feels_like:.1f}°C",
            "description": description.capitalize(),
            "humidity": f"{humidity}%",
            "message": f"In {location_name}, it's {temp:.1f}°C with {description}. Feels like {feels_like:.1f}°C."
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": f"Could not fetch weather: {str(e)}"
        }


def action_search_web(params: Dict) -> Dict:
    """Open web search in default browser"""
    query = params.get("query", "")
    
    if not query:
        return {
            "success": False,
            "error": "No search query provided"
        }
    
    # Construct search URL (Google)
    search_url = f"https://www.google.com/search?q={query.replace(' ', '+')}"
    
    try:
        webbrowser.open(search_url)
        return {
            "success": True,
            "query": query,
            "url": search_url,
            "message": f"Searching Google for '{query}'"
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }