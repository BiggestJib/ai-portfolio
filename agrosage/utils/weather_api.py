# utils/weather_api.py
"""
Weather API Service for Agricultural Applications.

Provides weather data integration with caching, rate limiting,
and agricultural advice generation.
"""

import logging
import time
from datetime import datetime, timedelta
from typing import Dict, Optional, Any
from functools import lru_cache
from dataclasses import dataclass

import requests
from requests.adapters import HTTPAdapter
from requests.packages.urllib3.util.retry import Retry

from config.settings import settings

# Setup logging
logger = logging.getLogger(__name__)


# ==================== DATA MODELS ====================

@dataclass
class WeatherData:
    """Structured weather data"""
    temp: float
    humidity: int
    description: str
    wind_speed: float
    feels_like: float
    pressure: int
    location: str
    timestamp: datetime
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'temp': self.temp,
            'humidity': self.humidity,
            'description': self.description,
            'wind_speed': self.wind_speed,
            'feels_like': self.feels_like,
            'pressure': self.pressure,
            'location': self.location,
            'timestamp': self.timestamp.isoformat()
        }
    
    def is_stale(self, max_age_minutes: int = 30) -> bool:
        """Check if data is stale"""
        age = datetime.now() - self.timestamp
        return age > timedelta(minutes=max_age_minutes)


# ==================== WEATHER SERVICE ====================

class WeatherService:
    """
    Production-ready weather API integration service.
    
    Features:
        - OpenWeatherMap API integration
        - Result caching (reduces API calls)
        - Rate limiting protection
        - Retry logic with exponential backoff
        - Agricultural advice generation
        - Comprehensive error handling
    
    Example:
        weather = WeatherService()
        
        # Get weather data
        data = weather.get_weather("Nairobi, Kenya")
        if data:
            print(f"Temperature: {data['temp']}°C")
        
        # Get agricultural advice
        advice = weather.get_agricultural_advice(data, activity="spraying")
        print(advice)
    """
    
    def __init__(self):
        """Initialize weather service"""
        # Get API key from settings
        api_key_secret = settings.api.weather_api_key
        self.api_key = (
            api_key_secret.get_secret_value()
            if api_key_secret else None
        )
        
        # API configuration
        self.base_url = settings.api.weather_api_url
        self.timeout = settings.api.request_timeout
        
        # Rate limiting
        self._last_call_time = 0.0
        self._min_interval = 1.0  # Minimum 1 second between calls
        
        # Cache
        self._cache: Dict[str, WeatherData] = {}
        self._cache_duration = timedelta(minutes=15)  # Cache for 15 minutes
        
        # Setup session with retry logic
        self.session = self._create_session()
        
        if not self.api_key:
            logger.warning("Weather API key not configured")
        else:
            logger.info("WeatherService initialized successfully")
    
    def _create_session(self) -> requests.Session:
        """
        Create requests session with retry logic.
        
        Returns:
            Configured requests.Session
        """
        session = requests.Session()
        
        # Configure retry strategy
        retry_strategy = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"]
        )
        
        adapter = HTTPAdapter(max_retries=retry_strategy)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        
        return session
    
    def _rate_limit(self) -> None:
        """Implement rate limiting between API calls"""
        elapsed = time.time() - self._last_call_time
        if elapsed < self._min_interval:
            sleep_time = self._min_interval - elapsed
            logger.debug(f"Rate limiting: sleeping {sleep_time:.2f}s")
            time.sleep(sleep_time)
        
        self._last_call_time = time.time()
    
    def _validate_location(self, location: str) -> str:
        """
        Validate and clean location string.
        
        Args:
            location: Location name
            
        Returns:
            Cleaned location string
            
        Raises:
            ValueError: If location is invalid
        """
        if not location:
            raise ValueError("Location cannot be empty")
        
        location = location.strip()
        
        if not location:
            raise ValueError("Location cannot be empty after stripping")
        
        if len(location) > 100:
            raise ValueError("Location name too long (max 100 characters)")
        
        return location
    
    def _get_cache_key(self, location: str) -> str:
        """Generate cache key for location"""
        return location.lower().strip()
    
    def _get_from_cache(self, location: str) -> Optional[WeatherData]:
        """
        Get weather data from cache if available and fresh.
        
        Args:
            location: Location name
            
        Returns:
            Cached WeatherData or None
        """
        cache_key = self._get_cache_key(location)
        
        if cache_key in self._cache:
            data = self._cache[cache_key]
            
            # Check if stale
            if data.is_stale(max_age_minutes=15):
                logger.debug(f"Cache stale for {location}, removing")
                del self._cache[cache_key]
                return None
            
            logger.debug(f"Cache hit for {location}")
            return data
        
        return None
    
    def _save_to_cache(self, location: str, data: WeatherData) -> None:
        """Save weather data to cache"""
        cache_key = self._get_cache_key(location)
        self._cache[cache_key] = data
        logger.debug(f"Cached weather data for {location}")
    
    def get_weather(
        self,
        location: str,
        use_cache: bool = True
    ) -> Optional[Dict[str, Any]]:
        """
        Get current weather for location.
        
        Args:
            location: City name or "City, Country"
            use_cache: Whether to use cached data
            
        Returns:
            Weather data dictionary or None if failed
            
        Example:
            data = weather.get_weather("Nairobi, Kenya")
            if data:
                print(f"Temp: {data['temp']}°C")
                print(f"Humidity: {data['humidity']}%")
        """
        # Check if API key available
        if not self.api_key:
            logger.warning("Weather API key not configured")
            return None
        
        try:
            # Validate location
            location = self._validate_location(location)
            
            # Check cache first
            if use_cache:
                cached_data = self._get_from_cache(location)
                if cached_data:
                    return cached_data.to_dict()
            
            # Rate limiting
            self._rate_limit()
            
            # Make API request
            logger.info(f"Fetching weather data for: {location}")
            
            response = self.session.get(
                self.base_url,
                params={
                    "q": location,
                    "appid": self.api_key,
                    "units": "metric"
                },
                timeout=self.timeout
            )
            
            # Check response
            if response.status_code == 200:
                data = response.json()
                
                # Parse and structure data
                weather_data = WeatherData(
                    temp=round(data["main"]["temp"], 1),
                    humidity=data["main"]["humidity"],
                    description=data["weather"][0]["description"],
                    wind_speed=round(data["wind"]["speed"], 1),
                    feels_like=round(data["main"]["feels_like"], 1),
                    pressure=data["main"]["pressure"],
                    location=location,
                    timestamp=datetime.now()
                )
                
                # Cache it
                self._save_to_cache(location, weather_data)
                
                logger.info(f"Weather data retrieved: {location} - {weather_data.temp}°C")
                
                return weather_data.to_dict()
            
            elif response.status_code == 404:
                logger.warning(f"Location not found: {location}")
                return None
            
            elif response.status_code == 401:
                logger.error("Weather API authentication failed - check API key")
                return None
            
            else:
                logger.error(
                    f"Weather API returned status {response.status_code}: "
                    f"{response.text}"
                )
                return None
        
        except ValueError as e:
            logger.error(f"Invalid location: {e}")
            return None
        
        except requests.exceptions.Timeout:
            logger.error(f"Weather API timeout for location: {location}")
            return None
        
        except requests.exceptions.ConnectionError:
            logger.error("Weather API connection error - check internet connection")
            return None
        
        except requests.exceptions.RequestException as e:
            logger.error(f"Weather API request failed: {e}")
            return None
        
        except KeyError as e:
            logger.error(f"Unexpected weather API response format: missing {e}")
            return None
        
        except Exception as e:
            logger.error(f"Unexpected error in weather service: {e}", exc_info=True)
            return None
    
    def get_agricultural_advice(
        self,
        weather_data: Optional[Dict[str, Any]],
        activity: str = "spraying"
    ) -> str:
        """
        Generate weather-based agricultural advice.
        
        Args:
            weather_data: Weather data dictionary from get_weather()
            activity: Activity type (spraying, planting, harvesting, irrigation)
            
        Returns:
            Weather-based advice string
            
        Example:
            data = weather.get_weather("Nairobi")
            advice = weather.get_agricultural_advice(data, "spraying")
            print(advice)
        """
        if not weather_data:
            return "⚠️ Weather data unavailable. Check internet connection or API key."
        
        try:
            # Extract weather parameters
            temp = weather_data.get("temp", 0)
            humidity = weather_data.get("humidity", 0)
            wind = weather_data.get("wind_speed", 0)
            conditions = weather_data.get("description", "").lower()
            
            advice = []
            
            # ==================== TEMPERATURE ADVICE ====================
            
            if temp > 35:
                advice.append(
                    "⚠️ **VERY HOT CONDITIONS** (>{temp}°C)\n"
                    "   - DO NOT spray chemicals (risk of leaf burn)\n"
                    "   - Work only in early morning (5-8am) or evening (after 6pm)\n"
                    "   - Increase irrigation for crops\n"
                    "   - Provide shade and water for livestock"
                )
            elif temp > 30:
                advice.append(
                    f"🌡️ **Hot Weather** ({temp}°C)\n"
                    "   - Best spraying times: 6-9am or after 5pm\n"
                    "   - Avoid midday applications\n"
                    "   - Monitor crops for heat stress"
                )
            elif temp < 10:
                advice.append(
                    f"❄️ **Cold Weather** ({temp}°C)\n"
                    "   - Some pesticides less effective in cold\n"
                    "   - Check product labels for temperature limits\n"
                    "   - Delay spraying if frost expected\n"
                    "   - Protect sensitive crops"
                )
            elif temp < 15:
                advice.append(
                    f"🌡️ **Cool Weather** ({temp}°C)\n"
                    "   - Many pesticides work slower in cool temperatures\n"
                    "   - May need higher doses (check labels)\n"
                    "   - Good for planting cool-season crops"
                )
            
            # ==================== HUMIDITY ADVICE ====================
            
            if humidity > 85:
                advice.append(
                    f"💧 **VERY HIGH HUMIDITY** ({humidity}%)\n"
                    "   - ⚠️ CRITICAL: High fungal disease risk!\n"
                    "   - Apply fungicides PREVENTIVELY\n"
                    "   - Improve air circulation between plants\n"
                    "   - Avoid overhead watering\n"
                    "   - Monitor for signs of rot/mold"
                )
            elif humidity > 70:
                advice.append(
                    f"💧 **High Humidity** ({humidity}%)\n"
                    "   - Increased fungal disease risk\n"
                    "   - Good time for systemic fungicide application\n"
                    "   - Check crops for early disease signs"
                )
            elif humidity < 30:
                advice.append(
                    f"🏜️ **VERY LOW HUMIDITY** ({humidity}%)\n"
                    "   - ⚠️ High spray drift risk\n"
                    "   - Use drift-reduction nozzles\n"
                    "   - Increase irrigation\n"
                    "   - Plants under water stress"
                )
            elif humidity < 40:
                advice.append(
                    f"🏜️ **Low Humidity** ({humidity}%)\n"
                    "   - Spray drift risk higher\n"
                    "   - May need additional irrigation\n"
                    "   - Good for grain drying/harvesting"
                )
            
            # ==================== WIND ADVICE ====================
            
            if wind > 15:
                advice.append(
                    f"💨 **STRONG WINDS** ({wind} m/s)\n"
                    "   - 🚫 **DO NOT SPRAY** - serious drift hazard!\n"
                    "   - Risk to neighboring farms and environment\n"
                    "   - Postpone until wind speed below 10 m/s\n"
                    "   - Secure loose equipment and structures"
                )
            elif wind > 10:
                advice.append(
                    f"🌬️ **Moderate Winds** ({wind} m/s)\n"
                    "   - ⚠️ Spray drift possible\n"
                    "   - Use low-pressure nozzles if spraying\n"
                    "   - Consider delaying spray operations\n"
                    "   - Good for winnowing grain"
                )
            elif wind < 3:
                advice.append(
                    f"🍃 **Calm Conditions** ({wind} m/s)\n"
                    "   - ✅ Ideal for spraying operations\n"
                    "   - Minimal drift risk\n"
                    "   - Good for precise applications"
                )
            
            # ==================== PRECIPITATION ADVICE ====================
            
            if "rain" in conditions or "drizzle" in conditions:
                advice.append(
                    "🌧️ **RAIN EXPECTED OR OCCURRING**\n"
                    "   - 🚫 **DELAY ALL SPRAYING** - chemicals will wash off\n"
                    "   - Wait at least 2-4 hours after rain stops\n"
                    "   - Check if rain is in forecast (next 24 hours)\n"
                    "   - Good for germination if planting"
                )
            elif "storm" in conditions or "thunder" in conditions:
                advice.append(
                    "⛈️ **STORMS/THUNDER EXPECTED**\n"
                    "   - 🚫 **AVOID ALL FIELD WORK**\n"
                    "   - Secure equipment and structures\n"
                    "   - Protect vulnerable crops if possible\n"
                    "   - Ensure livestock have shelter\n"
                    "   - Risk of hail damage"
                )
            elif "cloud" in conditions or "overcast" in conditions:
                advice.append(
                    "☁️ **Cloudy Conditions**\n"
                    "   - ✅ Good for spraying (reduced evaporation)\n"
                    "   - Less UV stress on plants\n"
                    "   - Chemicals more effective with slow drying"
                )
            elif "clear" in conditions or "sun" in conditions:
                advice.append(
                    "☀️ **Clear/Sunny Conditions**\n"
                    "   - Avoid spraying during peak sun (10am-3pm)\n"
                    "   - Good for harvesting and drying\n"
                    "   - Ideal for hay making"
                )
            
            # ==================== ACTIVITY-SPECIFIC ADVICE ====================
            
            if activity == "spraying":
                # Overall assessment for spraying
                is_good_spraying = (
                    temp >= 15 and temp <= 30 and
                    humidity >= 40 and humidity <= 80 and
                    wind <= 10 and
                    "rain" not in conditions and
                    "storm" not in conditions
                )
                
                if is_good_spraying:
                    advice.append(
                        "\n✅ **OVERALL: GOOD CONDITIONS FOR SPRAYING**\n"
                        "   - Temperature in optimal range\n"
                        "   - Acceptable humidity levels\n"
                        "   - Wind speed safe\n"
                        "   - No precipitation expected\n"
                        "   - Proceed with confidence"
                    )
                else:
                    reasons = []
                    if temp < 15 or temp > 30:
                        reasons.append(f"Temperature ({temp}°C) suboptimal")
                    if humidity < 40 or humidity > 80:
                        reasons.append(f"Humidity ({humidity}%) suboptimal")
                    if wind > 10:
                        reasons.append(f"Wind speed ({wind} m/s) too high")
                    if "rain" in conditions or "storm" in conditions:
                        reasons.append("Precipitation risk")
                    
                    advice.append(
                        "\n⚠️ **OVERALL: SUBOPTIMAL SPRAYING CONDITIONS**\n"
                        f"   Issues: {'; '.join(reasons)}\n"
                        "   - Consider postponing if possible\n"
                        "   - If urgent, take extra precautions"
                    )
            
            elif activity == "irrigation":
                if temp > 30 or humidity < 50:
                    advice.append(
                        "\n✅ **IRRIGATION RECOMMENDED**\n"
                        "   - Hot/dry conditions increase water demand\n"
                        "   - Water in early morning or evening\n"
                        "   - Check soil moisture before watering\n"
                        "   - Increase frequency during hot spell"
                    )
                else:
                    advice.append(
                        "\n💧 **Irrigation Status**\n"
                        "   - Moderate conditions\n"
                        "   - Water as per normal schedule\n"
                        "   - Monitor soil moisture"
                    )
            
            elif activity == "planting":
                if "rain" in conditions:
                    advice.append(
                        "\n🌱 **PLANTING CONDITIONS**\n"
                        "   - ✅ Good - soil will be moist\n"
                        "   - Ideal germination conditions\n"
                        "   - Avoid planting in waterlogged soil"
                    )
                elif temp > 15 and temp < 30 and humidity > 40:
                    advice.append(
                        "\n🌱 **PLANTING CONDITIONS**\n"
                        "   - ✅ Favorable conditions\n"
                        "   - Ensure adequate soil moisture\n"
                        "   - Good establishment weather"
                    )
            
            elif activity == "harvesting":
                if humidity < 60 and "rain" not in conditions and "clear" in conditions:
                    advice.append(
                        "\n🌾 **HARVESTING CONDITIONS**\n"
                        "   - ✅ Excellent for harvesting\n"
                        "   - Low humidity reduces spoilage\n"
                        "   - Good drying conditions\n"
                        "   - Ideal for grain crops"
                    )
                elif "rain" in conditions:
                    advice.append(
                        "\n🌾 **HARVESTING CONDITIONS**\n"
                        "   - ⚠️ Not recommended - rain expected\n"
                        "   - Delay until dry weather\n"
                        "   - Risk of crop damage and spoilage"
                    )
            
            # ==================== RETURN ADVICE ====================
            
            if not advice:
                return f"✅ Weather conditions are generally favorable.\n\n**Current:** {temp}°C, {humidity}% humidity, {wind} m/s wind, {conditions}"
            
            return "\n\n".join(advice)
        
        except Exception as e:
            logger.error(f"Error generating agricultural advice: {e}", exc_info=True)
            return "⚠️ Error generating weather advice. Please check weather data manually."
    
    def clear_cache(self) -> None:
        """Clear weather data cache"""
        self._cache.clear()
        logger.info("Weather cache cleared")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics.
        
        Returns:
            Dict with cache info
        """
        return {
            'cached_locations': len(self._cache),
            'locations': list(self._cache.keys()),
            'cache_duration_minutes': 15
        }


# ==================== CONVENIENCE FUNCTIONS ====================

def get_weather_for_location(location: str) -> Optional[Dict[str, Any]]:
    """
    Convenience function to get weather data.
    
    Args:
        location: Location name
        
    Returns:
        Weather data dict or None
    """
    service = WeatherService()
    return service.get_weather(location)


# ==================== TESTING ====================

def test_weather_service():
    """Test weather service functionality"""
    print("🧪 Testing WeatherService...\n")
    
    service = WeatherService()
    
    # Test if API key configured
    if not service.api_key:
        print("   ⚠️ API key not configured - skipping tests")
        print("   Set WEATHER_API_KEY in .env file")
        return
    
    # Test weather retrieval
    print("1. Testing weather retrieval...")
    test_locations = ["Osun, Nigeria", "London, UK", "New York, US"]
    
    for location in test_locations:
        try:
            data = service.get_weather(location)
            if data:
                print(f"   ✅ {location}: {data['temp']}°C, {data['description']}")
            else:
                print(f"   ❌ {location}: Failed")
        except Exception as e:
            print(f"   ❌ {location}: Error - {e}")
    
    # Test agricultural advice
    print("\n2. Testing agricultural advice...")
    if data:
        advice = service.get_agricultural_advice(data, "spraying")
        print(f"   Advice preview: {advice[:100]}...")
    
    # Test cache
    print("\n3. Testing cache...")
    stats = service.get_cache_stats()
    print(f"   Cached locations: {stats['cached_locations']}")
    
    print("\n✅ Tests completed")


if __name__ == "__main__":
    test_weather_service()