# utils/location_service.py
"""
Location Service with Browser Geolocation and IP-based Fallback.

Provides automatic location detection with multiple fallback methods
following industry best practices.
"""

import logging
import requests
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass
from functools import lru_cache

logger = logging.getLogger(__name__)


@dataclass
class LocationData:
    """Structured location information"""
    city: str
    country: str
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    region: Optional[str] = None
    timezone: Optional[str] = None
    source: str = "unknown"  # browser, ip, manual
    
    def to_string(self) -> str:
        """Convert to display string"""
        if self.region and self.region != self.city:
            return f"{self.city}, {self.region}, {self.country}"
        return f"{self.city}, {self.country}"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'city': self.city,
            'country': self.country,
            'latitude': self.latitude,
            'longitude': self.longitude,
            'region': self.region,
            'timezone': self.timezone,
            'source': self.source,
            'display': self.to_string()
        }


class LocationService:
    """
    Production-ready location service.
    
    Features:
        - Browser geolocation (HTML5)
        - IP-based geolocation (multiple providers)
        - Reverse geocoding (coordinates to city name)
        - Caching for performance
        - Privacy-conscious (user consent)
    
    Example:
        service = LocationService()
        
        # Get location from IP
        location = service.get_location_from_ip()
        print(location.to_string())  # "Lagos, Nigeria"
        
        # Reverse geocode coordinates
        location = service.reverse_geocode(6.5244, 3.3792)
    """
    
    def __init__(self):
        """Initialize location service"""
        self._cache: Dict[str, LocationData] = {}
    
    @lru_cache(maxsize=1)
    def get_location_from_ip(self) -> Optional[LocationData]:
        """
        Get location using IP-based geolocation.
        
        Uses multiple providers with fallback:
        1. ipapi.co (free, no key needed, 1000 req/day)
        2. ip-api.com (backup)
        
        Returns:
            LocationData or None if all methods fail
        """
        # Try ipapi.co first (more reliable)
        try:
            logger.info("Attempting IP-based geolocation (ipapi.co)...")
            
            response = requests.get(
                "https://ipapi.co/json/",
                timeout=5
            )
            
            if response.status_code == 200:
                data = response.json()
                
                location = LocationData(
                    city=data.get('city', 'Unknown'),
                    country=data.get('country_name', 'Unknown'),
                    latitude=data.get('latitude'),
                    longitude=data.get('longitude'),
                    region=data.get('region', ''),
                    timezone=data.get('timezone', ''),
                    source='ip'
                )
                
                logger.info(f"✅ Location detected: {location.to_string()}")
                return location
                
        except Exception as e:
            logger.warning(f"ipapi.co failed: {e}")
        
        # Fallback to ip-api.com
        try:
            logger.info("Attempting IP-based geolocation (ip-api.com)...")
            
            response = requests.get(
                "http://ip-api.com/json/",
                timeout=5
            )
            
            if response.status_code == 200:
                data = response.json()
                
                if data.get('status') == 'success':
                    location = LocationData(
                        city=data.get('city', 'Unknown'),
                        country=data.get('country', 'Unknown'),
                        latitude=data.get('lat'),
                        longitude=data.get('lon'),
                        region=data.get('regionName', ''),
                        timezone=data.get('timezone', ''),
                        source='ip'
                    )
                    
                    logger.info(f"✅ Location detected (fallback): {location.to_string()}")
                    return location
                    
        except Exception as e:
            logger.warning(f"ip-api.com failed: {e}")
        
        logger.error("❌ All IP geolocation methods failed")
        return None
    
    def reverse_geocode(
        self,
        latitude: float,
        longitude: float
    ) -> Optional[LocationData]:
        """
        Convert coordinates to city/country using reverse geocoding.
        
        Uses Nominatim (OpenStreetMap) - free, no API key needed.
        
        Args:
            latitude: Latitude coordinate
            longitude: Longitude coordinate
            
        Returns:
            LocationData or None if failed
        """
        try:
            logger.info(f"Reverse geocoding: {latitude}, {longitude}")
            
            response = requests.get(
                "https://nominatim.openstreetmap.org/reverse",
                params={
                    'lat': latitude,
                    'lon': longitude,
                    'format': 'json',
                    'accept-language': 'en'
                },
                headers={
                    'User-Agent': 'AgroSage/1.0'  # Required by Nominatim
                },
                timeout=5
            )
            
            if response.status_code == 200:
                data = response.json()
                address = data.get('address', {})
                
                # Extract city (try multiple fields)
                city = (
                    address.get('city') or
                    address.get('town') or
                    address.get('village') or
                    address.get('county') or
                    'Unknown'
                )
                
                location = LocationData(
                    city=city,
                    country=address.get('country', 'Unknown'),
                    latitude=latitude,
                    longitude=longitude,
                    region=address.get('state', ''),
                    source='browser'
                )
                
                logger.info(f"✅ Reverse geocoded to: {location.to_string()}")
                return location
                
        except Exception as e:
            logger.error(f"Reverse geocoding failed: {e}", exc_info=True)
        
        return None
    
    def parse_location_string(self, location_str: str) -> LocationData:
        """
        Parse user-entered location string.
        
        Args:
            location_str: e.g., "Lagos, Nigeria" or "New York, USA"
            
        Returns:
            LocationData
        """
        parts = [p.strip() for p in location_str.split(',')]
        
        if len(parts) >= 2:
            city = parts[0]
            country = parts[-1]
            region = parts[1] if len(parts) == 3 else None
        else:
            city = location_str
            country = "Unknown"
            region = None
        
        return LocationData(
            city=city,
            country=country,
            region=region,
            source='manual'
        )


# ==================== SINGLETON INSTANCE ====================

_location_service = LocationService()

def get_location_service() -> LocationService:
    """Get singleton location service instance"""
    return _location_service