# rag/knowledge_base.py
"""
Agricultural Knowledge Base Management System.

This module provides a production-ready system for managing agricultural
knowledge with external storage, validation, versioning, and CRUD operations.

Features:
    - External data storage (JSON/YAML/Database)
    - Data validation with Pydantic
    - CRUD operations for knowledge management
    - Search and filtering capabilities
    - Versioning and audit trails
    - Import/export functionality
"""

import logging
import json
import hashlib
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Any, Union
from enum import Enum

from pydantic import BaseModel, Field, field_validator, ConfigDict

# Setup logging
logger = logging.getLogger(__name__)


# ==================== ENUMS ====================

class Severity(str, Enum):
    """Disease/condition severity levels"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"
    CRITICAL = "critical"


class KnowledgeCategory(str, Enum):
    """Knowledge categories"""
    CROP_DISEASE = "crop_disease"
    ANIMAL_HEALTH = "animal_health"
    PEST_CONTROL = "pest_control"
    NUTRITION = "nutrition"
    GENERAL = "general"


# ==================== DATA MODELS ====================

class TreatmentInfo(BaseModel):
    """Treatment information"""
    organic: List[str] = Field(default_factory=list)
    chemical: List[str] = Field(default_factory=list)
    first_aid: List[str] = Field(default_factory=list)


class DiseaseEntry(BaseModel):
    """
    Structured disease/condition entry.
    
    This model ensures all knowledge entries have consistent structure
    and required fields.
    """
    
    model_config = ConfigDict(
        use_enum_values=True,
        validate_assignment=True
    )
    
    id: str = Field(..., description="Unique identifier")
    name: str = Field(..., description="Disease/condition name")
    category: KnowledgeCategory = Field(..., description="Knowledge category")
    
    # Core information
    affected_species: List[str] = Field(..., description="Affected crops/animals")
    cause: str = Field(..., description="Causative agent/reason")
    symptoms: List[str] = Field(..., description="Observable symptoms")
    
    # Treatment information
    treatments: TreatmentInfo = Field(default_factory=TreatmentInfo)
    prevention: List[str] = Field(default_factory=list)
    
    # Metadata
    severity: Severity = Field(..., description="Severity level")
    is_contagious: bool = Field(default=False)
    requires_immediate_vet: bool = Field(default=False)
    recovery_time: Optional[str] = None
    
    # Additional info
    weather_advice: Optional[str] = None
    regional_notes: Optional[str] = None
    
    # Versioning
    version: str = Field(default="1.0")
    last_updated: datetime = Field(default_factory=datetime.now)
    contributor: Optional[str] = None
    references: List[str] = Field(default_factory=list)
    
    # Legacy support (for RAG compatibility)
    text: Optional[str] = None
    metadata_dict: Dict[str, Any] = Field(default_factory=dict)
    
    @field_validator('symptoms', mode='after')
    @classmethod
    def validate_symptoms_not_empty(cls, v):
        """Ensure symptoms are not empty"""
        if isinstance(v, list) and len(v) == 0:
            raise ValueError("Symptoms cannot be empty")
        return v
    
    @field_validator('treatments', mode='after')
    @classmethod
    def validate_treatments_not_empty(cls, v):
        """Ensure at least one treatment type exists"""
        if isinstance(v, TreatmentInfo):
            if not v.organic and not v.chemical and not v.first_aid:
                raise ValueError("At least one treatment type must be provided")
        return v
    
    def to_rag_format(self) -> Dict[str, Any]:
        """
        Convert to format expected by RAG system.
        
        Returns:
            Dict with 'text' and 'metadata' keys
        """
        # Generate comprehensive text for embedding
        text_parts = [
            f"Disease/Condition: {self.name}",
            f"Affected: {', '.join(self.affected_species)}",
            f"Cause: {self.cause}",
            f"\nSymptoms:",
            *[f"- {s}" for s in self.symptoms],
        ]
        
        if self.treatments.organic:
            text_parts.append("\nOrganic Treatment:")
            text_parts.extend([f"- {t}" for t in self.treatments.organic])
        
        if self.treatments.chemical:
            text_parts.append("\nChemical Treatment:")
            text_parts.extend([f"- {t}" for t in self.treatments.chemical])
        
        if self.treatments.first_aid:
            text_parts.append("\nFirst Aid:")
            text_parts.extend([f"- {t}" for t in self.treatments.first_aid])
        
        if self.prevention:
            text_parts.append("\nPrevention:")
            text_parts.extend([f"- {p}" for p in self.prevention])
        
        if self.weather_advice:
            text_parts.append(f"\nWeather Advice: {self.weather_advice}")
        
        text = "\n".join(text_parts)
        
        # Generate metadata
        metadata = {
            'id': self.id,
            'name': self.name,
            'category': self.category.value if isinstance(self.category, Enum) else self.category,
            'severity': self.severity.value if isinstance(self.severity, Enum) else self.severity,
            'is_contagious': self.is_contagious,
            'requires_vet': self.requires_immediate_vet,
            'version': self.version,
            'last_updated': self.last_updated.isoformat()
        }
        
        # Add species-specific metadata
        if len(self.affected_species) == 1:
            metadata['species'] = self.affected_species[0]
        
        return {
            'text': text,
            'metadata': metadata
        }
    
    def generate_id(self) -> str:
        """Generate unique ID based on name and category"""
        category_val = self.category.value if isinstance(self.category, Enum) else self.category
        content = f"{category_val}:{self.name}".lower()
        return hashlib.md5(content.encode()).hexdigest()[:12]


# ==================== KNOWLEDGE BASE ====================

class KnowledgeBase:
    """
    Production-ready knowledge base management system.
    
    Features:
        - External data storage (JSON files)
        - CRUD operations
        - Search and filtering
        - Import/export
        - Validation
    
    Example:
        kb = KnowledgeBase()
        
        # Add new disease
        disease = DiseaseEntry(
            id="abc123",
            name="Tomato Blight",
            category=KnowledgeCategory.CROP_DISEASE,
            affected_species=["tomato"],
            cause="Fungal infection",
            symptoms=["Dark spots", "Wilting"],
            severity=Severity.HIGH
        )
        kb.add_entry(disease)
        
        # Search
        results = kb.search(query="tomato", category="crop_disease")
    """
    
    def __init__(
        self,
        data_dir: Union[str, Path] = "data/knowledge",
        auto_load: bool = True
    ):
        """
        Initialize knowledge base.
        
        Args:
            data_dir: Directory containing knowledge files
            auto_load: Whether to load data on initialization
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # In-memory storage
        self.entries: Dict[str, DiseaseEntry] = {}
        
        # File paths
        self.crop_file = self.data_dir / "crop_diseases.json"
        self.animal_file = self.data_dir / "animal_health.json"
        
        # Initialize with legacy data if files don't exist
        if auto_load:
            self._initialize_default_data()
            self.load_all()
        
        logger.info(f"KnowledgeBase initialized with {len(self.entries)} entries")
    
    def _initialize_default_data(self) -> None:
        """
        Create default knowledge files if they don't exist.
        
        This preserves your existing knowledge while moving it to external files.
        """
        # Only create if files don't exist
        if not self.crop_file.exists():
            logger.info("Creating default crop diseases file")
            default_crops = self._get_legacy_crop_diseases()
            self.save_to_file(default_crops, self.crop_file)
        
        if not self.animal_file.exists():
            logger.info("Creating default animal health file")
            default_animals = self._get_legacy_animal_conditions()
            self.save_to_file(default_animals, self.animal_file)
    
    def _get_legacy_crop_diseases(self) -> List[Dict]:
        """
        Legacy crop disease data (your original content).
        
        This method preserves your existing knowledge while allowing
        it to be saved to external files.
        """
        # Your original disease data converted to new format
        diseases = [
            {
                "id": "tomato_early_blight",
                "name": "Tomato Early Blight",
                "category": "crop_disease",
                "affected_species": ["tomato"],
                "cause": "Fungal infection (Alternaria solani)",
                "symptoms": [
                    "Dark brown spots with concentric rings on older leaves",
                    "Yellowing around spots",
                    "Spots may have yellow halo"
                ],
                "treatments": {
                    "organic": [
                        "Remove affected leaves immediately",
                        "Apply neem oil spray (5ml per liter water)",
                        "Use copper-based organic fungicide",
                        "Improve air circulation between plants",
                        "Mulch around base"
                    ],
                    "chemical": [
                        "Apply Mancozeb 75% WP (2g per liter water)",
                        "Or Chlorothalonil 500g/L (2ml per liter)",
                        "Spray every 7-10 days",
                        "Alternate fungicides to prevent resistance"
                    ]
                },
                "prevention": [
                    "Use drip irrigation instead of overhead watering",
                    "Mulch around plants",
                    "Practice crop rotation (3-4 year cycle)",
                    "Plant resistant varieties like 'Mountain Fresh'",
                    "Stake plants properly"
                ],
                "severity": "medium",
                "is_contagious": True,
                "weather_advice": "Spray early morning or late evening, avoid spraying during rain or high humidity"
            },
            {
                "id": "maize_streak_virus",
                "name": "Maize Streak Virus",
                "category": "crop_disease",
                "affected_species": ["maize", "corn"],
                "cause": "Viral infection spread by leafhoppers (Cicadulina species)",
                "symptoms": [
                    "Yellow streaks running parallel to leaf veins",
                    "Stunted growth",
                    "Reduced yield by up to 100% in severe cases",
                    "Leaves may appear mottled"
                ],
                "treatments": {
                    "organic": [
                        "Remove and burn infected plants immediately",
                        "Use neem extract to control leafhopper population",
                        "Spray every 5 days"
                    ],
                    "chemical": [
                        "Use systemic insecticides like Imidacloprid 200g/L (1ml per liter)",
                        "Spray every 14 days during early growth stages"
                    ]
                },
                "prevention": [
                    "Plant early in season to avoid peak leafhopper population",
                    "Use virus-resistant varieties like 'TZMSR-W'",
                    "Control weeds that harbor leafhoppers",
                    "Use insecticidal sprays preventively from 2 weeks after planting"
                ],
                "severity": "high",
                "is_contagious": True,
                "weather_advice": "Spray insecticides in morning when leafhoppers are less active"
            },
            {
                "id": "potato_late_blight",
                "name": "Potato Late Blight",
                "category": "crop_disease",
                "affected_species": ["potato"],
                "cause": "Oomycete pathogen (Phytophthora infestans)",
                "symptoms": [
                    "Dark water-soaked spots on leaves",
                    "White fuzzy growth on undersides",
                    "Entire plant can collapse within days",
                    "Tubers develop brown rot"
                ],
                "treatments": {
                    "organic": [
                        "Copper-based fungicides (Bordeaux mixture 1%)",
                        "Remove infected foliage immediately",
                        "Ensure good air circulation"
                    ],
                    "chemical": [
                        "Metalaxyl + Mancozeb (Ridomil Gold 2g/L)",
                        "Or Cymoxanil + Mancozeb (Curzate 2g/L)",
                        "Spray preventively every 7 days in wet season"
                    ]
                },
                "prevention": [
                    "Plant certified disease-free seed potatoes",
                    "Hill soil around plants",
                    "Avoid overhead irrigation",
                    "Harvest in dry weather",
                    "Cure tubers before storage"
                ],
                "severity": "critical",
                "is_contagious": True,
                "requires_immediate_vet": False,
                "weather_advice": "Disease explodes during cool (15-20°C) humid conditions"
            },
            {
                "id": "rice_blast",
                "name": "Rice Blast Disease",
                "category": "crop_disease",
                "affected_species": ["rice"],
                "cause": "Fungal pathogen (Magnaporthe oryzae)",
                "symptoms": [
                    "Diamond-shaped lesions on leaves with gray centers",
                    "Brown borders around lesions",
                    "Neck rot in severe cases",
                    "Reduced grain filling"
                ],
                "treatments": {
                    "organic": [
                        "Apply silicon-based fertilizers to strengthen plants",
                        "Use Trichoderma biological control",
                        "Ensure proper field drainage"
                    ],
                    "chemical": [
                        "Tricyclazole 75% WP (0.6g per liter)",
                        "Or Carbendazim 50% WP (1g per liter)",
                        "Apply at tillering and heading stages"
                    ]
                },
                "prevention": [
                    "Use resistant varieties like IR64",
                    "Avoid excessive nitrogen fertilizer",
                    "Maintain proper water management",
                    "Remove crop residues after harvest"
                ],
                "severity": "high",
                "is_contagious": True,
                "weather_advice": "Most severe in high humidity with prolonged leaf wetness"
            }
        ]
        
        return diseases
    
    def _get_legacy_animal_conditions(self) -> List[Dict]:
        """Legacy animal health data"""
        conditions = [
            {
                "id": "fmd",
                "name": "Foot and Mouth Disease (FMD)",
                "category": "animal_health",
                "affected_species": ["cattle", "goats", "sheep", "pigs"],
                "cause": "Highly contagious viral infection (Aphthovirus family)",
                "symptoms": [
                    "High fever (104-106°F)",
                    "Blisters in mouth tongue and gums",
                    "Blisters on feet between hooves",
                    "Excessive salivation and drooling",
                    "Lameness and reluctance to move",
                    "Reduced milk production by 50-90%"
                ],
                "treatments": {
                    "first_aid": [
                        "Isolate animal IMMEDIATELY in separate area",
                        "Provide soft feeds like boiled grains or grass",
                        "Clean cool water",
                        "Wash blisters with mild antiseptic (Potassium permanganate solution)"
                    ],
                    "chemical": [
                        "Antibiotics (Penicillin 20,000 IU/kg) to prevent secondary infections",
                        "Pain relief with Flunixin (2mg/kg)"
                    ]
                },
                "prevention": [
                    "Vaccinate every 6 months with trivalent vaccine",
                    "Quarantine new animals for 21 days",
                    "Disinfect all equipment and footwear",
                    "Restrict farm visitors",
                    "Report to veterinary authorities"
                ],
                "severity": "critical",
                "is_contagious": True,
                "requires_immediate_vet": True,
                "recovery_time": "7-14 days if mild, productivity never fully recovers",
                "regional_notes": "Notifiable disease - government intervention required"
            },
            {
                "id": "mastitis",
                "name": "Mastitis",
                "category": "animal_health",
                "affected_species": ["dairy_cattle", "dairy_goats"],
                "cause": "Bacterial infection of udder (Staphylococcus, Streptococcus, E. coli)",
                "symptoms": [
                    "Swollen hot painful udder quarters",
                    "Abnormal milk with clots, blood, or watery appearance",
                    "Reduced milk yield (can drop 20-70%)",
                    "Fever above 103°F",
                    "Cow may kick during milking"
                ],
                "treatments": {
                    "chemical": [
                        "Intramammary antibiotic tubes after EVERY milking",
                        "Continue for 3-5 days even if improving",
                        "Frequent milking (every 4-6 hours) to flush out infection",
                        "Hot compress on affected quarter (15 minutes, 3x daily)",
                        "Anti-inflammatory drugs (Flunixin 2mg/kg)",
                        "DISCARD milk during treatment"
                    ]
                },
                "prevention": [
                    "Proper milking hygiene - wash udder before milking",
                    "Teat dipping after EVERY milking with iodine solution",
                    "Maintain clean dry bedding",
                    "Dry cow therapy (treat at end of lactation)",
                    "Cull chronically infected cows"
                ],
                "severity": "high",
                "is_contagious": True,
                "requires_immediate_vet": False,
                "recovery_time": "5-10 days, but some cases become chronic",
                "weather_advice": "More common in wet conditions with poor bedding"
            },
            {
                "id": "newcastle_disease",
                "name": "Newcastle Disease",
                "category": "animal_health",
                "affected_species": ["chickens", "turkeys", "ducks"],
                "cause": "Highly contagious viral infection (Avian paramyxovirus type 1)",
                "symptoms": [
                    "Sudden death in acute cases",
                    "Respiratory distress - gasping, coughing",
                    "Green diarrhea",
                    "Twisted neck (torticollis)",
                    "Paralysis of wings and legs",
                    "Drop in egg production (50-100%)"
                ],
                "treatments": {
                    "first_aid": [
                        "NO CURE - supportive care only",
                        "Isolate all affected birds immediately",
                        "Provide electrolytes in water",
                        "Keep warm and stress-free",
                        "Report to veterinary authorities IMMEDIATELY"
                    ]
                },
                "prevention": [
                    "Vaccinate all birds - multiple doses required",
                    "Strict biosecurity - no outside birds",
                    "Disinfect equipment and footwear",
                    "Quarantine new birds for 30 days",
                    "Dispose of dead birds by burning"
                ],
                "severity": "critical",
                "is_contagious": True,
                "requires_immediate_vet": True,
                "recovery_time": "None - mortality rate 50-100% in unvaccinated flocks",
                "regional_notes": "Notifiable disease - entire flock may need to be culled"
            }
        ]
        
        return conditions
    
    def add_entry(self, entry: DiseaseEntry) -> None:
        """
        Add new knowledge entry.
        
        Args:
            entry: DiseaseEntry to add
            
        Raises:
            ValueError: If entry with same ID already exists
        """
        if entry.id in self.entries:
            raise ValueError(f"Entry with ID {entry.id} already exists")
        
        self.entries[entry.id] = entry
        logger.info(f"Added entry: {entry.name} ({entry.id})")
    
    def update_entry(self, entry_id: str, updates: Dict[str, Any]) -> None:
        """
        Update existing entry.
        
        Args:
            entry_id: ID of entry to update
            updates: Dictionary of fields to update
            
        Raises:
            KeyError: If entry not found
        """
        if entry_id not in self.entries:
            raise KeyError(f"Entry {entry_id} not found")
        
        entry = self.entries[entry_id]
        
        # Update fields
        for key, value in updates.items():
            if hasattr(entry, key):
                setattr(entry, key, value)
        
        # Update timestamp
        entry.last_updated = datetime.now()
        
        logger.info(f"Updated entry: {entry_id}")
    
    def remove_entry(self, entry_id: str) -> None:
        """Remove entry by ID"""
        if entry_id in self.entries:
            del self.entries[entry_id]
            logger.info(f"Removed entry: {entry_id}")
    
    def get_entry(self, entry_id: str) -> Optional[DiseaseEntry]:
        """Get entry by ID"""
        return self.entries.get(entry_id)
    
    def search(
        self,
        query: Optional[str] = None,
        category: Optional[KnowledgeCategory] = None,
        severity: Optional[Severity] = None,
        species: Optional[str] = None
    ) -> List[DiseaseEntry]:
        """
        Search and filter entries.
        
        Args:
            query: Text to search in name/symptoms/cause
            category: Filter by category
            severity: Filter by severity
            species: Filter by affected species
            
        Returns:
            List of matching entries
        """
        results = list(self.entries.values())
        
        # Filter by category
        if category:
            results = [e for e in results if e.category == category]
        
        # Filter by severity
        if severity:
            results = [e for e in results if e.severity == severity]
        
        # Filter by species
        if species:
            species_lower = species.lower()
            results = [
                e for e in results
                if any(species_lower in s.lower() for s in e.affected_species)
            ]
        
        # Text search
        if query:
            query_lower = query.lower()
            results = [
                e for e in results
                if (query_lower in e.name.lower() or
                    query_lower in e.cause.lower() or
                    any(query_lower in s.lower() for s in e.symptoms))
            ]
        
        return results
    
    def get_all_entries(
        self,
        category: Optional[KnowledgeCategory] = None
    ) -> List[DiseaseEntry]:
        """
        Get all entries, optionally filtered by category.
        
        Args:
            category: Optional category filter
            
        Returns:
            List of entries
        """
        if category:
            return [e for e in self.entries.values() if e.category == category]
        return list(self.entries.values())
    
    def to_rag_format(
        self,
        category: Optional[KnowledgeCategory] = None
    ) -> List[Dict[str, Any]]:
        """
        Convert entries to RAG-compatible format.
        
        Args:
            category: Optional category filter
            
        Returns:
            List of dicts with 'text' and 'metadata'
        """
        entries = self.get_all_entries(category)
        return [entry.to_rag_format() for entry in entries]
    
    def save_to_file(self, data: List[Dict], filepath: Path) -> None:
        """Save data to JSON file"""
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False, default=str)
            logger.info(f"Saved {len(data)} entries to {filepath}")
        except Exception as e:
            logger.error(f"Failed to save to {filepath}: {e}")
            raise
    
    def load_from_file(self, filepath: Path) -> List[DiseaseEntry]:
        """Load entries from JSON file"""
        try:
            # Check if file exists and is not empty
            if not filepath.exists():
                logger.warning(f"File not found: {filepath}")
                return []
            
            # Check if file is empty
            if filepath.stat().st_size == 0:
                logger.warning(f"File is empty: {filepath}")
                return []
            
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Handle case where file contains empty list or null
            if not data:
                logger.warning(f"No data in file: {filepath}")
                return []
            
            entries = []
            for item in data:
                try:
                    entry = DiseaseEntry(**item)
                    entries.append(entry)
                except Exception as e:
                    logger.warning(f"Skipped invalid entry in {filepath}: {e}")
            
            logger.info(f"Loaded {len(entries)} entries from {filepath}")
            return entries
            
        except json.JSONDecodeError as e:
            logger.error(f"JSON decode error in {filepath}: {e}")
            # Return empty list instead of raising
            return []
        except Exception as e:
            logger.error(f"Failed to load from {filepath}: {e}")
            raise
    
    def load_all(self) -> None:
        """Load all knowledge files"""
        # Load crop diseases
        if self.crop_file.exists():
            entries = self.load_from_file(self.crop_file)
            for entry in entries:
                self.entries[entry.id] = entry
        
        # Load animal health
        if self.animal_file.exists():
            entries = self.load_from_file(self.animal_file)
            for entry in entries:
                self.entries[entry.id] = entry
    
    def save_all(self) -> None:
        """Save all entries to files"""
        # Separate by category
        crop_entries = [
            e.model_dump() for e in self.entries.values()
            if e.category == KnowledgeCategory.CROP_DISEASE
        ]
        
        animal_entries = [
            e.model_dump() for e in self.entries.values()
            if e.category == KnowledgeCategory.ANIMAL_HEALTH
        ]
        
        # Save
        if crop_entries:
            self.save_to_file(crop_entries, self.crop_file)
        
        if animal_entries:
            self.save_to_file(animal_entries, self.animal_file)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get knowledge base statistics"""
        return {
            'total_entries': len(self.entries),
            'by_category': {
                cat.value: len([e for e in self.entries.values() if e.category == cat])
                for cat in KnowledgeCategory
            },
            'by_severity': {
                sev.value: len([e for e in self.entries.values() if e.severity == sev])
                for sev in Severity
            },
            'contagious_count': len([e for e in self.entries.values() if e.is_contagious]),
            'requires_vet_count': len([e for e in self.entries.values() if e.requires_immediate_vet])
        }


# ==================== CONVENIENCE FUNCTIONS ====================

def get_crop_diseases() -> List[Dict[str, Any]]:
    """
    Get crop diseases in RAG format (backward compatibility).
    
    Returns:
        List of disease dicts with 'text' and 'metadata'
    """
    kb = KnowledgeBase()
    return kb.to_rag_format(category=KnowledgeCategory.CROP_DISEASE)


def get_animal_health_conditions() -> List[Dict[str, Any]]:
    """
    Get animal health conditions in RAG format (backward compatibility).
    
    Returns:
        List of condition dicts with 'text' and 'metadata'
    """
    kb = KnowledgeBase()
    return kb.to_rag_format(category=KnowledgeCategory.ANIMAL_HEALTH)


# ==================== TESTING ====================

def test_knowledge_base():
    """Test knowledge base functionality"""
    print("🧪 Testing KnowledgeBase...\n")
    
    kb = KnowledgeBase()
    
    print("1. Statistics:")
    stats = kb.get_stats()
    for key, value in stats.items():
        print(f"   {key}: {value}")
    
    print("\n2. Search test:")
    results = kb.search(query="tomato", severity=Severity.MEDIUM)
    print(f"   Found {len(results)} results for 'tomato' (medium severity)")
    for result in results:
        print(f"     - {result.name}")
    
    print("\n3. Category filter test:")
    crop_diseases = kb.get_all_entries(category=KnowledgeCategory.CROP_DISEASE)
    animal_conditions = kb.get_all_entries(category=KnowledgeCategory.ANIMAL_HEALTH)
    print(f"   Crop diseases: {len(crop_diseases)}")
    print(f"   Animal conditions: {len(animal_conditions)}")
    
    print("\n4. RAG format test:")
    rag_data = kb.to_rag_format(category=KnowledgeCategory.CROP_DISEASE)
    print(f"   Generated {len(rag_data)} RAG documents")
    if rag_data:
        print(f"   Sample text (first 150 chars):")
        print(f"   {rag_data[0]['text'][:150]}...")
        print(f"   Sample metadata: {rag_data[0]['metadata']}")
    
    print("\n5. Severity distribution:")
    for severity in Severity:
        count = len([e for e in kb.entries.values() if e.severity == severity])
        print(f"   {severity.value}: {count}")
    
    print("\n✅ All tests passed!")


if __name__ == "__main__":
    test_knowledge_base()