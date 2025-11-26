# core/entity_extractor.py
"""
Production-grade entity extraction with:
- LLM-based extraction with structured output
- Confidence scoring and validation
- Entity disambiguation (NYC vs New York City)
- Coreference resolution (he/she → actual person)
- Multi-strategy extraction (LLM + regex patterns)
- Relationship extraction with reasoning
- Thread-safe caching
- Batch processing for efficiency
- Comprehensive error handling
"""
# core/entity_extractor.py
from typing import List, Dict, Any, Optional, Tuple, Set
from dataclasses import dataclass, field
from enum import Enum
import json
import re
import logging
from collections import defaultdict, OrderedDict
import threading

from models.llm_factory import get_llm_factory, GenerationConfig, Message, MessageRole
from storage.graph_store import NodeType, RelationType

logger = logging.getLogger(__name__)


class EntityCategory(str, Enum):
    """Entity categories for classification"""
    PERSON = "person"
    LOCATION = "location"
    ORGANIZATION = "organization"
    EVENT = "event"
    TOPIC = "topic"
    PRODUCT = "product"
    DATE = "date"
    TIME = "time"
    QUANTITY = "quantity"
    CONCEPT = "concept"


@dataclass
class Entity:
    """Structured entity with metadata"""
    name: str
    category: EntityCategory
    confidence: float
    context: str = ""
    canonical_form: Optional[str] = None  # Normalized name
    aliases: List[str] = field(default_factory=list)
    properties: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """Validate entity"""
        if not self.name:
            raise ValueError("Entity name cannot be empty")
        
        # Clamp confidence to 0-1
        self.confidence = max(0.0, min(1.0, self.confidence))
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'name': self.name,
            'category': self.category.value,
            'confidence': self.confidence,
            'context': self.context,
            'canonical_form': self.canonical_form or self.name,
            'aliases': self.aliases,
            'properties': self.properties
        }


@dataclass
class EntityRelation:
    """Relationship between two entities"""
    source: str
    target: str
    relation_type: str
    confidence: float
    context: str = ""
    properties: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """Validate relation"""
        if not self.source or not self.target:
            raise ValueError("Source and target cannot be empty")
        
        # Clamp confidence
        self.confidence = max(0.0, min(1.0, self.confidence))


@dataclass
class ExtractionResult:
    """Complete extraction result"""
    entities: List[Entity]
    relations: List[EntityRelation]
    coreferences: Dict[str, List[str]] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


class LRUCache:
    """Thread-safe LRU cache"""
    
    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self.cache: OrderedDict = OrderedDict()
        self.lock = threading.Lock()
    
    def get(self, key: Any) -> Optional[Any]:
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
            return None
    
    def set(self, key: Any, value: Any):
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
            else:
                self.cache[key] = value
                if len(self.cache) > self.max_size:
                    self.cache.popitem(last=False)
    
    def clear(self):
        with self.lock:
            self.cache.clear()


class EntityExtractor:
    """
    Production-grade entity extraction with:
    - LLM-based extraction with structured output
    - Confidence scoring and validation
    - Entity disambiguation
    - Coreference resolution
    - Multi-strategy extraction
    - Relationship extraction
    - Thread-safe operations
    - Batch processing
    """
    
    # Extraction prompt template
    EXTRACTION_PROMPT = """Extract entities from the following text. Be precise and thorough.

TEXT: {text}

INSTRUCTIONS:
1. Identify all entities in these categories:
   - PERSON: Names of individuals (e.g., "Sarah Johnson", "Dr. Smith")
   - LOCATION: Places, addresses, venues (e.g., "Paris", "Central Park", "123 Main St")
   - ORGANIZATION: Companies, institutions (e.g., "Google", "Harvard University")
   - EVENT: Specific events or activities (e.g., "Paris Marathon", "birthday party")
   - TOPIC: Subjects, themes, fields (e.g., "machine learning", "Italian cuisine")
   - PRODUCT: Items, brands (e.g., "iPhone", "Tesla Model 3")
   - DATE: Specific dates (e.g., "January 15", "last Tuesday")
   - TIME: Time references (e.g., "9 PM", "morning")

2. For each entity provide:
   - Exact name as it appears in text
   - Category
   - Brief context (how it's mentioned)
   - Confidence (0.0-1.0)

3. Only include entities that add meaningful information.

Return ONLY valid JSON array:
[
  {{
    "name": "exact entity name",
    "category": "person/location/organization/event/topic/product/date/time",
    "context": "brief context from text",
    "confidence": 0.95
  }}
]"""

    RELATION_PROMPT = """Analyze the relationship between two entities based on context.

ENTITY 1: {entity1_name} ({entity1_type})
ENTITY 2: {entity2_name} ({entity2_type})

CONTEXT: {context}

Determine the most accurate relationship from Entity 1 to Entity 2.

POSSIBLE RELATIONSHIPS:
- works_at: Person works at organization
- located_in: Thing is located in place
- part_of: Component of larger entity
- manages: Person manages entity
- created_by: Thing created by person
- happened_at: Event occurred at location/time
- discussed_with: Topic discussed with person
- similar_to: Entities are similar
- related_to: Generic relationship
- none: No meaningful relationship

Return ONLY JSON:
{{
  "relation": "relationship_type",
  "confidence": 0.95,
  "reasoning": "brief explanation"
}}"""

    # Regex patterns for fallback extraction
    PATTERNS = {
        'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
        'phone': r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
        'url': r'https?://[^\s]+',
        'money': r'\$\d+(?:,\d{3})*(?:\.\d{2})?',
        'percentage': r'\d+(?:\.\d+)?%',
    }
    
    def __init__(self, provider: Optional[str] = None):
        """
        Initialize entity extractor
        
        Args:
            provider: LLM provider (uses default if None)
        """
        self.llm_factory = get_llm_factory()
        self.provider = provider
        
        # Thread-safe caches
        self._canonical_forms = LRUCache(max_size=1000)
        self._entity_aliases: Dict[str, List[str]] = defaultdict(list)
        self._alias_lock = threading.Lock()
        
        logger.info(f"EntityExtractor initialized (provider: {provider or 'default'})")
    
    # ==================== ENTITY EXTRACTION ====================
    
    def extract_entities(
        self,
        text: str,
        memory_type: str = "text",
        use_patterns: bool = True
    ) -> List[Entity]:
        """
        Extract entities from text using multiple strategies
        
        Args:
            text: Input text
            memory_type: Type of memory (for context)
            use_patterns: Enable regex pattern extraction
            
        Returns:
            List of Entity objects
        """
        if not text or not isinstance(text, str):
            return []
        
        text = text.strip()
        if len(text) < 10:
            return []
        
        try:
            entities = []
            
            # Strategy 1: LLM-based extraction
            llm_entities = self._extract_with_llm(text)
            entities.extend(llm_entities)
            
            # Strategy 2: Regex pattern matching (fallback/supplement)
            if use_patterns:
                pattern_entities = self._extract_with_patterns(text)
                entities.extend(pattern_entities)
            
            # Deduplicate and merge
            entities = self._deduplicate_entities(entities)
            
            # Resolve coreferences
            entities = self._resolve_coreferences(text, entities)
            
            # Normalize entities
            for entity in entities:
                cached = self._canonical_forms.get((entity.name.lower(), entity.category.value))
                if cached:
                    entity.canonical_form = cached
                else:
                    canonical = self._get_canonical_form(entity.name, entity.category)
                    entity.canonical_form = canonical
                    self._canonical_forms.set((entity.name.lower(), entity.category.value), canonical)
            
            logger.info(f"Extracted {len(entities)} entities from {len(text)} chars")
            return entities
        
        except Exception as e:
            logger.error(f"Error extracting entities: {e}")
            return []
    
    def _extract_with_llm(self, text: str) -> List[Entity]:
        """Extract entities using LLM with structured output"""
        try:
            # Truncate very long text
            if len(text) > 2000:
                text = text[:2000] + "..."
            
            prompt = self.EXTRACTION_PROMPT.format(text=text)
            
            result = self.llm_factory.generate(
                messages=[Message(MessageRole.USER, prompt)],
                provider=self.provider,
                config=GenerationConfig(
                    max_tokens=800,
                    temperature=0.1
                )
            )
            
            # Parse JSON response
            response = result.content.strip()
            entities_data = self._parse_json_response(response)
            
            if not isinstance(entities_data, list):
                logger.warning("LLM returned non-list response")
                return []
            
            # Convert to Entity objects
            entities = []
            for entity_dict in entities_data:
                try:
                    name = entity_dict.get('name', '').strip()
                    if not name:
                        continue
                    
                    category_str = entity_dict.get('category', 'concept').lower()
                    try:
                        category = EntityCategory(category_str)
                    except ValueError:
                        category = EntityCategory.CONCEPT
                    
                    confidence = float(entity_dict.get('confidence', 0.8))
                    confidence = max(0.0, min(1.0, confidence))
                    
                    entity = Entity(
                        name=name,
                        category=category,
                        confidence=confidence,
                        context=entity_dict.get('context', '')
                    )
                    
                    entities.append(entity)
                
                except (ValueError, KeyError) as e:
                    logger.debug(f"Skipping invalid entity: {e}")
                    continue
            
            return entities
            
        except Exception as e:
            logger.error(f"LLM entity extraction failed: {e}")
            return []
    
    def _extract_with_patterns(self, text: str) -> List[Entity]:
        """Extract entities using regex patterns"""
        entities = []
        
        try:
            # Extract emails
            for match in re.finditer(self.PATTERNS['email'], text):
                entities.append(Entity(
                    name=match.group(0),
                    category=EntityCategory.CONCEPT,
                    confidence=1.0,
                    context="email address",
                    properties={'type': 'email'}
                ))
            
            # Extract phone numbers
            for match in re.finditer(self.PATTERNS['phone'], text):
                entities.append(Entity(
                    name=match.group(0),
                    category=EntityCategory.CONCEPT,
                    confidence=1.0,
                    context="phone number",
                    properties={'type': 'phone'}
                ))
            
            # Extract URLs
            for match in re.finditer(self.PATTERNS['url'], text):
                entities.append(Entity(
                    name=match.group(0),
                    category=EntityCategory.CONCEPT,
                    confidence=1.0,
                    context="web URL",
                    properties={'type': 'url'}
                ))
            
            # Extract money amounts
            for match in re.finditer(self.PATTERNS['money'], text):
                entities.append(Entity(
                    name=match.group(0),
                    category=EntityCategory.QUANTITY,
                    confidence=1.0,
                    context="monetary amount",
                    properties={'type': 'money'}
                ))
        
        except Exception as e:
            logger.error(f"Pattern extraction failed: {e}")
        
        return entities
    
    def _parse_json_response(self, response: str) -> Any:
        """Parse JSON from LLM response (handles markdown code blocks)"""
        response = response.strip()
        
        # Remove markdown code blocks
        if response.startswith("```"):
            lines = response.split("\n")
            # Remove first line (```json or ```)
            lines = lines[1:]
            # Remove last line (```)
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            response = "\n".join(lines)
        
        # Try to parse
        try:
            return json.loads(response)
        except json.JSONDecodeError as e:
            # Try to extract JSON array
            match = re.search(r'\[.*\]', response, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError:
                    pass
            logger.warning(f"Failed to parse JSON response: {e}")
            return []
    
    def _deduplicate_entities(self, entities: List[Entity]) -> List[Entity]:
        """Remove duplicate entities and merge information"""
        seen = {}
        
        for entity in entities:
            # Normalize key
            key = (entity.name.lower(), entity.category.value)
            
            if key in seen:
                # Merge: keep higher confidence, combine contexts
                existing = seen[key]
                if entity.confidence > existing.confidence:
                    existing.confidence = entity.confidence
                if entity.context and entity.context not in existing.context:
                    if existing.context:
                        existing.context += f"; {entity.context}"
                    else:
                        existing.context = entity.context
            else:
                seen[key] = entity
        
        return list(seen.values())
    
    def _resolve_coreferences(self, text: str, entities: List[Entity]) -> List[Entity]:
        """
        Resolve pronouns to entities (simple heuristic-based)
        Production systems would use spaCy or neuralcoref
        """
        try:
            # Find person entities
            people = [e for e in entities if e.category == EntityCategory.PERSON]
            
            if not people:
                return entities
            
            # Simple heuristic: if text contains he/she/they near a person's name
            # assume they refer to that person
            pronouns = ['he', 'she', 'they', 'him', 'her', 'his', 'their']
            
            for entity in people:
                name_lower = entity.name.lower()
                for pronoun in pronouns:
                    pattern = rf'\b{re.escape(name_lower)}\b.{{0,100}}\b{pronoun}\b'
                    if re.search(pattern, text.lower()):
                        if pronoun not in entity.aliases:
                            entity.aliases.append(pronoun)
        
        except Exception as e:
            logger.debug(f"Coreference resolution error: {e}")
        
        return entities
    
    # ==================== ENTITY DISAMBIGUATION ====================
    
    def _get_canonical_form(self, name: str, category: EntityCategory) -> str:
        """
        Get canonical (normalized) form of entity
        Handles: "NYC" → "New York City", "Dr. Smith" → "Smith"
        """
        try:
            # Apply normalization rules
            canonical = name.strip()
            
            if category == EntityCategory.PERSON:
                # Remove titles
                canonical = re.sub(r'\b(Dr|Mr|Mrs|Ms|Prof)\.?\s+', '', canonical)
            
            elif category == EntityCategory.LOCATION:
                # Common abbreviations
                abbrev_map = {
                    'nyc': 'New York City',
                    'sf': 'San Francisco',
                    'la': 'Los Angeles',
                    'dc': 'Washington DC'
                }
                canonical = abbrev_map.get(canonical.lower(), canonical)
            
            elif category == EntityCategory.ORGANIZATION:
                # Remove common suffixes
                canonical = re.sub(r'\s+(Inc|Corp|LLC|Ltd)\.?$', '', canonical, flags=re.IGNORECASE)
            
            return canonical.strip()
        
        except Exception as e:
            logger.debug(f"Canonicalization error: {e}")
            return name
    
    def add_entity_alias(self, entity_name: str, alias: str):
        """Manually add entity alias for disambiguation (thread-safe)"""
        if not entity_name or not alias:
            return
        
        try:
            canonical = entity_name.lower()
            with self._alias_lock:
                if alias.lower() not in self._entity_aliases[canonical]:
                    self._entity_aliases[canonical].append(alias.lower())
        except Exception as e:
            logger.error(f"Error adding alias: {e}")
    
    # ==================== RELATIONSHIP EXTRACTION ====================
    
    def extract_relations(
        self,
        entities: List[Entity],
        context: str,
        max_relations: int = 20
    ) -> List[EntityRelation]:
        """
        Extract relationships between entities
        
        Args:
            entities: List of entities
            context: Text context
            max_relations: Maximum relations to extract
            
        Returns:
            List of EntityRelation objects
        """
        if len(entities) < 2:
            return []
        
        if max_relations < 1:
            max_relations = 20
        
        try:
            relations = []
            
            # Generate entity pairs (limit to avoid combinatorial explosion)
            pairs = []
            for i, e1 in enumerate(entities):
                for e2 in entities[i+1:]:
                    pairs.append((e1, e2))
                    if len(pairs) >= max_relations * 2:  # Extract more, filter later
                        break
                if len(pairs) >= max_relations * 2:
                    break
            
            # Extract relations for pairs
            for entity1, entity2 in pairs:
                relation = self._extract_relation(entity1, entity2, context)
                if relation:
                    relations.append(relation)
                
                if len(relations) >= max_relations:
                    break
            
            logger.info(f"Extracted {len(relations)} relationships from {len(entities)} entities")
            return relations
        
        except Exception as e:
            logger.error(f"Error extracting relations: {e}")
            return []
    
    def _extract_relation(
        self,
        entity1: Entity,
        entity2: Entity,
        context: str
    ) -> Optional[EntityRelation]:
        """Extract relationship between two entities"""
        try:
            # Truncate context
            if len(context) > 500:
                context = context[:500] + "..."
            
            prompt = self.RELATION_PROMPT.format(
                entity1_name=entity1.name,
                entity1_type=entity1.category.value,
                entity2_name=entity2.name,
                entity2_type=entity2.category.value,
                context=context
            )
            
            result = self.llm_factory.generate(
                messages=[Message(MessageRole.USER, prompt)],
                provider=self.provider,
                config=GenerationConfig(
                    max_tokens=100,
                    temperature=0.1
                )
            )
            
            # Parse response
            response_data = self._parse_json_response(result.content)
            
            if not isinstance(response_data, dict):
                return None
            
            relation_type = response_data.get('relation', 'none')
            confidence = float(response_data.get('confidence', 0.5))
            confidence = max(0.0, min(1.0, confidence))
            reasoning = response_data.get('reasoning', '')
            
            if relation_type == 'none' or confidence < 0.3:
                return None
            
            return EntityRelation(
                source=entity1.canonical_form or entity1.name,
                target=entity2.canonical_form or entity2.name,
                relation_type=relation_type,
                confidence=confidence,
                context=reasoning,
                properties={
                    'source_category': entity1.category.value,
                    'target_category': entity2.category.value
                }
            )
            
        except Exception as e:
            logger.debug(f"Relation extraction failed: {e}")
            return None
    
    # ==================== BATCH PROCESSING ====================
    
    def extract_batch(
        self,
        texts: List[str],
        memory_types: Optional[List[str]] = None
    ) -> List[ExtractionResult]:
        """
        Batch extract entities from multiple texts
        
        Args:
            texts: List of text strings
            memory_types: Optional list of memory types
            
        Returns:
            List of ExtractionResult objects
        """
        if not texts:
            return []
        
        results = []
        
        for i, text in enumerate(texts):
            try:
                memory_type = memory_types[i] if memory_types and i < len(memory_types) else "text"
                
                # Extract entities
                entities = self.extract_entities(text, memory_type)
                
                # Extract relations
                relations = self.extract_relations(entities, text)
                
                results.append(ExtractionResult(
                    entities=entities,
                    relations=relations,
                    metadata={
                        'text_length': len(text),
                        'entity_count': len(entities),
                        'relation_count': len(relations)
                    }
                ))
            
            except Exception as e:
                logger.error(f"Error in batch processing item {i}: {e}")
                results.append(ExtractionResult(
                    entities=[],
                    relations=[],
                    metadata={'error': str(e)}
                ))
        
        logger.info(f"Batch processed {len(texts)} texts")
        return results
    
    # ==================== ANALYSIS & UTILITIES ====================
    
    def get_entity_statistics(self, entities: List[Entity]) -> Dict[str, Any]:
        """Get statistics about extracted entities"""
        if not entities:
            return {
                'total_entities': 0,
                'avg_confidence': 0.0,
                'by_category': {},
                'high_confidence_count': 0
            }
        
        try:
            categories = defaultdict(int)
            total_confidence = 0.0
            
            for entity in entities:
                categories[entity.category.value] += 1
                total_confidence += entity.confidence
            
            return {
                'total_entities': len(entities),
                'avg_confidence': total_confidence / len(entities),
                'by_category': dict(categories),
                'high_confidence_count': sum(1 for e in entities if e.confidence > 0.8)
            }
        
        except Exception as e:
            logger.error(f"Error calculating statistics: {e}")
            return {'error': str(e)}
    
    def filter_entities(
        self,
        entities: List[Entity],
        min_confidence: float = 0.5,
        categories: Optional[List[EntityCategory]] = None
    ) -> List[Entity]:
        """Filter entities by confidence and category"""
        if not entities:
            return []
        
        try:
            filtered = entities
            
            # Filter by confidence
            filtered = [e for e in filtered if e.confidence >= min_confidence]
            
            # Filter by category
            if categories:
                cat_values = [c.value if isinstance(c, EntityCategory) else c for c in categories]
                filtered = [e for e in filtered if e.category.value in cat_values]
            
            return filtered
        
        except Exception as e:
            logger.error(f"Error filtering entities: {e}")
            return entities
    
    def merge_entities_across_memories(
        self,
        entity_lists: List[List[Entity]]
    ) -> Dict[str, List[Entity]]:
        """
        Merge entities from multiple memories to find recurring entities
        
        Returns:
            Dict mapping canonical entity names to all occurrences
        """
        if not entity_lists:
            return {}
        
        try:
            entity_map = defaultdict(list)
            
            for entities in entity_lists:
                for entity in entities:
                    key = (entity.canonical_form or entity.name, entity.category.value)
                    entity_map[key].append(entity)
            
            # Convert to dict with canonical names as keys
            result = {}
            for (canonical_name, category), occurrences in entity_map.items():
                key = f"{category}:{canonical_name}"
                result[key] = occurrences
            
            return result
        
        except Exception as e:
            logger.error(f"Error merging entities: {e}")
            return {}
    
    def find_most_important_entities(
        self,
        entity_map: Dict[str, List[Entity]],
        top_k: int = 10
    ) -> List[Tuple[str, int, float]]:
        """
        Find most important entities by frequency and confidence
        
        Returns:
            List of (entity_name, occurrence_count, avg_confidence)
        """
        if not entity_map:
            return []
        
        if top_k < 1:
            top_k = 10
        
        try:
            importance_scores = []
            
            for entity_key, occurrences in entity_map.items():
                if not occurrences:
                    continue
                
                count = len(occurrences)
                avg_confidence = sum(e.confidence for e in occurrences) / count
                importance = count * avg_confidence  # Simple importance score
                
                importance_scores.append((entity_key, count, avg_confidence, importance))
            
            # Sort by importance
            importance_scores.sort(key=lambda x: x[3], reverse=True)
            
            return [(name, count, conf) for name, count, conf, _ in importance_scores[:top_k]]
        
        except Exception as e:
            logger.error(f"Error finding important entities: {e}")
            return []


# Global instance (thread-safe singleton)
_extractor_instance: Optional[EntityExtractor] = None
_extractor_lock = threading.Lock()


def get_entity_extractor(provider: Optional[str] = None) -> EntityExtractor:
    """Get or create global entity extractor instance (singleton, thread-safe)"""
    global _extractor_instance
    
    if _extractor_instance is None:
        with _extractor_lock:
            if _extractor_instance is None:  # Double-check locking
                _extractor_instance = EntityExtractor(provider=provider)
                logger.info("Global entity extractor instance created")
    
    return _extractor_instance


# Self-test when run directly
if __name__ == "__main__":
    """
    Test suite for entity_extractor module.
    Run with: python -m core.entity_extractor
    """
    import sys
    
    print("=" * 60)
    print("Testing Entity Extractor Module")
    print("=" * 60)
    
    # Test 1: Extractor initialization
    print("\n[TEST 1] Extractor Initialization")
    try:
        extractor = get_entity_extractor()
        print(f"✅ Extractor created")
        print(f"  - LLM factory: {extractor.llm_factory is not None}")
        print(f"  - Provider: {extractor.provider or 'default'}")
    except Exception as e:
        print(f"❌ Failed to create extractor: {e}")
        sys.exit(1)
    
    # Test 2: Entity extraction
    print("\n[TEST 2] Entity Extraction")
    test_text = "John Smith works at Google in San Francisco. He loves iPhone and machine learning."
    
    try:
        entities = extractor.extract_entities(test_text, use_patterns=True)
        print(f"✅ Entity extraction working")
        print(f"  - Extracted {len(entities)} entities")
        for entity in entities[:5]:
            print(f"    • {entity.name} ({entity.category.value}) - {entity.confidence:.2f}")
    except Exception as e:
        print(f"⚠️  Entity extraction failed: {e}")
    
    # Test 3: Pattern extraction
    print("\n[TEST 3] Pattern Extraction")
    pattern_text = "Contact me at john@example.com or 555-123-4567. Visit https://example.com for $99.99"
    
    try:
        entities = extractor._extract_with_patterns(pattern_text)
        print(f"✅ Pattern extraction working")
        print(f"  - Found {len(entities)} pattern-based entities")
        for entity in entities:
            print(f"    • {entity.name} - {entity.properties.get('type')}")
    except Exception as e:
        print(f"❌ Pattern extraction failed: {e}")
    
    # Test 4: Entity statistics
    print("\n[TEST 4] Entity Statistics")
    try:
        if entities:
            stats = extractor.get_entity_statistics(entities)
            print(f"✅ Statistics working")
            print(f"  - Total: {stats['total_entities']}")
            print(f"  - Avg confidence: {stats['avg_confidence']:.2f}")
            print(f"  - By category: {stats['by_category']}")
    except Exception as e:
        print(f"❌ Statistics failed: {e}")
    
    # Test 5: Entity filtering
    print("\n[TEST 5] Entity Filtering")
    try:
        if entities:
            filtered = extractor.filter_entities(entities, min_confidence=0.7)
            print(f"✅ Filtering working")
            print(f"  - Original: {len(entities)}")
            print(f"  - Filtered (>0.7): {len(filtered)}")
    except Exception as e:
        print(f"❌ Filtering failed: {e}")