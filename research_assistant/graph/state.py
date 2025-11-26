# graph/state.py
from typing import TypedDict, List, Dict, Optional

class ResearchState(TypedDict):
    """State for the research workflow"""
    query: str
    search_results: Optional[List[Dict[str, str]]]
    summary: Optional[str]
    formatted_output: Optional[str]
    pdf_path: Optional[str]
    messages: List[Dict[str, str]]