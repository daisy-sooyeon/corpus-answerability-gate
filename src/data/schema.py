from typing import List, Optional, Union
from pydantic import BaseModel, Field

class ContextPassage(BaseModel):
    title: str = ""
    text: str
    is_supporting: bool = False

class QASample(BaseModel):
    id: str
    dataset_name: str
    question: str
    answer: Union[str, List[str]]
    context: List[ContextPassage] = Field(default_factory=list)
    
    # Metadata for tracking evaluation
    context_removed: bool = False
    original_context_length: int = 0
    banned_passages: List[str] = Field(default_factory=list)
