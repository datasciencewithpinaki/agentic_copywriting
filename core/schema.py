from pydantic import BaseModel, Field
from typing import List, Optional


class ArticlePlan(BaseModel):
	topic: str
	domain: str
	outline: List[str] = Field(default_factory=list)


class ArticleDraft(BaseModel):
	topic: str
	domain: str
	outline: List[str]
	draft_text: str


class ReviewResult(BaseModel):
	issues: List[str] = Field(default_factory=list)
	suggestions: List[str] = Field(default_factory=list)
	score: Optional[float] = None

