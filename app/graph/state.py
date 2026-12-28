from typing import Any, TypedDict, List, NotRequired
from langchain_core.documents import Document


class RAGState(TypedDict):
    question: str
    rewritten_question: str
    documents: List[Document]
    answer: str
    validation: str
    validation_reason: str
    retry_count: int
    selected_docs: list[str]
    node_timings: List[dict[str, Any]]
    enable_validation: bool
    enable_rewrite: bool
    rewrite_cache_hit: bool
    knowledge_base_id: NotRequired[str]
    model: NotRequired[str]
    no_context: NotRequired[bool]
