
from langchain_core.documents import Document

from app.graph.rag_graph import (
    rag_graph,
    route_after_retrieve,
)
from app.graph.nodes import no_context_response


def test_empty_retrieval_routes_to_no_context():
    assert route_after_retrieve({"no_context": True}) == "no_context"


def test_nonempty_retrieval_routes_to_generate():
    assert route_after_retrieve({"no_context": False}) == "generate"


def test_missing_no_context_flag_routes_to_generate():
    assert route_after_retrieve({}) == "generate"


def test_no_context_response_returns_fixed_message():
    result = no_context_response(
        {"question": "What is the project ID?"}
    )

    assert result["answer"] == (
        "I couldn't find relevant information in this knowledge base."
    )


def test_compiled_graph_bypasses_generation_when_retrieval_is_empty(
    monkeypatch,
):
    import app.graph.nodes as nodes

    class EmptyRetriever:
        def invoke(self, query):
            return []

    def unexpected_llm_call(*args, **kwargs):
        raise AssertionError(
            "LLM should not be called when retrieval returns no documents"
        )

    monkeypatch.setattr(
        nodes,
        "get_retriever",
        lambda knowledge_base_id: EmptyRetriever(),
    )
    monkeypatch.setattr(
        nodes,
        "get_llm",
        unexpected_llm_call,
    )

    result = rag_graph.invoke(
        {
            "question": "What is the project ID?",
            "enable_rewrite": False,
            "enable_validation": True,
        }
    )

    assert result["answer"] == (
        "I couldn't find relevant information in this knowledge base."
    )

    executed_nodes = {
        timing["node"]
        for timing in result["node_timings"]
    }

    assert "retrieve" in executed_nodes
    assert "no_context_response" in executed_nodes
    assert "generate" not in executed_nodes
    assert "validate" not in executed_nodes


def test_compiled_graph_generates_answer_when_documents_are_retrieved(
    monkeypatch,
):
    import app.graph.nodes as nodes

    class PopulatedRetriever:
        def invoke(self, query):
            return [
                Document(
                    page_content="The project identifier is DV-7391.",
                    metadata={"source": "test.pdf"},
                )
            ]

    class FakeLLM:
        def invoke(self, prompt):
            assert "DV-7391" in str(prompt)
            return "The project identifier is DV-7391."

    monkeypatch.setattr(
        nodes,
        "get_retriever",
        lambda knowledge_base_id: PopulatedRetriever(),
    )
    monkeypatch.setattr(
        nodes,
        "get_llm",
        lambda model=None: FakeLLM(),
    )

    result = rag_graph.invoke(
        {
            "question": "What is the project identifier?",
            "enable_rewrite": False,
            "enable_validation": False,
        }
    )

    assert result["answer"] == "The project identifier is DV-7391."

    executed_nodes = {
        timing["node"]
        for timing in result["node_timings"]
    }

    assert "retrieve" in executed_nodes
    assert "generate" in executed_nodes
    assert "no_context_response" not in executed_nodes
