"""Build the ingestion graph; errors route to status handling."""

from langgraph.graph import END, StateGraph

from app.ingestion.nodes import (
    WorkerGraphState,
    chunk_node,
    embed_upsert_node,
    extract_pdf_node,
    fetch_file_node,
    mark_done_node,
    route_after_node,
)

# SQS visibility timeout handles retries across process restarts.
_workflow = StateGraph(WorkerGraphState)
_workflow.add_node("fetch_file", fetch_file_node)
_workflow.add_node("extract_pdf", extract_pdf_node)
_workflow.add_node("chunk", chunk_node)
_workflow.add_node("embed_upsert", embed_upsert_node)
_workflow.add_node("mark_done", mark_done_node)

_workflow.set_entry_point("fetch_file")
_workflow.add_conditional_edges(
    "fetch_file", route_after_node, {"ok": "extract_pdf", "error": "mark_done"}
)
_workflow.add_conditional_edges(
    "extract_pdf", route_after_node, {"ok": "chunk", "error": "mark_done"}
)
_workflow.add_conditional_edges(
    "chunk", route_after_node, {"ok": "embed_upsert", "error": "mark_done"}
)
_workflow.add_edge("embed_upsert", "mark_done")
_workflow.add_edge("mark_done", END)

worker_agent = _workflow.compile()
