"""MCP tools: the guideline store (RAG) and organization standards as guidelines."""

import re
from collections import Counter

from ..app import _format_standard, _standards, _tool, expand_query
from ..ingest_rag import COLLECTION_NAME, STORE_PATH, ensure_seeded, get_collection
from ..ingest_rag import similarity_from_distance as ingest_rag_similarity


@_tool("read")
def query_rag_guidelines(query: str, category: str = "", n_results: int = 3) -> str:
    """
    Query the guidelines: the RAG vector database (built-in and ingested documents) plus
    the active modernization standards (rule packs) of this workspace and user.

    Args:
        query:     Natural language query or code snippet to match against guidelines.
        category:  Optional filter, e.g. 'python', 'typescript', 'security', 'clean_code',
                   or a custom category used by ingested documents or rule packs.
        n_results: Number of top results to return (default 3, max 10).
    """
    try:
        n_results = max(1, min(n_results, 10))
        expanded = f"{query} {expand_query(query)}"
        try:
            std_hits = _standards().search(expanded, n_results, category.strip().lower())
        except Exception:
            std_hits = []

        try:
            collection = ensure_seeded()
            where_filter = {"category": {"$eq": category.strip()}} if category.strip() else None
            results = collection.query(
                query_texts=[f"{query} {expand_query(query)}"],
                n_results=n_results,
                where=where_filter,
                include=["documents", "metadatas", "distances"]
            )

            docs = results.get("documents", [[]])[0]
            metas = results.get("metadatas", [[]])[0]
            dists = results.get("distances", [[]])[0]

            scored = [(score, _format_standard(rule, score)) for score, rule in std_hits]
            for doc, meta, dist in zip(docs, metas, dists):
                score = round(ingest_rag_similarity(dist), 3) if dist is not None else 0.0
                title = meta.get("title", "Guideline")
                cat = meta.get("category", "")
                scored.append((score, f"### [{cat}] {title} (relevance: {score})\n\n{doc}"))
            if scored:
                header = f"## RAG Guidelines - Query: `{query}`"
                if category.strip():
                    header += f" | Category: `{category.strip()}`"
                sections = [text for _, text in sorted(scored, key=lambda t: -t[0])[:n_results]]
                return header + "\n\n" + "\n\n---\n\n".join(sections)
        except Exception:
            pass  # vector store unavailable: fall through to the built-in rules
        if std_hits:
            return f"## Organization Standards - Query: `{query}`\n\n" + "\n\n---\n\n".join(
                _format_standard(rule, score) for score, rule in std_hits)

        # Fallback when the vector store cannot be used
        default_rules = [
            "### Novus Rule #1: Explicit Typing & Modern Constructs",
            "- Always add type hints (Python 3.10+ syntax / TypeScript strict mode).",
            "- Replace obsolete libraries (e.g. urllib2 -> httpx/requests, ES5 var -> const/let).",
            "",
            "### Novus Rule #2: Security & Error Handling",
            "- Enforce strict parameter validation (Pydantic / Zod models).",
            "- Do not suppress raw exceptions without logging or structural recovery.",
            "",
            "### Novus Rule #3: Logical & Test Parity",
            "- Code transformations must strictly preserve logical parity.",
            "- Ensure deterministic behavior and full backward compatibility in function interfaces."
        ]
        return f"Query: '{query}'\nMatched Compliance Guidelines (fallback):\n" + "\n".join(default_rules)
    except Exception as e:
        return f"Error querying RAG guidelines: {e!s}"


@_tool("read")
def search_rag_by_id(document_id: str) -> str:
    """
    Retrieve a specific modernization guideline document directly by its ID.

    Args:
        document_id: Unique document ID (e.g. 'py-001', 'sec-001') or a standard's rule id.
    """
    try:
        if not document_id.strip():
            return "Error: document_id cannot be empty."
        rule = _standards().get(document_id.strip())
        if rule is not None:
            return _format_standard(rule)

        collection = ensure_seeded()

        res = collection.get(ids=[document_id.strip()], include=["documents", "metadatas"])
        docs = res.get("documents", [])
        metas = res.get("metadatas", [])

        if not docs:
            return f"Error: Document with ID '{document_id}' was not found in the RAG database."

        doc = docs[0]
        meta = metas[0] if metas else {}
        title = meta.get("title", "Guideline")
        cat = meta.get("category", "")

        return f"## RAG Guideline `{document_id}`: [{cat}] {title}\n\n{doc}"
    except Exception as e:
        return f"Error searching RAG document by ID '{document_id}': {e!s}"


@_tool("read")
def get_rag_stats() -> str:
    """
    Returns diagnostic statistics and status overview of the local RAG vector database.
    """
    try:
        store_path = STORE_PATH
        try:
            collection = ensure_seeded()
            count = collection.count()
            all_res = collection.get(include=["metadatas"])
            metas = all_res.get("metadatas", [])
            categories = Counter(m.get("category", "unknown") for m in metas)

            cat_str = "\n".join(f"  - `{cat}`: {num} documents" for cat, num in categories.items())
            active = _standards()
            std_str = (f"- **Organization Standards**: {len(active.rules)} rule(s) from {len(active.packs)} pack(s) "
                       f"(see `list_modernization_standards`)\n")
            return (
                f"## NovusPipeline RAG Database Overview\n\n"
                f"- **Status**: Operational\n"
                f"- **Storage Path**: `{store_path}`\n"
                f"- **Collection Name**: `{COLLECTION_NAME}`\n"
                f"- **Total Guidelines**: {count}\n"
                f"- **Category Breakdown**:\n{cat_str}\n"
                + std_str
            )
        except Exception as e:
            return f"RAG Status: Collection '{COLLECTION_NAME}' error: {e!s}"
    except Exception as e:
        return f"Error fetching RAG stats: {e!s}"


@_tool("write")
def ingest_rag_document(document_id: str, title: str, category: str, content: str) -> str:
    """
    Dynamically ingest a custom document into the RAG vector database.

    Args:
        document_id: Unique identifier for this document (e.g. 'py-custom-001').
        title:       Human-readable title for the guideline.
        category:    Category tag: 'python', 'typescript', 'security', 'clean_code', or your own
                     (e.g. 'fintech', 'healthcare'); lowercase letters, digits, '_' and '-'.
        content:     Full text content of the guideline or document to embed and store.

    Re-ingesting an existing id (including a built-in one such as 'py-002') replaces it, which
    is how guidelines are modified. Guidelines advise; to detect, fix or block violations,
    add a rule with `add_modernization_rule`.
    """
    try:
        if not document_id.strip():
            return "Error: document_id cannot be empty."
        if not content.strip():
            return "Error: content cannot be empty."
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", category.strip()):
            return (f"Error: category must be a lowercase slug (letters, digits, '_', '-'), e.g. 'python' or "
                    f"'fintech'. Got: '{category}'.")

        collection = get_collection(create=True)
        collection.upsert(
            documents=[content.strip()],
            metadatas=[{"title": title.strip(), "category": category.strip()}],
            ids=[document_id.strip()]
        )
        return (
            f"Successfully ingested document '{document_id}' into the RAG database.\n"
            f"Title: {title}\n"
            f"Category: {category}\n"
            f"Content length: {len(content)} characters."
        )
    except Exception as e:
        return f"Error ingesting document into RAG: {e!s}"


@_tool("destructive")
def remove_rag_document(document_id: str) -> str:
    """
    Deletes one guideline from the RAG vector database (built-in ones come back with
    `reset_rag_database`). Rules from rule packs are removed with `remove_modernization_rule`.

    Args:
        document_id: Id of the document to delete (e.g. 'py-custom-001').
    """
    try:
        collection = ensure_seeded()
        if not collection.get(ids=[document_id.strip()])["ids"]:
            return f"Error: Document with ID '{document_id}' was not found in the RAG database."
        collection.delete(ids=[document_id.strip()])
        return f"Removed document '{document_id}' from the RAG database."
    except Exception as e:
        return f"Error removing RAG document: {e}"


@_tool("destructive")
def reset_rag_database() -> str:
    """
    Programmatically resets and re-seeds the local RAG database with core enterprise guidelines.
    """
    try:
        from ..ingest_rag import seed_rag_database
        seed_rag_database(reset=True)
        return "Successfully reset and re-seeded the RAG vector database."
    except Exception as e:
        return f"Error resetting RAG database: {e!s}"
