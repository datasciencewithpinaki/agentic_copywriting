"""User-defined tools for the agentic copywriting project.

This module provides pure-Python UDFs (check_domain, plan_outline, write_draft,
review_draft, finalize_draft) and helper functions to create LangChain Tool
wrappers and a lightweight LangGraph adapter (if langgraph is installed).

Tools are implemented to work without an LLM (placeholders) so the pipeline
can be exercised in environments without an LLM running.
"""
from typing import List, Dict, Any, Optional, Tuple
import json
import importlib

from core.schema import ArticlePlan, ArticleDraft, ReviewResult


# Configurable domain -> keywords map
ALLOWED_DOMAINS: Dict[str, List[str]] = {
    "ecommerce": ["shop", "product", "checkout", "sales", "marketplace"],
    "data_science": ["machine learning", "data", "model", "analysis", "python"],
    "marketing": ["seo", "campaign", "branding", "conversion", "ads"],
}


def check_domain_membership(topic: str, domain: str, allowed: Optional[Dict[str, List[str]]] = None) -> Tuple[bool, str]:
    """Lightweight keyword check that topic belongs to the domain.

    Returns (ok, message).
    """
    if allowed is None:
        allowed = ALLOWED_DOMAINS

    domain = domain.lower().strip()
    topic_lower = topic.lower()

    if domain not in allowed:
        return False, f"Unknown domain '{domain}'. Allowed domains: {', '.join(sorted(allowed.keys()))}"

    keywords = allowed[domain]
    if any(kw in topic_lower for kw in keywords) or domain.replace("_", " ") in topic_lower:
        return True, f"Topic looks relevant to domain '{domain}'."

    suggestion = ", ".join(keywords[:5])
    return False, f"Topic does not appear strongly related to '{domain}'. Consider including terms like: {suggestion}"


def plan_outline(topic: str, domain: str, max_sections: int = 6) -> ArticlePlan:
    """Create a simple outline for the article using deterministic heuristics.

    Returns an ArticlePlan Pydantic model.
    """
    base_headings = [
        "Introduction",
        "What is {topic_summary}",
        "Why it matters",
        "How to get started",
        "Common pitfalls",
        "Conclusion",
    ]

    topic_summary = topic.title()
    outline = [h.format(topic_summary=topic_summary) for h in base_headings[:max_sections]]

    return ArticlePlan(topic=topic, domain=domain, outline=outline)


def _call_llm(llm, prompt: str) -> str:
    """Best-effort call helper for different LangChain LLM wrappers.

    If llm is None, returns a placeholder string so the pipeline can run without an LLM.
    """
    if llm is None:
        return f"[LLM not available] Placeholder for prompt: {prompt[:200]}..."

    # try several common LangChain interfaces
    try:
        out = llm(prompt)
        if isinstance(out, str):
            return out
        # LangChain generation objects may differ; try to pull text
        if hasattr(out, "generations"):
            gens = out.generations
            if isinstance(gens, list) and len(gens):
                first = gens[0]
                if isinstance(first, list) and len(first) and hasattr(first[0], "text"):
                    return first[0].text
                if hasattr(first, "text"):
                    return first.text
    except Exception:
        pass

    try:
        gen = llm.generate([prompt])
        if hasattr(gen, "generations"):
            gens = gen.generations
            if isinstance(gens, list) and len(gens) and hasattr(gens[0][0], "text"):
                return gens[0][0].text
    except Exception:
        pass

    try:
        if hasattr(llm, "chat"):
            res = llm.chat([{"role": "user", "content": prompt}])
            # if chat returns text directly
            if isinstance(res, str):
                return res
            if hasattr(res, "content"):
                return res.content
    except Exception:
        pass

    return f"[LLM failed] Could not generate text for prompt: {prompt[:200]}..."


def write_draft(topic: str, domain: str, outline: List[str], llm=None, tone: str = "Informative", target_words: int = 800) -> ArticleDraft:
    """Expand the outline into a draft. Uses llm when available, otherwise returns a placeholder draft.
    """
    prompt_intro = (
        f"Write a {tone} Medium-style article of approximately {target_words} words on the topic '{topic}'.\n"
        "Use the outline and produce markdown with headings for each section.\n\n"
    )

    outline_text = "\n".join(f"- {i+1}. {h}" for i, h in enumerate(outline))
    prompt = prompt_intro + outline_text + "\n\nWrite the article now:\n"

    generated = _call_llm(llm, prompt)

    draft_text = generated
    # rough safeguard: ensure each heading appears as a markdown H2
    for h in outline:
        if h not in draft_text:
            draft_text = draft_text.replace(outline[0], f"## {outline[0]}") if outline else draft_text

    return ArticleDraft(topic=topic, domain=domain, outline=outline, draft_text=draft_text)


def review_draft(draft_text: str, llm=None) -> ReviewResult:
    """Review the draft via LLM or heuristics and return a ReviewResult.
    """
    prompt = (
        "Review the article draft and return JSON with keys: issues (list), suggestions (list), score (0-1).\n\n"
        f"Draft:\n{draft_text[:4000]}"
    )

    response = _call_llm(llm, prompt)

    try:
        payload = json.loads(response)
        return ReviewResult(issues=payload.get("issues", []), suggestions=payload.get("suggestions", []), score=payload.get("score"))
    except Exception:
        issues = []
        if len(draft_text) < 300:
            issues.append("Draft is very short")
        if draft_text.count("\n") < 6:
            issues.append("Not enough structure / headings")
        suggestions = ["Expand each section with examples", "Add links to authoritative sources"]
        score = 0.5 if not issues else 0.3
        return ReviewResult(issues=issues, suggestions=suggestions, score=score)


def finalize_draft(draft_text: str, review: ReviewResult, llm=None) -> str:
    """Produce a final article, attempting to incorporate suggestions.

    If llm is missing, append editorial checklist as fallback.
    """
    if llm:
        prompt = (
            "Using the draft and reviewer suggestions, produce a final Medium-ready markdown article.\n\n"
            f"Reviewer:\n{json.dumps(review.dict(), indent=2)}\n\nDraft:\n{draft_text[:4000]}"
        )
        return _call_llm(llm, prompt)

    checklist = "\n\n---\n\n## Editorial checklist\n"
    for s in review.suggestions:
        checklist += f"- [ ] {s}\n"
    return draft_text + checklist


def create_tools_for_langchain(llm) -> List[Any]:
    """Return a list of LangChain Tool objects wrapping the UDFs if langchain is installed.

    If LangChain is not installed, returns a list of plain callables for manual orchestration.
    """
    try:
        from langchain.tools import Tool
    except Exception:
        return [check_domain_membership, plan_outline, write_draft, review_draft, finalize_draft]

    tools = []

    tools.append(
        Tool.from_function(func=lambda topic, domain: check_domain_membership(topic, domain), name="check_domain", description="Check that a topic belongs to a domain")
    )

    tools.append(
        Tool.from_function(func=lambda topic, domain: plan_outline(topic, domain).dict(), name="plan_outline", description="Create an article outline")
    )

    tools.append(
        Tool.from_function(
            func=lambda topic, domain, outline, tone='Informative', words=800: write_draft(topic, domain, outline, llm=llm, tone=tone, target_words=words).dict(),
            name="write_draft",
            description="Write an article draft from an outline",
        )
    )

    tools.append(
        Tool.from_function(func=lambda draft: review_draft(draft, llm=llm).dict(), name="review_draft", description="Review an article draft")
    )

    tools.append(
        Tool.from_function(func=lambda draft, review: finalize_draft(draft, ReviewResult(**review), llm=llm), name="finalize_draft", description="Finalize draft using review notes")
    )

    return tools


def create_langgraph_adapter(agent_callable):
    """If `langgraph` is installed, attempt to create an adapter that exposes the agent
    as a node-like object. If langgraph isn't installed, returns None.

    The adapter is intentionally lightweight: it returns an object with a `.run(input)`
    method that LangGraph flows can call. This avoids hard dependency on langgraph's
    exact node API while still allowing integration when langgraph is present.
    """
    try:
        spec = importlib.util.find_spec("langgraph")
        if spec is None:
            return None
        langgraph = importlib.import_module("langgraph")
    except Exception:
        return None

    class LangGraphAgentAdapter:
        def __init__(self, runner):
            self.runner = runner

        def run(self, input_text: str) -> str:
            # prefer agent.run if available, otherwise call the callable
            try:
                if hasattr(self.runner, "run"):
                    return self.runner.run(input_text)
                return self.runner(input_text)
            except Exception as e:
                return f"[LangGraphAdapter error] {e}"

    return LangGraphAgentAdapter(agent_callable)
