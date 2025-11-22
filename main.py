"""CLI orchestrator that uses LangChain and (optionally) LangGraph to
plan, write, review and finalize a Medium-style article.

It expects `udf_tools` to provide the tool implementations and `core.llm_gateway`
to provide an Ollama-backed LLM wrapper.
"""
import argparse
import json
from pathlib import Path
import importlib

from core.llm_gateway import get_llm, ModelType, initialize_agent
import udf_tools


def safe_slug(text: str) -> str:
	slug = text.lower().replace(" ", "-")
	return "".join(c for c in slug if c.isalnum() or c == "-")[:120]


def run_pipeline(topic: str, domain: str, model: str | None = None):
	ok, msg = udf_tools.check_domain_membership(topic, domain)
	print(f"Domain check: {ok} - {msg}")
	if not ok:
		print("Aborting due to domain mismatch.")
		return

	# initialize LLM (if available). model argument can be e.g. ModelType.LLAMA.value
	llm = None
	try:
		chosen = ModelType.LLAMA if model is None else ModelType(model)
		llm = get_llm(chosen.value if hasattr(chosen, 'value') else chosen)
	except Exception:
		print("Warning: could not initialize LLM (continuing in offline mode)")

	# Create langchain tools (if langchain available this returns Tool objects)
	tools = udf_tools.create_tools_for_langchain(llm)

	# If we have LangChain tools, try to initialize an agent
	agent = None
	try:
		agent = initialize_agent(tools, llm)
	except Exception:
		agent = None

	# If agent exists, try to ask it to execute high-level task (best-effort)
	article_text = None
	if agent is not None:
		print("Running LangChain agent to create article...")
		try:
			instruction = (
				f"Create a Medium-style article on '{topic}' in domain '{domain}'. "
				"Use available tools: plan_outline, write_draft, review_draft, finalize_draft. "
				"If you can, return full markdown article."
			)
			article_text = agent.run(instruction)
		except Exception as e:
			print(f"Agent run failed: {e}")
			article_text = None

	# If agent didn't produce an article, fall back to step-by-step pipeline
	if not article_text:
		print("Falling back to step-by-step pipeline.")
		plan = udf_tools.plan_outline(topic, domain)
		draft = udf_tools.write_draft(topic, domain, plan.outline, llm=llm)
		review = udf_tools.review_draft(draft.draft_text, llm=llm)
		final = udf_tools.finalize_draft(draft.draft_text, review, llm=llm)
		article_text = final

	# Attempt to create a LangGraph adapter if available
	lg_adapter = udf_tools.create_langgraph_adapter(agent if agent is not None else (lambda x: article_text))
	if lg_adapter is not None:
		print("LangGraph appears available — adapter created. You can integrate adapter.run(...) into a LangGraph flow.")

	# Save article
	out_dir = Path("data")
	out_dir.mkdir(parents=True, exist_ok=True)
	fname = out_dir / f"{safe_slug(topic)}.md"
	with open(fname, "w", encoding="utf-8") as f:
		f.write(article_text or "")

	print(f"Article saved to {fname}")


def cli():
	parser = argparse.ArgumentParser(description="Agentic Medium article pipeline using LangChain/LangGraph")
	parser.add_argument("--topic", required=True, help="Article topic")
	parser.add_argument("--domain", required=True, help="Domain (e.g. data_science, ecommerce)")
	parser.add_argument("--model", required=False, help="Optional ModelType name (e.g. 'llama3.2:latest')")
	args = parser.parse_args()
	run_pipeline(args.topic, args.domain, args.model)


if __name__ == "__main__":
	cli()
