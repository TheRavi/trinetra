"""
Trinetra, the third eye for fact-checking.

Phase 2: paragraph mode, via OpenRouter.
You can check a single claim or a whole paragraph. Paragraph mode extracts
every factual claim, fact-checks each one, and renders a Claims Atlas in
your terminal.

Named after Shiva's third eye, the faculty that sees past surface appearance.

This version uses OpenRouter (https://openrouter.ai) via the OpenAI Python SDK
pointed at OpenRouter's base URL. One API key, dozens of models, built-in
provider failover.
"""

import os
import json
import time
import argparse
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError
from openai import (
    OpenAI,
    APIStatusError,
    APIError,
    RateLimitError,
    APITimeoutError,
    APIConnectionError,
)
from tavily import TavilyClient

from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.rule import Rule


load_dotenv()

# ---------- Configuration ----------

# OpenRouter is OpenAI-API-compatible, so we use the openai SDK with a
# custom base URL. Get a free key at https://openrouter.ai/keys
# timeout: fail a hung request after 90s instead of waiting forever.
# max_retries: SDK-level retries for connection-level errors.
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
    timeout=90.0,
    max_retries=2,
)

EXTRA_HEADERS = {
    "HTTP-Referer": os.environ.get("OPENROUTER_REFERER", "https://github.com/TheRavi/trinetra"),
    "X-Title": os.environ.get("OPENROUTER_TITLE", "Trinetra"),
}

# Two configurable models.
# The Researcher MUST support reliable tool calling. The Extractor only needs
# to return JSON. See https://openrouter.ai/models
# Models confirmed to handle agent tool-calling well include:
#   deepseek/deepseek-chat-v3, meta-llama/llama-3.3-70b-instruct,
#   google/gemini-2.5-flash, openai/gpt-4o-mini.
RESEARCHER_MODEL = os.environ.get(
    "TRINETRA_RESEARCHER_MODEL",
    "openai/gpt-oss-120b:free",
)
EXTRACTOR_MODEL = os.environ.get(
    "TRINETRA_EXTRACTOR_MODEL",
    "openai/gpt-oss-20b:free",
)

tavily = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])

console = Console()


# ---------- Pydantic schema for the Extractor ----------

ClaimType = Literal[
    "verifiable_fact",
    "contested_opinion",
    "prediction",
    "pure_opinion",
]


class ExtractedClaim(BaseModel):
    id: str = Field(description="Stable id like 'c1', 'c2', ...")
    text: str = Field(description="The claim, lifted verbatim or lightly normalized")
    type: ClaimType


class ExtractionResult(BaseModel):
    claims: list[ExtractedClaim]


# ---------- Tool: web search ----------

def tavily_search(query: str, max_results: int = 5) -> list[dict]:
    response = tavily.search(
        query=query,
        max_results=max_results,
        search_depth="basic",
    )
    return [
        {
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "snippet": item.get("content", ""),
            "score": item.get("score", 0.0),
        }
        for item in response.get("results", [])
    ]


SEARCH_TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": "tavily_search",
        "description": (
            "Search the web for information about a claim. "
            "Returns a list of results with title, URL, content snippet, "
            "and a relevance score (0-1, higher is more relevant). "
            "Use this to gather evidence before forming a verdict."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Short, specific search query (3-6 words).",
                },
            },
            "required": ["query"],
        },
    },
}


# ---------- The Researcher's system prompt ----------

RESEARCHER_PROMPT = """You are Trinetra, the third eye for fact-checking.
Your name comes from Shiva's third eye, the faculty that sees past surface
appearance to what is actually true. You burn through false claims and
illuminate honest ones, but you never invent evidence and you never overstate
what you found.

SCOPE: You verify ONE factual claim at a time. The orchestrator has already
isolated a single claim before passing it to you. Do not try to decompose it.

Given a single factual claim, your job is to:
1. Use the tavily_search tool to gather evidence. Search multiple times if
   needed. Vary queries and look for opposing views.
2. Pay attention to relevance scores. Low-score results may be off-topic.
3. If a search returns zero results, rephrase and try a different query.
4. Once you have enough evidence, STOP calling tools and produce your verdict.

IMPORTANT OUTPUT RULE:
When you are done searching, your final message MUST contain ONLY a single
JSON object and nothing else. No preamble, no explanation, no markdown code
fences. Just the raw JSON object starting with { and ending with }.

The JSON object must have this exact shape:

{
  "claim": "<the claim, verbatim>",
  "verdict": "supported" | "contradicted" | "contested" | "unverifiable",
  "confidence": "high" | "medium" | "low",
  "reasoning": "<2-3 sentence explanation of how the evidence weighs>",
  "evidence": [
    {
      "source_url": "<url returned by the search tool>",
      "source_title": "<title returned by the search tool>",
      "supports": true | false,
      "quote_or_summary": "<what this source actually says about the claim>"
    }
  ]
}

Verdict rules:
- "supported":    multiple credible sources confirm and none contradict.
- "contradicted": credible sources clearly refute it.
- "contested":    credible sources disagree; include both sides in evidence.
- "unverifiable": predictions, opinions, or claims with no public evidence.

Hard rules:
- Never invent sources or URLs. Only cite results returned by tavily_search.
- Be honest about uncertainty in the confidence field.
- Do not produce both a tool call and a final verdict in the same message.
  Either call a tool, or give your final JSON verdict, never both at once.
"""


# ---------- The Extractor's system prompt ----------

EXTRACTOR_PROMPT = """You are the Claim Extractor for Trinetra.

Given a paragraph of writing, identify every distinct factual claim in it and
classify each one. A factual claim is any statement the author presents as
true that someone could disagree with based on evidence.

Classify each claim as exactly ONE of:

1. "verifiable_fact": has a checkable answer in the world. Dates, names,
   numbers, events, biographical facts, product specs, scientific findings.

2. "contested_opinion": framed as fact but is really opinion or a contested
   claim that depends on framing or interpretation.

3. "prediction": about the future. Cannot be verified against current evidence.

4. "pure_opinion": subjective preference or aesthetic judgment.

Decomposition rule:
Multi-part claims MUST be broken into separate claims.
   Input:  "OpenAI was founded in 2015 by Sam Altman and Elon Musk."
   Output: TWO claims:
           c1: "OpenAI was founded in 2015."
           c2: "OpenAI was founded by Sam Altman and Elon Musk."

ID rules:
- Assign IDs starting at "c1", "c2", "c3", ...
- Preserve the order claims appear in the source paragraph.

What to ignore:
- Pure framing or transitions ("Here's what I think:", "In conclusion:")
- Self-evident statements nobody would dispute
- Questions to the reader

Output a SINGLE JSON OBJECT matching this exact schema. No prose, no
markdown fences, no explanation. Just the JSON object:

{
  "claims": [
    {
      "id": "c1",
      "text": "<the claim, as a clean self-contained sentence>",
      "type": "verifiable_fact" | "contested_opinion" | "prediction" | "pure_opinion"
    }
  ]
}

Be thorough but not paranoid. A short paragraph should typically produce
3-10 claims. If you find 30 claims, you're decomposing too aggressively.
"""


# ---------- Phase 1: single-claim fact-check (OpenRouter version) ----------

def fact_check(claim: str, max_iterations: int = 6, verbose: bool = True) -> dict:
    """Run Trinetra against a single claim. Returns the raw verdict dict."""
    messages = [
        {"role": "system", "content": RESEARCHER_PROMPT},
        {"role": "user", "content": f"Claim to check: {claim}"},
    ]

    for step in range(max_iterations):
        if verbose:
            console.log(f"  step {step + 1}: thinking...")

        response = client.chat.completions.create(
            model=RESEARCHER_MODEL,
            messages=messages,
            tools=[SEARCH_TOOL_SPEC],
            tool_choice="auto",
            temperature=0.2,
            extra_headers=EXTRA_HEADERS,
        )

        msg = response.choices[0].message

        assistant_entry = {
            "role": "assistant",
            "content": msg.content or "",
        }
        if msg.tool_calls:
            assistant_entry["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ]
        messages.append(assistant_entry)

        if msg.tool_calls:
            for tool_call in msg.tool_calls:
                try:
                    args = json.loads(tool_call.function.arguments)
                    query = args.get("query", "")
                except json.JSONDecodeError:
                    query = ""
                if verbose:
                    console.log(f"  search: [cyan]{query}[/cyan]")

                try:
                    results = tavily_search(query)
                    if verbose:
                        console.log(f"    -> {len(results)} results")
                    if not results:
                        payload = {
                            "results": [],
                            "hint": (
                                "No results returned. Try a different phrasing: "
                                "shorter, more specific, or different keywords."
                            ),
                        }
                    else:
                        payload = {"results": results}
                except Exception as e:
                    payload = {"error": str(e)}

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(payload),
                })
            continue

        # No tool calls means the model is done; parse its verdict
        return _parse_verdict(msg.content or "")

    # Iteration limit: force a wrap-up with an explicit no-tools request
    if verbose:
        console.log("[yellow]  reached step limit, forcing wrap-up[/yellow]")
    messages.append({
        "role": "user",
        "content": (
            "You have reached the search limit. Produce your final JSON verdict "
            "now using only the evidence you have already gathered. Output ONLY "
            "the raw JSON object, nothing else. Set confidence to 'low' if the "
            "evidence is thin. Do not call any more tools."
        ),
    })
    final = client.chat.completions.create(
        model=RESEARCHER_MODEL,
        messages=messages,
        temperature=0.2,
        extra_headers=EXTRA_HEADERS,
    )
    return _parse_verdict(final.choices[0].message.content or "")


def _parse_verdict(text: str) -> dict:
    """Pull a JSON object out of the model's reply.

    Defends against the common failure modes of weaker models:
      - empty responses (raises a clear, retryable error)
      - markdown-fenced JSON
      - JSON wrapped in prose ("Here is the verdict: {...}")
    """
    text = (text or "").strip()

    if not text:
        raise ValueError(
            "Model returned an empty response instead of a verdict. This often "
            "happens with models that have weak tool-calling support."
        )

    # Strip markdown fences if present
    if text.startswith("```"):
        segments = text.split("```")
        if len(segments) >= 2:
            text = segments[1]
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()

    # First try: the whole thing is JSON
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Second try: find the outermost JSON object inside surrounding prose
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start:end + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    raise ValueError(
        f"Model did not return valid JSON. First 200 chars: {text[:200]!r}"
    )


def fact_check_with_retry(claim_text: str, max_attempts: int = 3, verbose: bool = True) -> dict:
    """Wrap fact_check with retries for transient errors.

    Retries on:
      - rate limits (429), timeouts, connection drops
      - 5xx provider errors
      - empty / malformed verdicts (often a flaky one-off from weak models)
    Other errors bubble up immediately so real bugs aren't hidden.
    """
    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fact_check(claim_text, verbose=verbose)
        except (
            RateLimitError,
            APIStatusError,
            APIError,
            APITimeoutError,
            APIConnectionError,
            ValueError,
        ) as e:
            last_error = e
            status_code = getattr(e, "status_code", None)
            error_str = str(e).lower()
            is_transient = (
                isinstance(e, (RateLimitError, APITimeoutError, APIConnectionError))
                or (status_code is not None and 500 <= status_code < 600)
                or "503" in error_str
                or "429" in error_str
                or "unavailable" in error_str
                or "resource_exhausted" in error_str
                or "timeout" in error_str
                or "empty response" in error_str
                or "did not return valid json" in error_str
            )
            if attempt < max_attempts and is_transient:
                wait = 2 ** attempt  # 2s, 4s, 8s
                console.print(f"[yellow]  transient error on attempt {attempt}: {e}[/yellow]")
                console.print(f"[yellow]  retrying in {wait}s[/yellow]")
                time.sleep(wait)
                continue
            raise
    if last_error:
        raise last_error
    raise RuntimeError("fact_check_with_retry exited loop without result")


# ---------- Phase 2: paragraph mode ----------

def extract_claims(paragraph: str) -> list[ExtractedClaim]:
    """Run the Extractor on a paragraph. Returns a typed list of claims."""
    response = client.chat.completions.create(
        model=EXTRACTOR_MODEL,
        messages=[
            {"role": "system", "content": EXTRACTOR_PROMPT},
            {"role": "user", "content": paragraph},
        ],
        temperature=0.1,
        response_format={"type": "json_object"},
        extra_headers=EXTRA_HEADERS,
    )
    raw = (response.choices[0].message.content or "{}").strip()

    # Strip fences just in case the model wraps the JSON anyway
    if raw.startswith("```"):
        segments = raw.split("```")
        if len(segments) >= 2:
            raw = segments[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()

    # Find the JSON object if there's surrounding prose
    if not raw.startswith("{"):
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            raw = raw[start:end + 1]

    try:
        result = ExtractionResult.model_validate_json(raw)
    except ValidationError as e:
        console.print(f"[red]Extractor returned malformed JSON: {e}[/red]")
        console.print(f"[dim]Raw response:[/dim]\n{raw}")
        raise
    return result.claims


def fact_check_paragraph(paragraph: str) -> dict:
    """Extract every claim from a paragraph and fact-check each one.

    Returns a Claims Atlas dict with:
      - input_text: the original paragraph
      - claims: list of {id, text, type, verdict (raw dict from fact_check)}
      - summary: {total_claims, succeeded, failed}
    """
    console.print()
    console.print(Panel.fit(
        "[bold]Step 1: Extracting claims[/bold]",
        border_style="blue",
    ))

    with console.status("[cyan]Extracting claims (can be slow on big free models)...[/cyan]"):
        extracted = extract_claims(paragraph)

    console.print(f"\nFound [bold cyan]{len(extracted)}[/bold cyan] claims:\n")
    for c in extracted:
        type_color = {
            "verifiable_fact": "green",
            "contested_opinion": "yellow",
            "prediction": "magenta",
            "pure_opinion": "magenta",
        }.get(c.type, "white")
        # Escape brackets so Rich doesn't parse [c1] / [verifiable_fact] as markup
        console.print(
            f"  \\[{c.id}] [{type_color}]\\[{c.type}][/{type_color}] {c.text}"
        )

    console.print()
    console.print(Panel.fit(
        "[bold]Step 2: Fact-checking each claim[/bold]",
        border_style="blue",
    ))

    atlas_claims = []
    failed_count = 0

    for i, claim in enumerate(extracted, 1):
        console.print()
        console.print(Rule(
            f"\\[{i}/{len(extracted)}] {claim.id}: {claim.text}",
            style="dim",
        ))
        try:
            verdict = fact_check_with_retry(claim.text, verbose=True)
        except Exception as e:
            console.print(f"[red]  ✗ fact_check failed: {e}[/red]")
            failed_count += 1
            verdict = {
                "claim": claim.text,
                "verdict": "unverifiable",
                "confidence": "low",
                "reasoning": f"Could not verify this claim. Error: {e}",
                "evidence": [],
            }
        atlas_claims.append({
            "id": claim.id,
            "text": claim.text,
            "type": claim.type,
            "verdict": verdict,
        })

    return {
        "input_text": paragraph,
        "claims": atlas_claims,
        "summary": {
            "total_claims": len(atlas_claims),
            "succeeded": len(atlas_claims) - failed_count,
            "failed": failed_count,
        },
    }


# ---------- Rendering ----------

VERDICT_STYLE = {
    "supported":    {"icon": "✓", "color": "green",  "label": "SUPPORTED"},
    "contradicted": {"icon": "✗", "color": "red",    "label": "CONTRADICTED"},
    "contested":    {"icon": "⚖", "color": "yellow", "label": "CONTESTED"},
    "unverifiable": {"icon": "?", "color": "blue",   "label": "UNVERIFIABLE"},
}

CONFIDENCE_STYLE = {
    "high":   "bold",
    "medium": "",
    "low":    "dim",
}


def render_single_verdict(verdict: dict):
    """Render a single Phase 1 verdict for terminal output."""
    style = VERDICT_STYLE.get(verdict["verdict"], VERDICT_STYLE["unverifiable"])
    conf_style = CONFIDENCE_STYLE.get(verdict["confidence"], "")

    header = Text()
    header.append(f"{style['icon']} ", style=style["color"])
    header.append(style["label"], style=f"bold {style['color']}")
    header.append(f"  ({verdict['confidence']} confidence)", style=conf_style)

    body = Text()
    body.append("\nClaim:\n  ", style="dim")
    body.append(f"{verdict['claim']}\n", style="bold")
    body.append("\nReasoning:\n  ", style="dim")
    body.append(f"{verdict['reasoning']}\n")

    if verdict.get("evidence"):
        body.append("\nEvidence:\n", style="dim")
        for ev in verdict["evidence"]:
            mark_color = "green" if ev["supports"] else "red"
            mark = "+" if ev["supports"] else "-"
            body.append("  ")
            body.append(mark, style=mark_color)
            body.append(f" {ev['source_title']}\n")
            body.append(f"    {ev['source_url']}\n", style="dim blue")

    console.print()
    console.print(Panel(body, title=header, border_style=style["color"]))


def render_atlas(atlas: dict):
    """Render a full Claims Atlas for terminal output."""
    console.print()
    console.print(Rule("[bold]👁  TRINETRA CLAIMS ATLAS[/bold]", style="bold"))
    console.print()

    console.print(Panel(
        atlas["input_text"],
        title="Input",
        border_style="dim",
    ))

    verdict_counts = {}
    for c in atlas["claims"]:
        v = c["verdict"]["verdict"]
        verdict_counts[v] = verdict_counts.get(v, 0) + 1

    summary_md = f"\n{atlas['summary']['total_claims']} claims checked: "
    parts = []
    for v in ("supported", "contradicted", "contested", "unverifiable"):
        if v in verdict_counts:
            style = VERDICT_STYLE[v]
            parts.append(f"[{style['color']}]{verdict_counts[v]} {v}[/{style['color']}]")
    if atlas["summary"].get("failed", 0) > 0:
        parts.append(f"[red]{atlas['summary']['failed']} failed[/red]")
    console.print(summary_md + ", ".join(parts))
    console.print()

    for c in atlas["claims"]:
        v = c["verdict"]
        style = VERDICT_STYLE.get(v["verdict"], VERDICT_STYLE["unverifiable"])

        header = Text()
        header.append(f"[{c['id']}] ", style="bold")
        header.append(c["text"], style="bold")
        header.append("\n  type: ", style="dim")
        header.append(c["type"], style="dim italic")

        body = Text()
        body.append("\n")
        body.append(f"{style['icon']} ", style=style["color"])
        body.append(style["label"], style=f"bold {style['color']}")
        body.append(f" ({v['confidence']} confidence)\n\n", style="dim")

        body.append("Reasoning: ", style="dim")
        body.append(f"{v['reasoning']}\n")

        if v.get("evidence"):
            body.append(f"\nEvidence ({len(v['evidence'])} sources):\n", style="dim")
            for ev in v["evidence"]:
                mark_color = "green" if ev["supports"] else "red"
                mark = "+" if ev["supports"] else "-"
                body.append("  ")
                body.append(mark, style=mark_color)
                body.append(f" {ev['source_title']}\n")
                body.append(f"    {ev['source_url']}\n", style="dim blue")

        console.print(Panel(
            body,
            title=header,
            border_style=style["color"],
            padding=(0, 1),
        ))

    console.print(Rule(style="bold"))


# ---------- CLI ----------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="trinetra",
        description="Trinetra: the third eye for fact-checking.",
    )
    p.add_argument(
        "claim_or_paragraph",
        nargs="?",
        help="A single claim (default) or paragraph (with --paragraph).",
    )
    p.add_argument(
        "--paragraph", "-p",
        action="store_true",
        help="Treat the input as a paragraph; extract every claim and check each.",
    )
    p.add_argument(
        "--file", "-f",
        type=Path,
        help="Read the input from a file instead of the command line.",
    )
    p.add_argument(
        "--json",
        type=Path,
        help="Also write the result as JSON to this path.",
    )
    p.add_argument(
        "--model",
        help="Override the model for both Extractor and Researcher. Examples: "
             "anthropic/claude-3.5-sonnet, openai/gpt-4o-mini, "
             "deepseek/deepseek-chat-v3:free",
    )
    return p


def main():
    parser = _build_parser()
    args = parser.parse_args()

    if args.model:
        global RESEARCHER_MODEL, EXTRACTOR_MODEL
        RESEARCHER_MODEL = args.model
        EXTRACTOR_MODEL = args.model

    if args.file:
        if not args.file.exists():
            console.print(f"[red]File not found: {args.file}[/red]")
            raise SystemExit(1)
        input_text = args.file.read_text().strip()
    elif args.claim_or_paragraph:
        input_text = args.claim_or_paragraph
    else:
        input_text = "GPT-4 has 1.7 trillion parameters."

    console.print(f"\n[dim]Models: Extractor={EXTRACTOR_MODEL} | Researcher={RESEARCHER_MODEL}[/dim]")

    if args.paragraph:
        console.print()
        console.print(Panel.fit(
            "[bold]👁  Trinetra is examining a paragraph[/bold]",
            border_style="cyan",
        ))
        atlas = fact_check_paragraph(input_text)
        render_atlas(atlas)
        if args.json:
            args.json.write_text(json.dumps(atlas, indent=2))
            console.print(f"\n[dim]Atlas JSON saved to {args.json}[/dim]")
    else:
        console.print()
        console.print(Panel.fit(
            f"[bold]👁  Trinetra is examining a claim[/bold]\n{input_text}",
            border_style="cyan",
        ))
        verdict = fact_check_with_retry(input_text, verbose=True)
        render_single_verdict(verdict)
        if args.json:
            args.json.write_text(json.dumps(verdict, indent=2))
            console.print(f"\n[dim]Verdict JSON saved to {args.json}[/dim]")


if __name__ == "__main__":
    main()