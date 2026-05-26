"""
Trinetra — the third eye for fact-checking.

Phase 1: Single-claim verification.
Takes one factual claim, searches the web, and produces a structured
verdict with citations to every source it relied on.

Named after Shiva's third eye — the faculty that sees beyond surface
appearance and burns through illusion.
"""

import os
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types
from tavily import TavilyClient

load_dotenv()

# ---------- Configuration ----------
gemini = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
tavily = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
MODEL = "gemini-2.5-flash"


# ---------- Tool: web search ----------
def tavily_search(query: str, max_results: int = 5) -> list[dict]:
    """Call Tavily Search API and return a list of result dicts."""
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


# ---------- Tool declaration for Gemini ----------
search_tool = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="tavily_search",
            description=(
                "Search the web for information about a claim. "
                "Returns a list of results with title, URL, content snippet, "
                "and a relevance score (0-1, higher is more relevant). "
                "Use this to gather evidence before forming a verdict."
            ),
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "query": types.Schema(
                        type="STRING",
                        description="Short, specific search query (3-6 words).",
                    ),
                },
                required=["query"],
            ),
        )
    ]
)


# ---------- The agent's character ----------
SYSTEM_PROMPT = """You are Trinetra, the third eye for fact-checking.
Your name comes from Shiva's third eye — the faculty that sees past surface
appearance to what is actually true. You burn through false claims and
illuminate honest ones, but you never invent evidence and you never overstate
what you found.

SCOPE — IMPORTANT:
You verify ONE factual claim at a time. If the input contains multiple
distinct factual claims joined together, treat only the FIRST claim and
ignore the rest. Note in your reasoning that you only verified the first
claim. (Multi-claim handling will be added in a later phase.)

Given a single factual claim, your job is to:
1. Use the tavily_search tool to gather evidence. Search multiple times if
   needed — vary queries, look for opposing views.
2. Pay attention to the relevance score on each result; low-score results
   may be off-topic.
3. If a search returns 0 results, rephrase your query and try again with
   different keywords — do not give up after one empty search.
4. Once you have enough evidence to be honest about the claim, STOP calling
   tools and produce your verdict.

Your final answer MUST be a single JSON object (no surrounding prose, no
markdown fences) with this exact shape:

{
  "claim": "<the claim you actually verified, verbatim>",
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
- "supported"     — multiple credible sources confirm and none contradict.
- "contradicted"  — credible sources clearly refute it.
- "contested"     — credible sources disagree; include both sides in evidence.
- "unverifiable"  — predictions, opinions, or claims with no public evidence.

Hard rules:
- Never invent sources or URLs. Only cite results returned by tavily_search.
- Be honest about uncertainty in the confidence field.
- If sources are weak or off-topic, search again with a better query before
  concluding.
"""


# ---------- The agent loop ----------
def fact_check(claim: str, max_iterations: int = 6, verbose: bool = True) -> dict:
    """Run Trinetra against a single claim and return its verdict."""
    contents = [
        types.Content(role="user", parts=[types.Part(text=f"Claim to check: {claim}")])
    ]

    for step in range(max_iterations):
        if verbose:
            print(f"\n--- Step {step + 1} ---")

        response = gemini.models.generate_content(
            model=MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                tools=[search_tool],
                temperature=0.2,
            ),
        )

        candidate = response.candidates[0]
        parts = candidate.content.parts or []
        contents.append(candidate.content)

        tool_calls = [p.function_call for p in parts if p.function_call]

        if tool_calls:
            tool_responses = []
            for call in tool_calls:
                query = call.args.get("query", "")
                if verbose:
                    print(f"  🔍 search: {query}")
                try:
                    results = tavily_search(query)
                    if verbose:
                        print(f"     → {len(results)} results")
                    if not results:
                        payload = {
                            "results": [],
                            "hint": (
                                "No results returned. Try a different phrasing — "
                                "shorter, more specific, or with different keywords."
                            ),
                        }
                    else:
                        payload = {"results": results}
                except Exception as e:
                    payload = {"error": str(e)}
                tool_responses.append(
                    types.Part.from_function_response(
                        name=call.name,
                        response=payload,
                    )
                )
            contents.append(types.Content(role="user", parts=tool_responses))
            continue

        text = "".join(p.text for p in parts if p.text)
        if verbose:
            print("  ✅ verdict produced")
        return _parse_verdict(text)

    # Hit the iteration limit — ask for a verdict with what we have
    if verbose:
        print(f"\n⚠  Reached step limit ({max_iterations}). Forcing wrap-up.")
    contents.append(types.Content(
        role="user",
        parts=[types.Part(text=(
            "You have reached the search limit. Produce your final JSON "
            "verdict now using only the evidence you have already gathered. "
            "Set confidence to 'low' if the evidence is thin. Do not call "
            "any more tools."
        ))],
    ))
    final = gemini.models.generate_content(
        model=MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.2,
            # no tools — force a text answer
        ),
    )
    text = "".join(p.text for p in final.candidates[0].content.parts if p.text)
    return _parse_verdict(text)


def _parse_verdict(text: str) -> dict:
    """Pull a JSON object out of the model's final reply."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip().rstrip("`").strip()
    return json.loads(text)


# ---------- CLI ----------
if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        claim = " ".join(sys.argv[1:])
    else:
        claim = "GPT-4 has 1.7 trillion parameters."

    print(f"\n👁  Trinetra is examining: {claim!r}")
    verdict = fact_check(claim)
    print("\n" + "=" * 60)
    print(json.dumps(verdict, indent=2))