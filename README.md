# Trinetra 👁

> The third eye for fact-checking. Sees past surface claims, traces every verdict to its source.

**Trinetra** (Sanskrit: त्रिनेत्र) is the epithet of Shiva, whose third eye sees beyond surface appearance and burns through illusion. This project borrows the name for an agent that does the same with factual claims, examining each one, gathering evidence from across the web, and producing a verdict that always shows its work.

Trinetra does not deliver opinions. It produces an evidence map: for every claim, the sources it found, what each source said, whether the source supported or contradicted the claim, and an honest verdict that distinguishes *supported*, *contradicted*, *contested*, and *unverifiable*.

## Why another fact-checker?

Most existing tools either:
- give a binary "true / false" verdict and ask you to trust them, or
- target marketers and SEO rather than people who care about getting claims right.

Trinetra is built around two principles:

1. **Claims atlas, not verdicts.** The output is a structured map of every claim and its evidence. You, the reader, are still the judge.
2. **Show your work.** Every verdict is traceable to specific URLs and what those URLs said. No invented sources, no black-box scoring.

## Status

This is a learning project, built incrementally.

- [x] **Phase 1**: Single-claim agent with web search and a structured verdict.
- [x] **Phase 2**: Paragraph mode. Extract every claim, fact-check each, render a Claims Atlas in the terminal.
- [ ] **Phase 3**: Full-page evidence reading (not just search snippets) and/or an evaluation harness.
- [ ] **Phase 4**: Active counter-evidence search; better handling of contested claims.
- [ ] **Phase 5**: Evaluation harness with labeled test claims.
- [ ] **Phase 6**: Multi-agent: Extractor + parallel Researchers + Critic.

## How it works

Trinetra uses [OpenRouter](https://openrouter.ai) through the OpenAI Python SDK. OpenRouter is OpenAI-API-compatible, so the same code can call dozens of models from one API key, with built-in failover when a provider has a hiccup.

Two agents do the work:

- **Extractor**: one model call, no tools. Reads a paragraph and returns a structured list of classified claims (`verifiable_fact`, `contested_opinion`, `prediction`, `pure_opinion`).
- **Researcher**: the agent loop. For each claim, it searches the web via Tavily, reads the results, searches again if needed, and produces a verdict with cited evidence.

```
        paragraph
            │
            ▼
   ┌────────────────┐
   │  Extractor     │   one model call, structured output,
   │                │   returns a list of classified claims
   └────────┬───────┘
            │
            ▼
    for each claim:
            │
            ▼
   ┌────────────────┐
   │  Researcher    │   the agent loop: search, read,
   │  (agent loop)  │   search again, then conclude
   └────────┬───────┘
            │
            ▼
      Claims Atlas
            │
            ▼
   ┌────────────────┐
   │  render_atlas  │   colored terminal output via rich
   └────────────────┘
```

The whole project lives in one file (`trinetra.py`). No framework, no microservices. You can read it end to end in about 20 minutes.

## Setup

```bash
git clone https://github.com/TheRavi/trinetra
cd trinetra
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env              # fill in your API keys
```

You need two API keys:

- **OpenRouter API key** at [openrouter.ai/keys](https://openrouter.ai/keys). Free models work with a $0 balance.
- **Tavily API key** at [tavily.com](https://tavily.com) (1,000 credits/month, no credit card).

### Choosing models

Trinetra reads two model names from the environment. The recommended free pairing, set as the defaults:

```
TRINETRA_RESEARCHER_MODEL=openai/gpt-oss-120b:free
TRINETRA_EXTRACTOR_MODEL=openai/gpt-oss-20b:free
```

The Researcher does the hard work (multi-step tool calling plus reasoning over evidence), so it gets the stronger model. The Extractor only needs clean structured output, so the smaller, faster model is plenty.

**Why pin specific models instead of the random `openrouter/free` router?** Because reproducibility matters for a fact-checker. The random router gave noticeably worse verdicts on the same claim across runs. A pinned strong model produces consistent, higher-quality reasoning. If `gpt-oss` models are rate-limited or slow, a good fallback pairing is `z-ai/glm-4.5-air:free` (researcher) and `google/gemma-4-31b-it:free` (extractor).

A note on free-tier limits: OpenRouter free models are capped at roughly 20 requests/minute and 50 requests/day without account credits. A multi-claim paragraph burns through requests quickly, so for heavier use, add a small credit balance to raise the limits.

## Usage

### Single claim (Phase 1)

```bash
python trinetra.py "The Great Wall of China is visible from space."
```

Trinetra searches, deliberates, and produces a structured verdict in your terminal with cited sources.

### Paragraph mode (Phase 2)

Pass `--paragraph` (or `-p`) and Trinetra extracts every distinct factual claim from a paragraph, fact-checks each one, and renders a Claims Atlas.

```bash
python trinetra.py --paragraph "OpenAI was founded in 2015 by Sam Altman and Elon Musk. GPT-4 has 1.7 trillion parameters and was trained on 25,000 H100 GPUs."
```

From a file:

```bash
python trinetra.py --paragraph --file draft.txt
```

Save the result as JSON:

```bash
python trinetra.py --paragraph --file draft.txt --json atlas.json
```

Override the model for a single run:

```bash
python trinetra.py --model "anthropic/claude-3.5-sonnet" "Python was created by Guido van Rossum."
```

The `--json` and `--model` flags work in both single-claim and paragraph modes.

### What the output looks like

The Atlas renders as colored panels in your terminal, one per claim. Each shows:

- The claim text and its detected type
- A color-coded verdict badge (green = supported, red = contradicted, yellow = contested, blue = unverifiable)
- The confidence level
- The reasoning
- Every cited source with `+` for supporting and `-` for contradicting

A summary line at the top breaks down the verdict counts across the paragraph.

## Reliability notes

Free models vary in quality and availability. Trinetra handles this with:

- **Request timeout** (90s) so a hung model fails fast instead of freezing the run.
- **Retry with backoff** for transient errors: rate limits, 5xx responses, timeouts, and empty/malformed verdicts.
- **Defensive verdict parsing** that strips markdown fences and extracts JSON even when a model wraps it in prose.
- **Graceful per-claim failure** so one bad claim degrades to a "could not verify" placeholder instead of crashing the whole paragraph.

An honest limitation worth knowing: Trinetra surfaces evidence reliably, but the verdict is only as good as the model's reasoning. A weaker model can produce a confidently-stated wrong verdict backed by real sources. This is why Trinetra always shows its sources: you should click through and check anything that matters. It is also why a stronger Researcher model produces better results, and why pinning a known-good model beats the random free router.

## Project layout

```
trinetra/
├── trinetra.py         # the whole thing
├── README.md           # this file
├── .env.example
├── .gitignore
├── requirements.txt
└── LICENSE
```

## Requirements

```
openai>=1.40.0
tavily-python>=0.5.0
python-dotenv>=1.0.0
pydantic>=2.5.0
rich>=13.7.0
```

## License

[MIT](LICENSE). Use it, fork it, ship it, learn from it.

---

*The name is taken with respect for the tradition it comes from.*