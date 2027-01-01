# TasteLens

TasteLens turns a player's game reviews into a taste profile they can read, check, and edit, then
recommends games from it. Every AI-written claim about a player must quote that player's own
review. Claims whose quotes cannot be found are removed before anyone sees them.

![Demo: reviews become a taste profile with quotes, then ranked recommendations](docs/demo/tastelens-demo.gif)

The demo shows the real app with real AI output. Long waits are shortened.
[Download the full-quality video](https://github.com/Pragatitech14/tastelens/raw/main/docs/demo/tastelens-demo.mp4)
(75 seconds, no sound).

The project is built around one question: **does the LLM actually beat simple methods?** An
evaluation on real Steam users compares every version against strong baselines.

## Results

300 held-out test users, with two liked games hidden per user, using `gpt-6-luna`:

| System | Recall@10 | NDCG@10 | Tail recall@10 | Distinct games |
|---|---|---|---|---|
| Popularity | 0.257 | 0.187 | 0.000 | 15 |
| Hybrid retrieval, no LLM | **0.272** | **0.196** | 0.017 | 150 |
| Single LLM prompt | 0.160 | 0.113 | 0.041 | 489 |
| First LLM version | 0.190 | 0.139 | **0.072** | 404 |
| **Final LLM version** | 0.267 | 0.193 | 0.041 | 201 |

How the final version compares on the same users:

| Compared with | NDCG@10 change (95% interval) | Tail recall@10 change (95% interval) |
|---|---|---|
| Single LLM prompt | **+0.079** (+0.055 to +0.105) | +0.000 (-0.028 to +0.026) |
| First LLM version | **+0.054** (+0.031 to +0.078) | **-0.031** (-0.055 to -0.011) |
| Hybrid, no LLM | -0.003 (-0.016 to +0.010) | **+0.024** (+0.009 to +0.044) |
| Popularity | +0.006 (-0.014 to +0.026) | **+0.041** (+0.020 to +0.066) |

Bold changes have an interval that excludes zero.

- **The pipeline clearly beats prompting alone.** It also never recommends a game that is not in the
  catalogue. Of the titles from the single prompt, 15% had no match.
- **The LLM does not improve overall accuracy over the hybrid.** It matches it, finds 2.4 times as
  many lesser-known hidden games, and adds explanations backed by the player's own words.
- **Accuracy cost some discovery.** The first LLM version found more lesser-known games, but was much
  less accurate overall. Discovery mode is there for people who prefer that balance.
- **Quotes are reliable.** Of 1,016 claims the model made about test users, 1,015 had a matching
  quote. The other was removed.

Full reports: [test with LLM](reports/test-300-llm.md), [dev with LLM](reports/dev-300-llm.md), and
[baselines on 1,000 test users](reports/test-1000-baselines.md).

### What changed between versions

Each step was chosen on 300 separate dev users, where NDCG@10 went from 0.115 to 0.176.

| Version | Problem found | Change | Dev NDCG@10 |
|---|---|---|---|
| v1 | | LLM profile, retrieval, LLM ranking | 0.115 |
| v2 | The LLM moved widely played games down because it could not see popularity | Show how many players liked each candidate | 0.162 |
| v3 | LLM and statistical rankings make different mistakes | Blend both orders | 0.167 |
| v4 | Tags guessed by the LLM added noise to retrieval | Use those signals for ranking only | 0.176 |

v3 scored higher than v4 on the test users (0.205 against 0.193). v4 is still the final version,
because choosing by test score would make the test result unreliable.

## How it works

```mermaid
flowchart LR
    R[Reviews] --> P[LLM profiler]
    P --> V{Quote found<br/>in review?}
    V -- no --> X[Drop claim]
    V -- yes --> T[Editable taste profile]
    T --> H[Hybrid retrieval<br/>32,000 games to 50]
    R --> H
    H --> K[LLM ranker]
    K --> B[Blend with<br/>retrieval order]
    B --> O[Recommendations<br/>with evidence]
    O -- ratings --> R
```

| Decision | Reason |
|---|---|
| Quotes are checked by code, not by another LLM | A string match is free, repeatable, and cannot be talked round |
| The ranker returns candidate numbers, not titles | It cannot recommend a game that does not exist |
| LLM order is blended with retrieval order | Each corrects the other's mistakes. The evaluation tests this with and without blending |
| Only tags the user adds affect retrieval | Tags guessed by the LLM lowered dev scores |
| Worst-case cost is reserved before each call | The budget cap holds even with parallel calls or a crash |
| Each LLM step has a free fallback | The app keeps working without a key, or when the provider fails |
| Reviews are sent as JSON data, apart from the instructions | Limits the effect of instructions hidden in a review |

## Quick start

You need [uv](https://docs.astral.sh/uv/) and Node.js 22.12 or later.

```bash
uv sync
uv run tastelens data                      # download (9.6 MB), clean, and split
npm --prefix web ci && npm --prefix web run build
uv run tastelens serve                     # http://127.0.0.1:8000
```

The app runs without an API key, using tag-based profiles and statistical ranking. To turn on the
LLM, copy `.env.example` to `.env` and add your OpenAI key.

## Evaluation

```bash
uv run tastelens evaluate --split test            # baselines, free
uv run tastelens evaluate --users 30 --llm        # iterate on dev users
uv run tastelens evaluate --split test --users 300 --llm   # final run, once
uv run tastelens budget                           # money used so far
```

Spending stops at $10 by default, across all runs. Answers are cached, so repeated or interrupted
runs do not pay twice. Method, metrics, and limitations are in
[docs/evaluation.md](docs/evaluation.md).

Visitors' ratings are stored without any identity. `uv run tastelens feedback` summarises them.

## Project layout

```
src/tastelens/
  domain.py       Core types, free of I/O
  data/           Download, cleaning, leakage-free splits
  retrieval/      Popularity, content, collaborative, rank fusion
  llm/            Client interface, OpenAI client, budget, cache
  profiling/      LLM and keyword profilers, evidence check
  ranking/        LLM and template rankers
  recommender.py  Production pipeline with fallbacks
  evaluation/     Metrics, statistics, systems, reports, tuning
  api/            FastAPI app
  bootstrap.py    Connects settings to implementations
web/              React and TypeScript demo
```

## Development

```bash
uv run ruff format --check . && uv run ruff check . && uv run mypy && uv run pytest --cov=tastelens
npm --prefix web run lint
```

Tests never call a paid API. CI runs the same checks.

## Deployment

```bash
docker build -t tastelens .
docker run -p 8000:8000 --env-file .env tastelens
```

`render.yaml` describes a Render deployment. Run one process, because rate limits are held in
memory. Behind a proxy, set `FORWARDED_ALLOW_IPS` to the proxy's address so that limits apply to
each visitor. Without it, all visitors share one limit. Also set a spending limit with OpenAI,
because hosts with temporary disks reset the local one on restart.

## Data

The Steam review and game data was collected by the McAuley Lab at UC San Diego and covers mostly
2013 to 2015 reviews and a game catalogue that ends around 2018. It is downloaded from the
[original source](https://mcauleylab.ucsd.edu/public_datasets/data/steam/) and is not included
here. Check its terms before any commercial use. The MIT licence covers this code only.
