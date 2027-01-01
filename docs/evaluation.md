# Evaluation

## Question

Given some of a player's reviews, can a system rank other games that the same player went on
record as liking?

## Method

1. Keep reviews of games that exist in the catalogue. Merge duplicate users and keep one review
   per game. This leaves 24,380 users, 53,196 reviews, and 31,993 games.
2. Select users with at least five liked games. Randomly assign 300 to dev and 1,000 to test.
   Everyone else is training data, so no dev or test user influences a fitted model.
3. Hide two liked games for each dev and test user. Systems see only the remaining reviews.
4. Choose parameters on dev. Use test for final numbers only.

User order is shuffled once with a fixed seed, so "the first 300 test users" is a random sample.

## Metrics

| Metric | Meaning |
|---|---|
| Recall@10 | Share of hidden games found in the top 10 |
| NDCG@10 | Like recall, but higher positions count more. The main metric |
| Tail recall@10 | Recall for hidden games outside the 50 most liked in training data |
| Distinct games | Different games recommended across all users |
| Supported signals | Share of LLM claims whose quote was found in the review |
| Titles not in catalogue | Single-prompt titles with no exact match, whether invented or missing |

Each mean has a 95% bootstrap interval over users. Systems are compared through per-user
differences on the same users. An unusable LLM answer scores zero and is counted as a failure.

## Systems

| System | What it tests |
|---|---|
| `popularity` | The reference: does personalisation help at all? |
| `content`, `collaborative` | Each signal alone |
| `hybrid`, `hybrid_discovery` | Rank fusion, with and without popularity |
| `llm_single_prompt` | The obvious approach: paste reviews, ask for titles |
| `llm_v1_rank` | LLM profile, retrieval with its tags, LLM ranking of 50 candidates |
| `llm_v2_add_fans` | Adds each candidate's like count in training data to the ranking prompt |
| `llm_v3_blend` | Blends LLM and retrieval order |
| `llm_v4_no_inferred_tags` | Keeps LLM-guessed tags out of retrieval. The final version |
| `llm_v4_discovery` | The final version in discovery mode |

## Parameter choice

`tastelens tune` tried 12 weight combinations on dev ([all trials](../reports/tuning.json)). The
best NDCG was 0.1720. The chosen balanced weights scored 0.1718 and had higher tail recall (0.010
against 0.006). Differences this small are within noise. Discovery uses the trial with the highest
tail recall.

The LLM versions were also compared on all 300 dev users, including five blend weights and a pool of
100 candidates. The larger pool held more hidden games (56% against 46%) but did not improve the
final ranking. Equal blending was kept: a retrieval weight of 2 scored 0.1772 against 0.1757, which is
within noise, with lower tail recall.

## Cost

All LLM development and evaluation together cost $2.16, of which the 300-user test run cost $0.93.
The published LLM reports show a new cost of $0 because they were regenerated from cached answers
to add the final comparison table. No model output changed.

The 1,000 test users had been scored once with the baselines before the LLM versions were developed.
Those results did not influence any LLM choice.

## Limitations

- **Missing is not disliked.** A good recommendation the player never reviewed counts as a miss, so
  scores understate real usefulness. User ratings from the demo are the complement.
- **Order is unknown.** Many review dates have no year, so hidden games are chosen at random, not
  by time. A player may have reviewed a hidden game before a visible one.
- **The model may know the data.** These reviews are public and may be in an LLM's training data.
  The comparison with `llm_single_prompt` shows what the pipeline adds beyond that knowledge.
- **Active reviewers only.** Results cover people with five or more liked games.
- **Ranking has a ceiling.** The LLM ranker cannot recover a game missing from its 50 candidates.
- **A real quote can still be misread.** The check proves the words exist, not that the
  interpretation is right. That needs human review of a sample.
- **Several comparisons.** Intervals are not corrected for multiple testing.
