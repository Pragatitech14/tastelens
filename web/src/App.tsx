import { useMemo, useState } from "react";
import {
  createProfile,
  createRecommendations,
  sendFeedback,
  type Mode,
  type Profile,
  type Recommendation,
} from "./api";
import { EXAMPLE } from "./example";
import { GameSearch } from "./GameSearch";
import { ProfilePanel } from "./ProfilePanel";
import { RecommendationList } from "./RecommendationList";
import { ReviewList } from "./ReviewList";
import type { RatedGame } from "./types";

const MAX_REVIEWS = 30;
const MODES: { value: Mode; label: string; hint: string }[] = [
  { value: "balanced", label: "Best bets", hint: "Includes well-known games" },
  { value: "discovery", label: "Hidden gems", hint: "Ignores popularity" },
];

interface Picks {
  items: Recommendation[];
  usedLlm: boolean;
}

export function App() {
  const [rated, setRated] = useState<RatedGame[]>([]);
  const [profile, setProfile] = useState<{ value: Profile; usedLlm: boolean } | null>(null);
  const [mode, setMode] = useState<Mode>("balanced");
  const [picks, setPicks] = useState<Picks | null>(null);
  const [ratings, setRatings] = useState(new Map<string, boolean>());
  const [busy, setBusy] = useState<"profile" | "picks" | null>(null);
  const [error, setError] = useState<string | null>(null);

  const titles = useMemo(
    () => new Map(rated.map(({ game }) => [game.id, game.title])),
    [rated],
  );
  const reviews = rated.map(({ game, text, recommended }) => ({
    game_id: game.id,
    text,
    recommended,
  }));

  const run = async (step: "profile" | "picks", action: () => Promise<void>) => {
    setBusy(step);
    setError(null);
    try {
      await action();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Something went wrong.");
    } finally {
      setBusy(null);
    }
  };

  const buildProfile = () =>
    run("profile", async () => {
      const result = await createProfile(reviews);
      setProfile({ value: result.profile, usedLlm: result.used_llm });
      setPicks(null);
    });

  const findGames = () =>
    run("picks", async () => {
      if (!profile) return;
      const result = await createRecommendations(reviews, profile.value, mode);
      setPicks({ items: result.recommendations, usedLlm: result.used_llm });
      setRatings(new Map());
    });

  const rate = (item: Recommendation, helpful: boolean) => {
    setRatings((current) => new Map(current).set(item.game.id, helpful));
    // A rating also counts as a verdict, so the next search learns from it.
    setRated((current) =>
      current.length < MAX_REVIEWS
        ? [...current, { game: item.game, text: "", recommended: helpful }]
        : current,
    );
    sendFeedback(item.game.id, helpful, picks?.usedLlm ?? false).catch(() => {
      setError("Your rating was applied here but could not be saved.");
    });
  };

  return (
    <>
      <header>
        <h1>TasteLens</h1>
        <p>
          Describe a few games you have played. TasteLens works out your taste, shows the words it
          relied on, and lets you correct it before it recommends anything.
        </p>
      </header>
      <main>
        <section aria-labelledby="games-heading">
          <h2 id="games-heading">Your games</h2>
          {rated.length < MAX_REVIEWS && (
            <GameSearch
              onSelect={(game) => {
                if (!titles.has(game.id))
                  setRated([{ game, text: "", recommended: true }, ...rated]);
              }}
            />
          )}
          {rated.length === 0 && (
            <button type="button" className="quiet" onClick={() => setRated(EXAMPLE)}>
              Fill in an example player
            </button>
          )}
          <ReviewList items={rated} onChange={setRated} />
          <button
            type="button"
            className="primary"
            disabled={rated.length === 0 || busy !== null}
            onClick={buildProfile}
          >
            {busy === "profile" ? "Reading your reviews…" : "Build my taste profile"}
          </button>
        </section>

        <div className="results">
          {error && (
            <p role="alert" className="error">
              {error}
            </p>
          )}
          {!profile && !error && (
            <p className="empty">Your taste profile will appear here once you add a game.</p>
          )}
          {profile && (
            <section aria-labelledby="profile-heading">
              <h2 id="profile-heading">Your taste</h2>
              {!profile.usedLlm && <p className="muted">Built from game tags, without an AI model.</p>}
              <ProfilePanel
                profile={profile.value}
                titles={titles}
                onChange={(value) => setProfile({ ...profile, value })}
              />
              <fieldset className="modes">
                <legend>What are you looking for?</legend>
                {MODES.map(({ value, label, hint }) => (
                  <label key={value}>
                    <input
                      type="radio"
                      name="mode"
                      checked={mode === value}
                      onChange={() => setMode(value)}
                    />
                    <span>
                      {label} <span className="muted">{hint}</span>
                    </span>
                  </label>
                ))}
              </fieldset>
              <button type="button" className="primary" disabled={busy !== null} onClick={findGames}>
                {busy === "picks" ? "Finding games…" : picks ? "Update my games" : "Find games for me"}
              </button>
            </section>
          )}
          {picks && (
            <section aria-labelledby="picks-heading" aria-live="polite">
              <h2 id="picks-heading">Play next</h2>
              {!picks.usedLlm && <p className="muted">Ranked by statistics, without an AI model.</p>}
              <RecommendationList
                items={picks.items}
                titles={titles}
                ratings={ratings}
                onRate={rate}
              />
            </section>
          )}
        </div>
      </main>
      <footer className="muted">
        TasteLens does not save your reviews. When AI is on, they are sent to OpenAI to answer your
        request, so leave out personal details. Ratings are saved anonymously. Not affiliated with
        Steam or Valve.
      </footer>
    </>
  );
}
