import { useEffect, useId, useState } from "react";
import { searchGames, type Game } from "./api";

const DEBOUNCE_MS = 200;

export function GameSearch({ onSelect }: { onSelect: (game: Game) => void }) {
  const id = useId();
  const [query, setQuery] = useState("");
  const [found, setFound] = useState<{ query: string; games: Game[] } | null>(null);
  const [failed, setFailed] = useState(false);
  const trimmed = query.trim();

  useEffect(() => {
    if (trimmed.length < 2) return;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      searchGames(trimmed, controller.signal)
        .then((games) => {
          setFound({ query: trimmed, games });
          setFailed(false);
        })
        .catch(() => {
          if (!controller.signal.aborted) setFailed(true);
        });
    }, DEBOUNCE_MS);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [trimmed]);

  const games = found?.query === trimmed ? found.games : null;

  return (
    <div className="search">
      <label htmlFor={id}>Add a game you have played</label>
      <input
        id={id}
        type="search"
        autoComplete="off"
        placeholder="Search by title"
        value={query}
        maxLength={80}
        onChange={(event) => setQuery(event.target.value)}
      />
      {failed && <p role="alert">Search is not responding. Try again in a moment.</p>}
      {games && (
        <ul className="search-results" aria-label="Matching games">
          {games.length === 0 && <li className="muted">No match. The catalogue ends in 2018.</li>}
          {games.map((game) => (
            <li key={game.id}>
              <button
                type="button"
                onClick={() => {
                  onSelect(game);
                  setQuery("");
                }}
              >
                {game.title} {game.release_year && <span className="muted">{game.release_year}</span>}
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
