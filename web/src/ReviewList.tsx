import type { RatedGame } from "./types";

interface Props {
  items: RatedGame[];
  onChange: (items: RatedGame[]) => void;
}

export function ReviewList({ items, onChange }: Props) {
  const update = (id: string, change: Partial<RatedGame>) =>
    onChange(items.map((item) => (item.game.id === id ? { ...item, ...change } : item)));

  return (
    <ul className="reviews">
      {items.map(({ game, text, recommended }) => (
        <li key={game.id}>
          <div className="review-head">
            <h3>{game.title}</h3>
            <button
              type="button"
              className="quiet"
              aria-label={`Remove ${game.title}`}
              onClick={() => onChange(items.filter((item) => item.game.id !== game.id))}
            >
              Remove
            </button>
          </div>
          <div className="toggle" role="group" aria-label={`Your verdict on ${game.title}`}>
            {[true, false].map((value) => (
              <button
                key={String(value)}
                type="button"
                aria-pressed={recommended === value}
                onClick={() => update(game.id, { recommended: value })}
              >
                {value ? "Liked it" : "Disliked it"}
              </button>
            ))}
          </div>
          <textarea
            aria-label={`Why you liked or disliked ${game.title}`}
            placeholder="What stood out? (optional)"
            rows={2}
            maxLength={1000}
            value={text}
            onChange={(event) => update(game.id, { text: event.target.value })}
          />
        </li>
      ))}
    </ul>
  );
}
