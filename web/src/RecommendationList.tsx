import type { Recommendation } from "./api";
import { Quote } from "./Quote";

interface Props {
  items: Recommendation[];
  titles: Map<string, string>;
  ratings: Map<string, boolean>;
  onRate: (item: Recommendation, helpful: boolean) => void;
}

export function RecommendationList({ items, titles, ratings, onRate }: Props) {
  return (
    <ol className="recommendations">
      {items.map((item) => {
        const { game, reason, evidence } = item;
        const rating = ratings.get(game.id);
        return (
          <li key={game.id}>
            <h3>
              <a href={`https://store.steampowered.com/app/${game.id}/`} target="_blank" rel="noreferrer">
                {game.title}
              </a>{" "}
              {game.release_year && <span className="muted">{game.release_year}</span>}
            </h3>
            <p>{reason}</p>
            {evidence && <Quote evidence={evidence} titles={titles} />}
            <div className="toggle" role="group" aria-label={`Rate ${game.title}`}>
              {[true, false].map((helpful) => (
                <button
                  key={String(helpful)}
                  type="button"
                  aria-pressed={rating === helpful}
                  disabled={rating !== undefined}
                  onClick={() => onRate(item, helpful)}
                >
                  {helpful ? "Good pick" : "Not for me"}
                </button>
              ))}
            </div>
          </li>
        );
      })}
    </ol>
  );
}
