import type { Evidence } from "./api";

/** The visitor's own words, highlighted wherever they back up a claim. */
export function Quote({ evidence, titles }: { evidence: Evidence; titles: Map<string, string> }) {
  return (
    <p className="quote">
      <q>{evidence.quote}</q> <cite>{titles.get(evidence.game_id) ?? "your review"}</cite>
    </p>
  );
}
