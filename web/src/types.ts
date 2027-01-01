import type { Game } from "./api";

/** A game the visitor has added, with their opinion of it. */
export interface RatedGame {
  game: Game;
  text: string;
  recommended: boolean;
}
