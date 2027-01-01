import type { RatedGame } from "./types";

const game = (id: string, title: string) => ({
  id,
  title,
  tags: [],
  release_year: null,
  developer: null,
});

/** A made-up player, so visitors can try the demo without typing. */
export const EXAMPLE: RatedGame[] = [
  {
    game: game("212680", "FTL: Faster Than Light"),
    text: "Every run tells a different story. I love having to live with a bad decision.",
    recommended: true,
  },
  {
    game: game("262060", "Darkest Dungeon"),
    text: "Brutal but fair. The stress system makes me care about each hero.",
    recommended: true,
  },
  {
    game: game("239030", "Papers, Please"),
    text: "Tense moral choices from such a simple idea.",
    recommended: true,
  },
  {
    game: game("227300", "Euro Truck Simulator 2"),
    text: "Relaxing for an hour, then nothing ever happens.",
    recommended: false,
  },
];
