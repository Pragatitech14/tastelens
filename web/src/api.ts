/** Typed client for the TasteLens API. */

export interface Game {
  id: string;
  title: string;
  tags: string[];
  release_year: number | null;
  developer: string | null;
}

export interface Review {
  game_id: string;
  text: string;
  recommended: boolean;
}

export interface Evidence {
  game_id: string;
  quote: string;
}

export interface Signal {
  label: string;
  sentiment: "like" | "dislike";
  tags: string[];
  evidence: Evidence | null;
}

export interface Profile {
  summary: string;
  signals: Signal[];
}

export interface Recommendation {
  game: Game;
  reason: string;
  evidence: Evidence | null;
}

export type Mode = "balanced" | "discovery";

const FALLBACK_ERROR = "Something went wrong. Please try again.";

async function request<T>(path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`/api${path}`, {
    method: body === undefined ? "GET" : "POST",
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
    signal,
  });
  if (!response.ok) {
    const problem: unknown = await response.json().catch(() => null);
    const detail = (problem as { detail?: unknown } | null)?.detail;
    throw new Error(typeof detail === "string" ? detail : FALLBACK_ERROR);
  }
  return (response.status === 204 ? undefined : await response.json()) as T;
}

export const searchGames = (query: string, signal: AbortSignal) =>
  request<Game[]>(`/games?q=${encodeURIComponent(query)}`, undefined, signal);

export const createProfile = (reviews: Review[]) =>
  request<{ profile: Profile; used_llm: boolean }>("/profile", { reviews });

export const createRecommendations = (reviews: Review[], profile: Profile, mode: Mode) =>
  request<{ recommendations: Recommendation[]; used_llm: boolean }>("/recommendations", {
    reviews,
    profile,
    mode,
  });

export const sendFeedback = (gameId: string, helpful: boolean, usedLlm: boolean) =>
  request<undefined>("/feedback", { game_id: gameId, helpful, used_llm: usedLlm });
