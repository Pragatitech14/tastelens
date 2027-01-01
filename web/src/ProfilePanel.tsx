import { useState } from "react";
import type { Profile, Signal } from "./api";
import { Quote } from "./Quote";

interface Props {
  profile: Profile;
  titles: Map<string, string>;
  onChange: (profile: Profile) => void;
}

const HEADINGS = { like: "You enjoy", dislike: "You avoid" } as const;

export function ProfilePanel({ profile, titles, onChange }: Props) {
  const [label, setLabel] = useState("");
  const remove = (signal: Signal) =>
    onChange({ ...profile, signals: profile.signals.filter((other) => other !== signal) });

  const add = (sentiment: Signal["sentiment"]) => {
    const text = label.trim();
    if (!text) return;
    onChange({
      ...profile,
      signals: [...profile.signals, { label: text, sentiment, tags: [text], evidence: null }],
    });
    setLabel("");
  };

  return (
    <>
      <p className="summary">{profile.summary}</p>
      {(["like", "dislike"] as const).map((sentiment) => {
        const signals = profile.signals.filter((signal) => signal.sentiment === sentiment);
        if (signals.length === 0) return null;
        return (
          <section key={sentiment} className={`signals ${sentiment}`}>
            <h3>{HEADINGS[sentiment]}</h3>
            <ul>
              {signals.map((signal) => (
                <li key={signal.label}>
                  <div className="signal-head">
                    <strong>{signal.label}</strong>
                    <button
                      type="button"
                      className="quiet"
                      aria-label={`Remove ${signal.label}`}
                      onClick={() => remove(signal)}
                    >
                      Not me
                    </button>
                  </div>
                  {signal.evidence && <Quote evidence={signal.evidence} titles={titles} />}
                </li>
              ))}
            </ul>
          </section>
        );
      })}
      {profile.signals.length < 20 && (
        <div className="add-signal">
          <input
            aria-label="Add a tag to your profile"
            placeholder="Add a tag, such as Stealth"
            maxLength={60}
            value={label}
            onChange={(event) => setLabel(event.target.value)}
          />
          <button type="button" disabled={!label.trim()} onClick={() => add("like")}>
            Enjoy
          </button>
          <button type="button" disabled={!label.trim()} onClick={() => add("dislike")}>
            Avoid
          </button>
        </div>
      )}
    </>
  );
}
