import { useEffect, useState } from "react";

import { ApiError, api } from "../api/client";
import type { LLMProfile, LLMProfileName, Settings, TestConnectionResult } from "../api/types";

const PROFILE_LABEL: Record<LLMProfileName, string> = {
  "local-ollama": "Local Ollama",
  custom: "Custom",
};

export default function SettingsPage() {
  const [settings, setSettings] = useState<Settings | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [testResult, setTestResult] = useState<TestConnectionResult | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    api.settings.get().then(setSettings).catch((err) => {
      setError(err instanceof ApiError ? err.message : "Failed to load settings.");
    });
  }, []);

  if (error) return <div className="container"><div className="card badge draft">{error}</div></div>;
  if (!settings) return <div className="container"><div className="subtle">Loading…</div></div>;

  function patchProfile(name: LLMProfileName, patch: Partial<LLMProfile>) {
    setSettings((current) => {
      if (!current) return current;
      const profiles = current.profiles.map((p) => (p.name === name ? { ...p, ...patch } : p));
      return { ...current, profiles };
    });
  }

  async function save() {
    if (!settings) return;
    setBusy(true);
    setError(null);
    try {
      const next = await api.settings.update({
        active_profile: settings.active_profile,
        profiles: settings.profiles,
      });
      setSettings(next);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to save settings.");
    } finally {
      setBusy(false);
    }
  }

  async function test() {
    if (!settings) return;
    const active = settings.profiles.find((p) => p.name === settings.active_profile);
    if (!active) return;
    setBusy(true);
    try {
      setTestResult(
        await api.settings.test({
          profile: active.name,
          endpoint_url: active.endpoint_url,
          model: active.model,
        }),
      );
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="container stack">
      <div>
        <h1>LLM settings</h1>
      </div>

      <div className="card stack">
        <label className="field">
          <span className="label">Active profile</span>
          <select
            className="select"
            value={settings.active_profile}
            onChange={(e) => setSettings({ ...settings, active_profile: e.target.value as LLMProfileName })}
          >
            {settings.profiles.map((p) => (
              <option key={p.name} value={p.name}>
                {PROFILE_LABEL[p.name]} — {p.endpoint_url} ({p.model})
              </option>
            ))}
          </select>
        </label>
        <div className="row" style={{ justifyContent: "flex-end" }}>
          <button className="btn" type="button" onClick={test} disabled={busy}>
            {busy ? "Testing…" : "Test connection"}
          </button>
          <button className="btn primary" type="button" onClick={save} disabled={busy}>
            Save
          </button>
        </div>
        {testResult ? (
          <div className="hint">
            <strong>{testResult.ok ? "OK" : "Failed"}.</strong> {testResult.detail}
            {testResult.models.length ? (
              <div className="subtle" style={{ marginTop: 4 }}>
                Models: {testResult.models.join(", ")}
              </div>
            ) : null}
          </div>
        ) : null}
      </div>

      <div className="stack">
        {settings.profiles.map((p) => (
          <ProfileCard
            key={p.name}
            profile={p}
            onProfileChange={(patch) => patchProfile(p.name, patch)}
            onSettingsRefresh={setSettings}
          />
        ))}
      </div>
    </div>
  );
}

interface ProfileCardProps {
  profile: LLMProfile;
  onProfileChange: (patch: Partial<LLMProfile>) => void;
  onSettingsRefresh: (next: Settings) => void;
}

function ProfileCard({ profile: p, onProfileChange, onSettingsRefresh }: ProfileCardProps) {
  const [apiKeyDraft, setApiKeyDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [feedback, setFeedback] = useState<string | null>(null);

  async function saveKey() {
    setBusy(true);
    setFeedback(null);
    try {
      const next = await api.settings.setApiKey(p.name, apiKeyDraft || null);
      setApiKeyDraft("");
      onSettingsRefresh(next);
      setFeedback(apiKeyDraft ? "API key saved." : "API key removed.");
    } catch (err) {
      setFeedback(err instanceof ApiError ? err.message : "Failed to update API key.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="card stack">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <h2>{PROFILE_LABEL[p.name]}</h2>
        {p.has_api_key ? (
          <span className="badge pseudonymised">API key saved</span>
        ) : (
          <span className="badge">No API key</span>
        )}
      </div>
      <label className="field">
        <span className="label">Endpoint URL (must end in /v1)</span>
        <input
          className="input"
          value={p.endpoint_url}
          onChange={(e) => onProfileChange({ endpoint_url: e.target.value })}
        />
      </label>
      <label className="field">
        <span className="label">Model</span>
        <input
          className="input"
          value={p.model}
          onChange={(e) => onProfileChange({ model: e.target.value })}
        />
      </label>

      <div className="stack" style={{ borderTop: "1px solid var(--border)", paddingTop: 12 }}>
        <label className="field">
          <span className="label">API key (leave empty and save to remove)</span>
          <input
            className="input"
            type="password"
            value={apiKeyDraft}
            placeholder={p.has_api_key ? "•••••• (a key is stored — type to replace)" : "Optional"}
            onChange={(e) => setApiKeyDraft(e.target.value)}
            autoComplete="off"
          />
        </label>
        <div className="row" style={{ justifyContent: "flex-end" }}>
          <button className="btn" type="button" onClick={saveKey} disabled={busy}>
            {apiKeyDraft ? "Save API key" : p.has_api_key ? "Remove API key" : "No change"}
          </button>
        </div>
        {feedback ? <div className="subtle">{feedback}</div> : null}
      </div>
    </div>
  );
}
