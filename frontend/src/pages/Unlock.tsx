import { useState } from "react";

import { ApiError, api } from "../api/client";

interface UnlockProps {
  initialised: boolean;
  onUnlocked: () => void | Promise<void>;
}

export default function Unlock({ initialised, onUnlocked }: UnlockProps) {
  const firstLaunch = !initialised;

  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setError(null);

    if (firstLaunch && password !== confirm) {
      setError("Passwords do not match.");
      return;
    }
    if (firstLaunch && password.length < 8) {
      setError("Pick at least 8 characters for your master password.");
      return;
    }

    setBusy(true);
    try {
      await api.unlock(password, firstLaunch ? confirm : undefined);
      await onUnlocked();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to unlock.");
      setBusy(false);
    }
  }

  return (
    <div className="container" style={{ maxWidth: 460, paddingTop: 60 }}>
      <div className="card stack">
        <h1>{firstLaunch ? "Set master password" : "Unlock"}</h1>
        <div className="subtle">
          {firstLaunch ? (
            <>First launch on this machine. Choose a master password to protect your data.</>
          ) : (
            <>Enter the master password to unlock the application.</>
          )}
        </div>

        <form className="stack" onSubmit={submit}>
          <label className="field">
            <span className="label">Master password</span>
            <input
              className="input"
              type="password"
              autoFocus
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              autoComplete={firstLaunch ? "new-password" : "current-password"}
            />
          </label>
          {firstLaunch ? (
            <label className="field">
              <span className="label">Confirm</span>
              <input
                className="input"
                type="password"
                value={confirm}
                onChange={(e) => setConfirm(e.target.value)}
                autoComplete="new-password"
              />
            </label>
          ) : null}

          {error ? <div className="badge draft">{error}</div> : null}

          {firstLaunch ? (
            <div className="hint">
              <strong>Important:</strong> there is no password recovery. If you forget it, all
              campaigns become permanently unreadable.
            </div>
          ) : null}

          <div className="row" style={{ justifyContent: "flex-end" }}>
            <button className="btn primary" type="submit" disabled={busy || !password.trim()}>
              {busy ? (firstLaunch ? "Initialising…" : "Unlocking…") : firstLaunch ? "Set password" : "Unlock"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
