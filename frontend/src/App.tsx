import { useEffect, useRef, useState } from "react";
import { NavLink, Navigate, Route, Routes } from "react-router-dom";

import { AUTH_REQUIRED_EVENT, ApiError, api } from "./api/client";
import type { AuthState } from "./api/types";
import CampaignDetail from "./pages/CampaignDetail";
import CampaignList from "./pages/CampaignList";
import SettingsPage from "./pages/Settings";
import Unlock from "./pages/Unlock";

// While the user is interacting (mouse / keyboard / scroll), POST
// /api/heartbeat once a minute so the backend's 5-min idle timer keeps
// sliding. Without this, long passive reads — e.g. studying a CV before
// marking missed PII — would trip the auto-lock with the user right there.
const ACTIVITY_PING_INTERVAL_MS = 60_000; // every 60 s
const ACTIVITY_RECENCY_MS = 90_000; // ping only if user interacted in the last 90 s
const ACTIVITY_EVENTS = [
  "mousemove",
  "keydown",
  "pointerdown",
  "scroll",
  "wheel",
  "touchstart",
] as const;

export default function App() {
  const [authState, setAuthState] = useState<AuthState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const lastActivityAtRef = useRef<number>(Date.now());

  async function refreshAuth() {
    try {
      setAuthState(await api.authState());
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    }
  }

  useEffect(() => {
    refreshAuth();
    // If any API call returns 401, the backend got locked under our feet
    // (e.g. uvicorn auto-reload). Re-evaluate auth state, which will render
    // the Unlock screen.
    const handler = () => {
      void refreshAuth();
    };
    window.addEventListener(AUTH_REQUIRED_EVENT, handler);
    return () => window.removeEventListener(AUTH_REQUIRED_EVENT, handler);
  }, []);

  // Activity-driven heartbeat. Only mounts while the app is unlocked —
  // otherwise the heartbeat would 401 and trigger AUTH_REQUIRED noise on
  // the Unlock screen.
  useEffect(() => {
    if (!authState || authState.locked) return;

    const markActive = () => {
      lastActivityAtRef.current = Date.now();
    };
    // Passive listeners — these fire on every mousemove and we don't want
    // to add scroll-jank or block default behaviour.
    for (const ev of ACTIVITY_EVENTS) {
      window.addEventListener(ev, markActive, { passive: true });
    }

    const interval = window.setInterval(() => {
      const sinceActivity = Date.now() - lastActivityAtRef.current;
      if (sinceActivity > ACTIVITY_RECENCY_MS) return; // user has gone idle — let the backend lock
      // Fire-and-forget. A 401 would route through AUTH_REQUIRED_EVENT and
      // is handled by refreshAuth above.
      void api.heartbeat().catch(() => {
        // Network blip or 401 — both already surfaced via the ApiError
        // path; nothing to do here.
      });
    }, ACTIVITY_PING_INTERVAL_MS);

    return () => {
      for (const ev of ACTIVITY_EVENTS) {
        window.removeEventListener(ev, markActive);
      }
      window.clearInterval(interval);
    };
  }, [authState]);

  async function lock() {
    await api.lock();
    await refreshAuth();
  }

  if (error) {
    return (
      <div className="container">
        <div className="card stack">
          <h1>Backend unreachable</h1>
          <div className="badge draft">{error}</div>
          <div className="subtle">Make sure the FastAPI backend is running on port 8000.</div>
        </div>
      </div>
    );
  }
  if (!authState) return <div className="container subtle">Connecting…</div>;

  if (authState.locked) {
    return <Unlock initialised={authState.initialised} onUnlocked={refreshAuth} />;
  }

  return (
    <div className="app-shell">
      <header className="app-header">
        <div>
          <span className="brand">CV Pseudonymiser</span>
        </div>
        <nav>
          <NavLink to="/campaigns" className={({ isActive }) => (isActive ? "active" : "")}>
            Campaigns
          </NavLink>
          <NavLink to="/settings" className={({ isActive }) => (isActive ? "active" : "")}>
            Settings
          </NavLink>
          <button className="btn" type="button" onClick={lock} style={{ padding: "2px 10px" }}>
            Lock
          </button>
        </nav>
      </header>
      <main>
        <Routes>
          <Route index element={<Navigate to="/campaigns" replace />} />
          <Route path="/campaigns" element={<CampaignList />} />
          <Route path="/campaigns/:id" element={<CampaignDetail />} />
          <Route path="/settings" element={<SettingsPage />} />
          <Route path="*" element={<Navigate to="/campaigns" replace />} />
        </Routes>
      </main>
    </div>
  );
}
