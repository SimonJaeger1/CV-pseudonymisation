import { useEffect, useState } from "react";
import { Link } from "react-router-dom";

import { ApiError, api } from "../api/client";
import type { Campaign, CampaignStatus } from "../api/types";

const STATUS_LABEL: Record<CampaignStatus, string> = {
  draft: "Draft",
  pseudonymised: "Pseudonymised",
  "re-identified": "Re-identified",
};

export default function CampaignList() {
  const [campaigns, setCampaigns] = useState<Campaign[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  // New-campaign form
  const [showForm, setShowForm] = useState(false);
  const [newId, setNewId] = useState("");
  const [newName, setNewName] = useState("");
  const [creating, setCreating] = useState(false);

  async function load() {
    try {
      setCampaigns(await api.campaigns.list());
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to load campaigns.");
    }
  }

  useEffect(() => {
    load();
  }, []);

  async function createCampaign(event: React.FormEvent) {
    event.preventDefault();
    setError(null);
    setCreating(true);
    try {
      await api.campaigns.create(newId.trim(), newName.trim());
      setNewId("");
      setNewName("");
      setShowForm(false);
      await load();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to create campaign.");
    } finally {
      setCreating(false);
    }
  }

  async function remove(id: string) {
    if (
      !confirm(
        `Delete campaign "${id}"?\n\nAll applicant data for this campaign is permanently erased. There is no undo.`,
      )
    ) {
      return;
    }
    await api.campaigns.delete(id);
    await load();
  }

  return (
    <div className="container stack">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <div>
          <h1>Recruitment campaigns</h1>
        </div>
        <button className="btn primary" type="button" onClick={() => setShowForm((v) => !v)}>
          {showForm ? "Cancel" : "New campaign"}
        </button>
      </div>

      {error ? <div className="badge draft">{error}</div> : null}

      {showForm ? (
        <form className="card stack" onSubmit={createCampaign}>
          <div className="row" style={{ alignItems: "flex-start" }}>
            <label className="field" style={{ flex: 1 }}>
              <span className="label">Campaign ID</span>
              <input
                className="input"
                value={newId}
                onChange={(e) => setNewId(e.target.value)}
                placeholder="2026-04-DE-001"
                pattern="[A-Za-z0-9._-]+"
                required
              />
            </label>
            <label className="field" style={{ flex: 2 }}>
              <span className="label">Display name</span>
              <input
                className="input"
                value={newName}
                onChange={(e) => setNewName(e.target.value)}
                placeholder="Senior Software Engineer (DE)"
                required
              />
            </label>
          </div>
          <div className="row" style={{ justifyContent: "flex-end" }}>
            <button className="btn primary" type="submit" disabled={creating}>
              {creating ? "Creating…" : "Create"}
            </button>
          </div>
        </form>
      ) : null}

      <div className="card">
        {campaigns === null ? (
          <div className="subtle">Loading…</div>
        ) : campaigns.length === 0 ? (
          <div className="subtle">No campaigns yet — create one to start uploading PDFs.</div>
        ) : (
          <table className="data">
            <thead>
              <tr>
                <th>ID</th>
                <th>Name</th>
                <th>Status</th>
                <th>Applicants</th>
                <th>Created</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {campaigns.map((c) => (
                <tr key={c.id}>
                  <td>
                    <Link to={`/campaigns/${encodeURIComponent(c.id)}`}>{c.id}</Link>
                  </td>
                  <td>{c.name}</td>
                  <td>
                    <span className={`badge ${c.status === "re-identified" ? "reidentified" : c.status}`}>
                      {STATUS_LABEL[c.status]}
                    </span>
                  </td>
                  <td>{c.applicant_count}</td>
                  <td className="subtle">{new Date(c.created_at).toLocaleString()}</td>
                  <td>
                    <button className="btn danger" type="button" onClick={() => remove(c.id)}>
                      Delete
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
