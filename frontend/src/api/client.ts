// Thin fetch wrapper. All endpoints are same-origin via the Vite dev proxy
// (vite.config.ts) or, in production, served by FastAPI itself.

import type {
  Applicant,
  AuthState,
  Campaign,
  EntityType,
  LLMProfileName,
  ReidentifyResult,
  Settings,
  TestConnectionResult,
  UploadResult,
} from "./types";

class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
    this.name = "ApiError";
  }
}

/**
 * Custom event dispatched whenever the backend reports the application is
 * locked (HTTP 401 from any gated endpoint). App.tsx listens for this and
 * re-fetches auth state, which routes the user back to the Unlock screen.
 *
 * This catches the case where uvicorn auto-reloads (or the user restarts the
 * backend) — the in-memory master key is gone but the browser tab is still
 * sitting on a logged-in screen.
 */
export const AUTH_REQUIRED_EVENT = "cv-pseudonymiser:auth-required";

function notifyAuthRequired() {
  window.dispatchEvent(new CustomEvent(AUTH_REQUIRED_EVENT));
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: {
      Accept: "application/json",
      ...(init?.body && !(init.body instanceof FormData)
        ? { "Content-Type": "application/json" }
        : {}),
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = (await res.json()) as { detail?: string | Array<{ msg: string }> };
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail)) detail = body.detail.map((d) => d.msg).join("; ");
    } catch {
      /* ignore */
    }
    // 401 on anything other than the unlock endpoint itself means the backend
    // got locked under our feet (e.g. auto-reload, manual restart). Tell the
    // shell so it can re-evaluate auth and route to Unlock.
    if (res.status === 401 && !path.startsWith("/api/unlock")) {
      notifyAuthRequired();
    }
    throw new ApiError(res.status, detail);
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

async function blob(path: string, init?: RequestInit): Promise<{ blob: Blob; filename: string }> {
  const res = await fetch(path, init);
  if (!res.ok) throw new ApiError(res.status, res.statusText);
  const cd = res.headers.get("Content-Disposition") ?? "";
  const match = cd.match(/filename="?([^";]+)"?/);
  return { blob: await res.blob(), filename: match ? match[1] : "download" };
}

export const api = {
  health: () => request<{ status: string; version: string }>("/api/health"),

  authState: () => request<AuthState>("/api/auth/state"),

  unlock: (password: string, confirm?: string) =>
    request<{ ok: boolean; initialised: boolean }>("/api/unlock", {
      method: "POST",
      body: JSON.stringify(confirm !== undefined ? { password, confirm } : { password }),
    }),

  lock: () => request<{ ok: boolean }>("/api/lock", { method: "POST" }),

  heartbeat: () => request<void>("/api/heartbeat", { method: "POST" }),

  campaigns: {
    list: () => request<Campaign[]>("/api/campaigns"),
    create: (id: string, name: string) =>
      request<Campaign>("/api/campaigns", {
        method: "POST",
        body: JSON.stringify({ id, name }),
      }),
    get: (id: string) => request<Campaign>(`/api/campaigns/${encodeURIComponent(id)}`),
    delete: (id: string) =>
      request<void>(`/api/campaigns/${encodeURIComponent(id)}`, { method: "DELETE" }),
    applicants: (id: string) =>
      request<Applicant[]>(`/api/campaigns/${encodeURIComponent(id)}/applicants`),
    upload: (id: string, files: File[]) => {
      const fd = new FormData();
      for (const f of files) fd.append("files", f, f.name);
      return request<UploadResult>(`/api/campaigns/${encodeURIComponent(id)}/upload`, {
        method: "POST",
        body: fd,
      });
    },
    exportJson: (id: string) => blob(`/api/campaigns/${encodeURIComponent(id)}/export`),
    addManualIdentifier: (
      id: string,
      pseudonymId: number,
      payload: { type: EntityType; start: number; end: number },
    ) =>
      request<Applicant>(
        `/api/campaigns/${encodeURIComponent(id)}/applicants/${pseudonymId}/manual-identifier`,
        {
          method: "POST",
          body: JSON.stringify(payload),
        },
      ),
    deleteManualIdentifier: (id: string, pseudonymId: number, identifierId: number) =>
      request<Applicant>(
        `/api/campaigns/${encodeURIComponent(id)}/applicants/${pseudonymId}/identifiers/${identifierId}`,
        { method: "DELETE" },
      ),
    reidentify: (id: string, file: File) => {
      const fd = new FormData();
      fd.append("cloud_response", file, file.name);
      return request<ReidentifyResult>(
        `/api/campaigns/${encodeURIComponent(id)}/reidentify`,
        { method: "POST", body: fd },
      );
    },
    getReidentified: async (id: string): Promise<ReidentifyResult | null> => {
      try {
        return await request<ReidentifyResult>(
          `/api/campaigns/${encodeURIComponent(id)}/reidentified`,
        );
      } catch (err) {
        // 404 = no cloud response stored yet for this campaign — render the
        // empty state. Other errors propagate.
        if (err instanceof ApiError && err.status === 404) return null;
        throw err;
      }
    },
  },

  settings: {
    get: () => request<Settings>("/api/settings"),
    update: (update: Partial<Pick<Settings, "active_profile" | "profiles">>) =>
      request<Settings>("/api/settings", {
        method: "PUT",
        body: JSON.stringify(update),
      }),
    setApiKey: (profile: LLMProfileName, apiKey: string | null) =>
      request<Settings>("/api/settings/api-key", {
        method: "PUT",
        body: JSON.stringify({ profile, api_key: apiKey }),
      }),
    test: (override?: { profile?: LLMProfileName; endpoint_url?: string; model?: string }) =>
      request<TestConnectionResult>("/api/settings/test", {
        method: "POST",
        body: override ? JSON.stringify(override) : undefined,
      }),
  },
};

export { ApiError };
