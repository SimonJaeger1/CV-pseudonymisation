// Manual TS counterparts of the Pydantic models in backend/.../models/.
// Hand-kept; generating from the backend's OpenAPI schema (openapi-typescript)
// is on the post-thesis polish list.

export type EntityType = "NAME" | "DOB" | "ADDRESS" | "EMAIL" | "PHONE";

export interface AuthState {
  initialised: boolean;
  locked: boolean;
}

export type CampaignStatus = "draft" | "pseudonymised" | "re-identified";

export interface Campaign {
  id: string;
  name: string;
  status: CampaignStatus;
  created_at: string;
  applicant_count: number;
}

export interface IdentifierMapping {
  type: EntityType;
  slot: string;
  value: string;
  id: number | null;
  is_manual: boolean;
}

export interface Applicant {
  pseudonym_id: number;
  source_filename: string;
  pseudonymised_text: string;
  identifiers: IdentifierMapping[];
}

export type LLMProfileName = "local-ollama" | "custom";

export interface LLMProfile {
  name: LLMProfileName;
  endpoint_url: string;
  model: string;
  has_api_key: boolean;
}

export interface Settings {
  active_profile: LLMProfileName;
  profiles: LLMProfile[];
}

export interface TestConnectionResult {
  ok: boolean;
  detail: string;
  models: string[];
}

export interface UploadResult {
  accepted: number;
  skipped: string[];
}

export interface JoinedRow {
  applicant_id: number;
  name: string | null;
  email: string | null;
  phone: string | null;
  address: string | null;
  dob: string | null;
  cloud_fields: Record<string, string>;
}

export interface ReidentifyResult {
  rows: JoinedRow[];
  matched: number;
  unmatched_pseudonym_ids: number[];
  last_response_filename: string | null;
  last_response_uploaded_at: string | null;
}
