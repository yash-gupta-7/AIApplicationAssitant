/**
 * Typed fetch-based client for the FastAPI backend.
 *
 * Endpoint shapes (see backend/app/auth/routes.py,
 * backend/app/resumes/routes.py, and backend/app/pipeline/routes.py):
 *
 *   POST /auth/signup { email, password } -> { access_token, token_type } (201)
 *   POST /auth/login  { email, password } -> { access_token, token_type } (200)
 *   POST /resumes (multipart form: name, file) -> { master_resume_id, version } (201)
 *   GET  /resumes -> [{ id, name, created_at }, ...] (200)
 *   GET  /resumes/versions/{version_id}/json -> ResumeJSON (200)
 *   POST /resumes/{version_id}/tailor (multipart form: intensity,
 *        locked_block_ids, jd_text | jd_file, company?, recruiter_name?,
 *        hiring_manager_name?) -> { run_id } (201)
 *   GET  /runs/{run_id} -> { status, new_version_id, change_report,
 *        rejected_edits } (200)
 *
 * All authenticated requests send `Authorization: Bearer <token>`.
 */

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

const TOKEN_KEY = "resume_tailoring_agent_token";

export interface TokenResponse {
  access_token: string;
  token_type: string;
}

export interface MasterResume {
  id: string;
  name: string;
  created_at: string;
}

export interface UploadResumeResponse {
  master_resume_id: string;
  version: number;
}

// --- Tailoring types (see backend/app/latex/json_model.py and
// backend/app/pipeline/routes.py) --------------------------------------

export interface TextBlock {
  id: string;
  kind: "summary" | "bullet" | "project_description" | "heading" | "other";
  text: string;
  latex_span: [number, number];
  locked: boolean;
}

export interface ResumeSection {
  name: string;
  blocks: TextBlock[];
}

export interface ResumeJSON {
  contact: Record<string, string>;
  sections: ResumeSection[];
  raw_tex: string;
}

/** Tailoring intensity levels accepted by `POST /resumes/{version_id}/tailor`
 * (see `app.db.models.TailoringIntensity`). */
export type TailoringIntensity = "conservative" | "moderate" | "aggressive";

export interface StartTailoringPayload {
  intensity: TailoringIntensity;
  /** Block ids the user locked (section-level locks are expanded to their
   * member block ids by the caller before this is built). */
  lockedBlockIds: string[];
  /** Exactly one of `jdText`/`jdFile` should be supplied. */
  jdText?: string;
  jdFile?: File;
  company?: string;
  recruiterName?: string;
  hiringManagerName?: string;
}

export interface StartTailoringResponse {
  run_id: string;
}

export interface TailoringRunResponse {
  status: string;
  new_version_id: string | null;
  change_report: unknown[] | null;
  rejected_edits: string[] | null;
}

export class ApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

// --- Token storage -----------------------------------------------------
//
// MVP TRADEOFF: the JWT is stored in `localStorage`, which is simple and
// works well with a fully client-side auth flow, but it is readable by any
// script running on the page (XSS exposure). Before shipping to production,
// harden this by moving the token into an httpOnly cookie set by a Next.js
// route handler that proxies requests to the FastAPI backend, so client-side
// JavaScript never has direct access to the token.

export function getToken(): string | null {
  if (typeof window === "undefined") return null;
  return window.localStorage.getItem(TOKEN_KEY);
}

export function setToken(token: string): void {
  if (typeof window === "undefined") return;
  window.localStorage.setItem(TOKEN_KEY, token);
}

export function clearToken(): void {
  if (typeof window === "undefined") return;
  window.localStorage.removeItem(TOKEN_KEY);
}

// --- Internal helpers ----------------------------------------------------

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = res.statusText || `Request failed with status ${res.status}`;
    try {
      const body = (await res.json()) as { detail?: unknown };
      if (typeof body?.detail === "string") {
        detail = body.detail;
      } else if (body?.detail) {
        detail = JSON.stringify(body.detail);
      }
    } catch {
      // Response body wasn't JSON (or was empty) — fall back to statusText.
    }
    throw new ApiError(detail, res.status);
  }
  // 204/empty bodies are not expected from these endpoints, but guard anyway.
  const text = await res.text();
  return (text ? JSON.parse(text) : undefined) as T;
}

function authHeaders(): Record<string, string> {
  const token = getToken();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

// --- Public API ------------------------------------------------------------

export async function signup(email: string, password: string): Promise<TokenResponse> {
  const res = await fetch(`${API_URL}/auth/signup`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  });
  return handleResponse<TokenResponse>(res);
}

export async function login(email: string, password: string): Promise<TokenResponse> {
  const res = await fetch(`${API_URL}/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  });
  return handleResponse<TokenResponse>(res);
}

export async function listResumes(): Promise<MasterResume[]> {
  const res = await fetch(`${API_URL}/resumes`, {
    method: "GET",
    headers: { ...authHeaders() },
  });
  return handleResponse<MasterResume[]>(res);
}

export async function uploadResume(file: File, name: string): Promise<UploadResumeResponse> {
  const form = new FormData();
  form.append("name", name);
  form.append("file", file);

  const res = await fetch(`${API_URL}/resumes`, {
    method: "POST",
    // Do NOT set Content-Type here — the browser must set the multipart
    // boundary itself when the body is a FormData instance.
    headers: { ...authHeaders() },
    body: form,
  });
  return handleResponse<UploadResumeResponse>(res);
}

export async function getResumeJson(versionId: string): Promise<ResumeJSON> {
  const res = await fetch(`${API_URL}/resumes/versions/${versionId}/json`, {
    method: "GET",
    headers: { ...authHeaders() },
  });
  return handleResponse<ResumeJSON>(res);
}

export async function startTailoring(
  versionId: string,
  payload: StartTailoringPayload
): Promise<StartTailoringResponse> {
  const form = new FormData();
  form.append("intensity", payload.intensity);
  form.append("locked_block_ids", payload.lockedBlockIds.join(","));
  if (payload.jdFile) {
    form.append("jd_file", payload.jdFile);
  } else {
    form.append("jd_text", payload.jdText ?? "");
  }
  if (payload.company) form.append("company", payload.company);
  if (payload.recruiterName) form.append("recruiter_name", payload.recruiterName);
  if (payload.hiringManagerName) {
    form.append("hiring_manager_name", payload.hiringManagerName);
  }

  const res = await fetch(`${API_URL}/resumes/${versionId}/tailor`, {
    method: "POST",
    // Do NOT set Content-Type here — the browser must set the multipart
    // boundary itself when the body is a FormData instance.
    headers: { ...authHeaders() },
    body: form,
  });
  return handleResponse<StartTailoringResponse>(res);
}

export async function getRun(runId: string): Promise<TailoringRunResponse> {
  const res = await fetch(`${API_URL}/runs/${runId}`, {
    method: "GET",
    headers: { ...authHeaders() },
  });
  return handleResponse<TailoringRunResponse>(res);
}
