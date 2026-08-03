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
 *   GET  /resumes/{master_resume_id}/versions -> [{ id, version_number,
 *        parent_version_id, created_at }, ...] (200)
 *   POST /resumes/{master_resume_id}/versions/{version_id}/restore ->
 *        { master_resume_id, version } (201)
 *   GET  /resumes/{master_resume_id}/versions/{v1}/compare/{v2} ->
 *        { sections: [{ name, word_diff }] } (200, Task 26)
 *   GET  /resumes/versions/{version_id}/json -> ResumeJSON (200)
 *   POST /resumes/{version_id}/tailor (multipart form: intensity,
 *        locked_block_ids, jd_text | jd_file, company?, recruiter_name?,
 *        hiring_manager_name?) -> { run_id } (201)
 *   GET  /runs/{run_id} -> { status, new_version_id, change_report,
 *        rejected_edits } (200)
 *   GET  /runs/{run_id}/download/{artifact} (backend/app/reports/routes.py,
 *        Task 22) -> one of six output artifacts for a completed run:
 *        `tex` (text/x-tex), `pdf` (application/pdf), `ats_report` /
 *        `quality_report` / `diff_report` (application/json, the
 *        `ATSReport` / `QualityReport` / `{change_report, rejected_edits}`
 *        payloads respectively), `linkedin_message` (text/plain, just the
 *        message body). 404s if the run/artifact doesn't exist or wasn't
 *        produced for this run (e.g. `linkedin_message` when generation
 *        failed) -- callers should treat a 404 here as "unavailable", not
 *        a hard error.
 *
 *        NOTE (Task 25 discrepancy): the Task 25 brief describes the
 *        review page as consuming `ats_report`/`quality_report`/
 *        `linkedin_message` directly off the `GET /runs/{run_id}` payload.
 *        That is not what the backend actually returns --
 *        `TailoringRunResponse` (`backend/app/pipeline/routes.py`) only
 *        has `status`/`new_version_id`/`change_report`/`rejected_edits`.
 *        The three report artifacts only exist via this download endpoint
 *        (Task 22), so the review page fetches them separately via
 *        `getAtsReport`/`getQualityReport`/`getLinkedInMessage` below.
 *
 *        This endpoint also requires `Authorization: Bearer <token>`
 *        (`get_current_user` via `HTTPBearer`, same as every other route),
 *        which a plain `<a href>` cannot send -- a bare link would 401.
 *        `downloadArtifact` below fetches the artifact with the auth
 *        header, then triggers a client-side blob download instead.
 *
 * All authenticated requests send `Authorization: Bearer <token>`.
 */

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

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

// --- Version history / compare types (see backend/app/resumes/routes.py's
// `get_versions`/`restore_resume_version`/`compare_resume_versions`,
// Tasks 5 and 26) --------------------------------------------------------

export interface ResumeVersionSummary {
  id: string;
  version_number: number;
  parent_version_id: string | null;
  created_at: string;
}

export interface RestoreVersionResponse {
  master_resume_id: string;
  version: number;
}

export interface SectionDiff {
  name: string;
  word_diff: DiffToken[];
}

export interface VersionCompareResult {
  sections: SectionDiff[];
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
export type TailoringIntensity = "conservative" | "balanced" | "aggressive";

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

// --- Diff / change-report types (see backend/app/diffing/diff_engine.py)
// -------------------------------------------------------------------------

export interface DiffToken {
  text: string;
  op: "equal" | "insert" | "delete";
}

export interface ChangeReportEntry {
  block_id: string;
  original: string;
  updated: string;
  reason: string;
  word_diff: DiffToken[];
}

export interface TailoringRunResponse {
  status: string;
  new_version_id: string | null;
  change_report: ChangeReportEntry[] | null;
  rejected_edits: string[] | null;
}

export interface FinalizeRunResponse {
  new_version_id: string;
  change_report: ChangeReportEntry[];
}

// --- Report types (see backend/app/ats/report.py and
// backend/app/quality/analyzer.py) --------------------------------------

export interface ATSReport {
  score: number;
  keyword_coverage: Record<string, boolean>;
  missing_keywords: string[];
  strengths: string[];
  weaknesses: string[];
  suggestions: string[];
}

export type QualityIssueType =
  | "weak_verb"
  | "passive_voice"
  | "grammar"
  | "repetition"
  | "long_sentence"
  | "clarity";

export interface QualityFinding {
  block_id: string;
  issue_type: QualityIssueType;
  detail: string;
  suggestion: string;
}

export interface QualityReport {
  overall_score: number;
  findings: QualityFinding[];
}

/** The six artifacts `GET /runs/{run_id}/download/{artifact}` can serve
 * (see `backend/app/reports/routes.py::_VALID_ARTIFACTS`). */
export type DownloadArtifact =
  | "tex"
  | "pdf"
  | "ats_report"
  | "quality_report"
  | "diff_report"
  | "linkedin_message";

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

export async function listVersions(masterResumeId: string): Promise<ResumeVersionSummary[]> {
  const res = await fetch(`${API_URL}/resumes/${masterResumeId}/versions`, {
    method: "GET",
    headers: { ...authHeaders() },
  });
  return handleResponse<ResumeVersionSummary[]>(res);
}

export async function restoreVersion(
  masterResumeId: string,
  versionId: string
): Promise<RestoreVersionResponse> {
  const res = await fetch(
    `${API_URL}/resumes/${masterResumeId}/versions/${versionId}/restore`,
    {
      method: "POST",
      headers: { ...authHeaders() },
    }
  );
  return handleResponse<RestoreVersionResponse>(res);
}

export async function compareVersions(
  masterResumeId: string,
  versionId1: string,
  versionId2: string
): Promise<VersionCompareResult> {
  const res = await fetch(
    `${API_URL}/resumes/${masterResumeId}/versions/${versionId1}/compare/${versionId2}`,
    {
      method: "GET",
      headers: { ...authHeaders() },
    }
  );
  return handleResponse<VersionCompareResult>(res);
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

/** Keep only a user-approved subset of a completed run's already-validated
 * edits (`POST /runs/{run_id}/finalize`); every other edit reverts to its
 * original wording in a newly-persisted resume version. This never
 * re-validates or submits new content -- only decides which already-passed
 * edits to keep. */
export async function finalizeRun(
  runId: string,
  acceptedBlockIds: string[]
): Promise<FinalizeRunResponse> {
  const res = await fetch(`${API_URL}/runs/${runId}/finalize`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify({ accepted_block_ids: acceptedBlockIds }),
  });
  return handleResponse<FinalizeRunResponse>(res);
}

// --- Report artifacts (Task 22's download endpoints; see the discrepancy
// note at the top of this file) -----------------------------------------

export async function getAtsReport(runId: string): Promise<ATSReport> {
  const res = await fetch(`${API_URL}/runs/${runId}/download/ats_report`, {
    method: "GET",
    headers: { ...authHeaders() },
  });
  return handleResponse<ATSReport>(res);
}

export async function getQualityReport(runId: string): Promise<QualityReport> {
  const res = await fetch(`${API_URL}/runs/${runId}/download/quality_report`, {
    method: "GET",
    headers: { ...authHeaders() },
  });
  return handleResponse<QualityReport>(res);
}

/** `linkedin_message` is served as `text/plain` (just the message body),
 * not JSON, so this can't reuse `handleResponse`. */
export async function getLinkedInMessage(runId: string): Promise<string> {
  const res = await fetch(`${API_URL}/runs/${runId}/download/linkedin_message`, {
    method: "GET",
    headers: { ...authHeaders() },
  });
  if (!res.ok) {
    let detail = res.statusText || `Request failed with status ${res.status}`;
    try {
      const body = (await res.json()) as { detail?: unknown };
      if (typeof body?.detail === "string") detail = body.detail;
    } catch {
      // Non-JSON/empty error body — fall back to statusText.
    }
    throw new ApiError(detail, res.status);
  }
  return res.text();
}

const _DOWNLOAD_FILENAMES: Record<DownloadArtifact, string> = {
  tex: "tailored_resume.tex",
  pdf: "tailored_resume.pdf",
  ats_report: "ats_report.json",
  quality_report: "quality_report.json",
  diff_report: "diff_report.json",
  linkedin_message: "linkedin_message.txt",
};

/** Fetches one of a run's six downloadable artifacts with the auth header
 * attached (a bare `<a href>` can't send `Authorization`, so the download
 * links in the review UI intercept the click and call this instead), then
 * triggers a client-side save via a temporary object URL. */
export async function downloadArtifact(
  runId: string,
  artifact: DownloadArtifact
): Promise<void> {
  const res = await fetch(`${API_URL}/runs/${runId}/download/${artifact}`, {
    method: "GET",
    headers: { ...authHeaders() },
  });
  if (!res.ok) {
    let detail = res.statusText || `Request failed with status ${res.status}`;
    try {
      const body = (await res.json()) as { detail?: unknown };
      if (typeof body?.detail === "string") detail = body.detail;
    } catch {
      // Non-JSON/empty error body — fall back to statusText.
    }
    throw new ApiError(detail, res.status);
  }
  const blob = await res.blob();
  const url = window.URL.createObjectURL(blob);
  try {
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = _DOWNLOAD_FILENAMES[artifact];
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
  } finally {
    window.URL.revokeObjectURL(url);
  }
}
