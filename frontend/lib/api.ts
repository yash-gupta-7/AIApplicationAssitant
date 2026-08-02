/**
 * Typed fetch-based client for the FastAPI backend.
 *
 * Endpoint shapes (see backend/app/auth/routes.py and
 * backend/app/resumes/routes.py):
 *
 *   POST /auth/signup { email, password } -> { access_token, token_type } (201)
 *   POST /auth/login  { email, password } -> { access_token, token_type } (200)
 *   POST /resumes (multipart form: name, file) -> { master_resume_id, version } (201)
 *   GET  /resumes -> [{ id, name, created_at }, ...] (200)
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
