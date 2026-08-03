"use client";

/**
 * Design note: matches the pattern established by `app/dashboard/page.tsx`
 * (Task 23) -- a client component, since the JWT lives in `localStorage`
 * and is only readable in the browser. This page checks for a token on
 * mount, redirects to `/login` if missing, then loads the resume
 * version's structured JSON so `SectionLockPanel` can render lock
 * checkboxes.
 */

import { useEffect, useMemo, useState, type FormEvent } from "react";
import { useParams, useRouter } from "next/navigation";
import JDInput, { EMPTY_JD_INPUT_VALUE, type JDInputValue } from "@/components/JDInput";
import SectionLockPanel from "@/components/SectionLockPanel";
import {
  ApiError,
  type ResumeJSON,
  type TailoringIntensity,
  clearToken,
  getResumeJson,
  getRun,
  getToken,
  startTailoring,
} from "@/lib/api";

const POLL_INTERVAL_MS = 1500;
const POLL_TIMEOUT_MS = 60_000;

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export default function TailorPage() {
  const router = useRouter();
  const params = useParams<{ versionId: string }>();
  const versionId = params.versionId;

  const [resume, setResume] = useState<ResumeJSON | null>(null);
  const [resumeLoading, setResumeLoading] = useState(true);
  const [resumeError, setResumeError] = useState<string | null>(null);

  const [jd, setJd] = useState<JDInputValue>(EMPTY_JD_INPUT_VALUE);
  const [intensity, setIntensity] = useState<TailoringIntensity>("balanced");
  const [lockedBlockIds, setLockedBlockIds] = useState<Set<string>>(new Set());

  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);

  useEffect(() => {
    if (!getToken()) {
      router.push("/login");
      return;
    }

    let cancelled = false;

    async function load() {
      setResumeLoading(true);
      setResumeError(null);
      try {
        const data = await getResumeJson(versionId);
        if (!cancelled) setResume(data);
      } catch (err) {
        if (cancelled) return;
        if (err instanceof ApiError && err.status === 401) {
          clearToken();
          router.push("/login");
          return;
        }
        setResumeError(
          err instanceof ApiError ? err.message : "Failed to load resume sections."
        );
      } finally {
        if (!cancelled) setResumeLoading(false);
      }
    }

    void load();
    return () => {
      cancelled = true;
    };
    // Only re-run if the version id or router identity changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [versionId, router]);

  const jdIsValid = useMemo(() => {
    if (jd.mode === "paste") return jd.text.trim().length > 0;
    return jd.file !== null;
  }, [jd]);

  /** Poll `GET /runs/{run_id}` until it leaves the "pending" state (or a
   * "running" state — the backend's tailoring endpoint runs the pipeline
   * synchronously per Task 19, so by the time `startTailoring` resolves
   * the run has typically already finished; this loop still polls for
   * real, in case a future queue-backed implementation makes it actually
   * asynchronous, per the brief). Throws on timeout so the caller can
   * surface an error instead of hanging forever.
   */
  async function pollRunUntilSettled(runId: string) {
    const deadline = Date.now() + POLL_TIMEOUT_MS;
    for (;;) {
      const run = await getRun(runId);
      if (run.status !== "pending" && run.status !== "running") {
        return run;
      }
      if (Date.now() > deadline) {
        throw new Error("Timed out waiting for the tailoring run to finish.");
      }
      await sleep(POLL_INTERVAL_MS);
    }
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setSubmitError(null);

    if (!jdIsValid) {
      setSubmitError("Please paste a job description or upload a file.");
      return;
    }

    setSubmitting(true);
    try {
      const { run_id: runId } = await startTailoring(versionId, {
        intensity,
        lockedBlockIds: Array.from(lockedBlockIds),
        jdText: jd.mode === "paste" ? jd.text : undefined,
        jdFile: jd.mode === "file" ? jd.file ?? undefined : undefined,
        company: jd.company.trim() || undefined,
        recruiterName: jd.recruiterName.trim() || undefined,
        hiringManagerName: jd.hiringManagerName.trim() || undefined,
      });

      const finished = await pollRunUntilSettled(runId);

      if (finished.status !== "complete") {
        setSubmitError("The tailoring run failed. Please try again.");
        return;
      }

      router.push(`/tailor/runs/${runId}/review`);
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        clearToken();
        router.push("/login");
        return;
      }
      setSubmitError(
        err instanceof ApiError || err instanceof Error
          ? err.message
          : "Failed to start the tailoring run. Please try again."
      );
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <main className="min-h-screen p-12">
      <div className="mx-auto max-w-3xl">
        <h1 className="text-2xl font-bold mb-8">Tailor your resume</h1>

        <form onSubmit={handleSubmit} className="flex flex-col gap-6" data-testid="tailor-form">
          <JDInput value={jd} onChange={setJd} />

          <SectionLockPanel
            resume={resume}
            loading={resumeLoading}
            error={resumeError}
            lockedBlockIds={lockedBlockIds}
            onChange={setLockedBlockIds}
          />

          <label className="flex flex-col gap-1 max-w-xs">
            <span className="text-sm font-medium">Tailoring intensity</span>
            <select
              value={intensity}
              onChange={(event) => setIntensity(event.target.value as TailoringIntensity)}
              className="border rounded px-3 py-2"
              data-testid="intensity-select"
            >
              <option value="conservative">Conservative</option>
              <option value="balanced">Balanced</option>
              <option value="aggressive">Aggressive</option>
            </select>
          </label>

          {submitError && (
            <p className="text-red-600" role="alert">
              {submitError}
            </p>
          )}

          <button
            type="submit"
            disabled={submitting || resumeLoading}
            className="self-start bg-black text-white rounded px-4 py-2 disabled:opacity-50"
            data-testid="tailor-submit"
          >
            {submitting ? "Tailoring..." : "Start tailoring"}
          </button>
        </form>
      </div>
    </main>
  );
}
