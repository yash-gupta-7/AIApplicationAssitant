"use client";

/**
 * Review page for a completed tailoring run: word-level diffs, per-edit
 * change explanations (plus rejected edits), the ATS/quality reports, the
 * LinkedIn message, and download links for all six output artifacts.
 *
 * Design note (matches `app/tailor/[versionId]/page.tsx`, Task 24): a
 * client component, since the JWT lives in `localStorage`.
 *
 * DATA-SOURCE DISCREPANCY (see the long comment above `getAtsReport` etc.
 * in `lib/api.ts`): the Task 25 brief describes this page as consuming
 * `ats_report`/`quality_report`/`linkedin_message` straight off `GET
 * /runs/{run_id}`. The backend's `TailoringRunResponse` has no such
 * fields -- only `status`/`new_version_id`/`change_report`/
 * `rejected_edits`. This page instead fetches those three artifacts
 * separately via Task 22's `GET /runs/{run_id}/download/{artifact}`
 * endpoints, treating a 404 (artifact never produced for this run) as
 * "unavailable" rather than a page-breaking error.
 *
 * DOWNLOAD-AUTH NOTE: `GET /runs/{run_id}/download/{artifact}` requires a
 * `Authorization: Bearer <token>` header (see `app.auth.deps.get_current_user`
 * via `HTTPBearer`), which a plain browser navigation from a bare
 * `<a href>` click cannot send -- that would 401. Each download link below
 * still has a real `href` pointing at the correct backend URL (so it's
 * inspectable/testable), but its `onClick` intercepts the click and calls
 * `downloadArtifact`, which fetches with the auth header and saves the
 * response as a blob instead.
 */

import { useEffect, useState, type MouseEvent } from "react";
import { useParams, useRouter } from "next/navigation";
import ChangeExplanationCard, {
  RejectedEditBadge,
} from "@/components/ChangeExplanationCard";
import ATSReportPanel from "@/components/ATSReportPanel";
import QualityReportPanel from "@/components/QualityReportPanel";
import LinkedInMessageCard from "@/components/LinkedInMessageCard";
import {
  API_URL,
  ApiError,
  clearToken,
  downloadArtifact,
  finalizeRun,
  getAtsReport,
  getLinkedInMessage,
  getQualityReport,
  getRun,
  getToken,
  type ATSReport,
  type ChangeReportEntry,
  type DownloadArtifact,
  type QualityReport,
} from "@/lib/api";

const DOWNLOAD_ARTIFACTS: { artifact: DownloadArtifact; label: string }[] = [
  { artifact: "tex", label: "Download .tex" },
  { artifact: "pdf", label: "Download PDF" },
  { artifact: "ats_report", label: "Download ATS report" },
  { artifact: "quality_report", label: "Download quality report" },
  { artifact: "diff_report", label: "Download diff report" },
  { artifact: "linkedin_message", label: "Download LinkedIn message" },
];

/** Fetches one report artifact, translating a 404 (artifact never produced
 * for this run) into `null` ("unavailable") rather than an error that
 * blocks the rest of the page from rendering. */
async function fetchOptional<T>(fn: () => Promise<T>): Promise<T | null> {
  try {
    return await fn();
  } catch (err) {
    if (err instanceof ApiError && err.status === 404) return null;
    throw err;
  }
}

export default function ReviewPage() {
  const router = useRouter();
  const params = useParams<{ runId: string }>();
  const runId = params.runId;

  const [changeReport, setChangeReport] = useState<ChangeReportEntry[]>([]);
  const [rejectedEdits, setRejectedEdits] = useState<string[]>([]);
  const [atsReport, setAtsReport] = useState<ATSReport | null>(null);
  const [qualityReport, setQualityReport] = useState<QualityReport | null>(null);
  const [linkedInMessage, setLinkedInMessage] = useState<string | null>(null);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [downloadError, setDownloadError] = useState<string | null>(null);

  // Every change_report entry already passed the backend validator, so
  // defaulting to "accepted" means the finalized resume matches today's
  // behavior (all validated edits applied) until the user opts specific
  // ones out.
  const [acceptedBlockIds, setAcceptedBlockIds] = useState<Set<string>>(new Set());
  const [finalizing, setFinalizing] = useState(false);
  const [finalizeError, setFinalizeError] = useState<string | null>(null);
  const [finalizedVersionId, setFinalizedVersionId] = useState<string | null>(null);

  useEffect(() => {
    if (!getToken()) {
      router.push("/login");
      return;
    }

    let cancelled = false;

    async function load() {
      setLoading(true);
      setError(null);
      try {
        const run = await getRun(runId);
        if (cancelled) return;
        const entries = run.change_report ?? [];
        setChangeReport(entries);
        setRejectedEdits(run.rejected_edits ?? []);
        setAcceptedBlockIds(new Set(entries.map((entry) => entry.block_id)));

        const [ats, quality, linkedin] = await Promise.all([
          fetchOptional(() => getAtsReport(runId)),
          fetchOptional(() => getQualityReport(runId)),
          fetchOptional(() => getLinkedInMessage(runId)),
        ]);
        if (cancelled) return;
        setAtsReport(ats);
        setQualityReport(quality);
        setLinkedInMessage(linkedin);
      } catch (err) {
        if (cancelled) return;
        if (err instanceof ApiError && err.status === 401) {
          clearToken();
          router.push("/login");
          return;
        }
        setError(err instanceof ApiError ? err.message : "Failed to load this run.");
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    void load();
    return () => {
      cancelled = true;
    };
    // Only re-run if the run id or router identity changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [runId, router]);

  async function handleDownload(
    event: MouseEvent<HTMLAnchorElement>,
    artifact: DownloadArtifact
  ) {
    // A bare navigation to `href` would hit the backend with no
    // Authorization header and 401 -- fetch with auth and save as a blob
    // instead (see the DOWNLOAD-AUTH NOTE above).
    event.preventDefault();
    setDownloadError(null);
    try {
      await downloadArtifact(runId, artifact);
    } catch (err) {
      setDownloadError(
        err instanceof ApiError ? err.message : `Failed to download ${artifact}.`
      );
    }
  }

  function toggleAccepted(blockId: string) {
    setFinalizedVersionId(null);
    setAcceptedBlockIds((prev) => {
      const next = new Set(prev);
      if (next.has(blockId)) {
        next.delete(blockId);
      } else {
        next.add(blockId);
      }
      return next;
    });
  }

  function acceptAll() {
    setFinalizedVersionId(null);
    setAcceptedBlockIds(new Set(changeReport.map((entry) => entry.block_id)));
  }

  async function handleFinalize() {
    setFinalizing(true);
    setFinalizeError(null);
    try {
      const result = await finalizeRun(runId, Array.from(acceptedBlockIds));
      setFinalizedVersionId(result.new_version_id);
    } catch (err) {
      setFinalizeError(
        err instanceof ApiError ? err.message : "Failed to save your selection."
      );
    } finally {
      setFinalizing(false);
    }
  }

  if (loading) {
    return (
      <main className="min-h-screen p-12">
        <p data-testid="review-loading">Loading run...</p>
      </main>
    );
  }

  if (error) {
    return (
      <main className="min-h-screen p-12">
        <p className="text-red-600" role="alert" data-testid="review-error">
          {error}
        </p>
      </main>
    );
  }

  return (
    <main className="min-h-screen p-12">
      <div className="mx-auto max-w-4xl flex flex-col gap-10">
        <h1 className="text-2xl font-bold">Review your tailored resume</h1>

        <section className="flex flex-col gap-4" data-testid="change-report-section">
          <div className="flex items-center justify-between">
            <h2 className="text-xl font-semibold">Changes</h2>
            {changeReport.length > 0 && (
              <button
                type="button"
                onClick={acceptAll}
                data-testid="accept-all-button"
                className="rounded border border-gray-300 px-3 py-1.5 text-sm hover:bg-gray-50"
              >
                Accept all
              </button>
            )}
          </div>

          {changeReport.length === 0 && rejectedEdits.length === 0 && (
            <p className="text-gray-500" data-testid="no-changes">
              No edits were made to this resume.
            </p>
          )}

          {changeReport.map((entry) => (
            <ChangeExplanationCard
              key={entry.block_id}
              entry={entry}
              accepted={acceptedBlockIds.has(entry.block_id)}
              onToggle={() => toggleAccepted(entry.block_id)}
            />
          ))}

          {rejectedEdits.length > 0 && (
            <div className="flex flex-col gap-2 mt-2" data-testid="rejected-edits-section">
              <h3 className="text-lg font-semibold">Rejected edits</h3>
              {rejectedEdits.map((text, index) => (
                <RejectedEditBadge key={index} text={text} index={index} />
              ))}
            </div>
          )}

          {changeReport.length > 0 && (
            <div className="flex flex-col gap-2 pt-2 border-t">
              <p className="text-sm text-gray-500">
                {acceptedBlockIds.size} of {changeReport.length} change
                {changeReport.length === 1 ? "" : "s"} selected to keep.
              </p>
              {finalizeError && (
                <p className="text-red-600" role="alert" data-testid="finalize-error">
                  {finalizeError}
                </p>
              )}
              {finalizedVersionId && (
                <p className="text-green-700" data-testid="finalize-success">
                  Saved as a new resume version.
                </p>
              )}
              <button
                type="button"
                onClick={handleFinalize}
                disabled={finalizing}
                data-testid="finalize-button"
                className="self-start rounded bg-black text-white px-4 py-2 text-sm font-medium hover:bg-gray-800 disabled:opacity-50"
              >
                {finalizing ? "Saving..." : "Save selection"}
              </button>
            </div>
          )}
        </section>

        <ATSReportPanel report={atsReport} />
        <QualityReportPanel report={qualityReport} />
        <LinkedInMessageCard message={linkedInMessage} />

        <section className="flex flex-col gap-3" data-testid="downloads-section">
          <h2 className="text-xl font-semibold">Downloads</h2>

          {downloadError && (
            <p className="text-red-600" role="alert" data-testid="download-error">
              {downloadError}
            </p>
          )}

          <div className="flex flex-wrap gap-3">
            {DOWNLOAD_ARTIFACTS.map(({ artifact, label }) => (
              <a
                key={artifact}
                href={`${API_URL}/runs/${runId}/download/${artifact}`}
                onClick={(event) => handleDownload(event, artifact)}
                data-testid={`download-link-${artifact}`}
                className="rounded border border-gray-300 px-3 py-1.5 text-sm hover:bg-gray-50"
              >
                {label}
              </a>
            ))}
          </div>
        </section>
      </div>
    </main>
  );
}
