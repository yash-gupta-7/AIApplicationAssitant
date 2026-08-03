"use client";

/**
 * Version history + compare page for one master resume (Task 26).
 *
 * Design note (matches `app/dashboard/page.tsx` and `app/tailor/[versionId]/
 * page.tsx`): a client component, since the JWT lives in `localStorage` and
 * is only readable in the browser. Checks for a token on mount, redirects
 * to `/login` if missing, then loads the version list.
 *
 * Two independent pieces of UI:
 *   - A version list (`GET /resumes/{id}/versions`, Task 5), each row with
 *     a "Restore" button wired to `POST
 *     /resumes/{id}/versions/{version_id}/restore` (Task 5). Restoring
 *     creates a new version and this page reloads the list so the new
 *     version shows up immediately. Each row also links to
 *     `/tailor/{version_id}` -- this is the only inbound link to the
 *     tailoring page anywhere in the app, so without it that page is
 *     reachable only by typing its URL.
 *   - A compare picker: two `<select>`s populated from the same version
 *     list, a "Compare" button that calls `GET
 *     /resumes/{id}/versions/{v1}/compare/{v2}` (this task), and the
 *     result rendered as one `DiffViewer` per section (reusing the Task 25
 *     component rather than rebuilding diff-rendering logic).
 */

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import DiffViewer from "@/components/DiffViewer";
import {
  ApiError,
  clearToken,
  compareVersions,
  getToken,
  listVersions,
  restoreVersion,
  type ResumeVersionSummary,
  type SectionDiff,
} from "@/lib/api";

export default function ResumeVersionsPage() {
  const router = useRouter();
  const params = useParams<{ id: string }>();
  const masterResumeId = params.id;

  const [versions, setVersions] = useState<ResumeVersionSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [restoringId, setRestoringId] = useState<string | null>(null);
  const [restoreError, setRestoreError] = useState<string | null>(null);

  const [compareLeft, setCompareLeft] = useState("");
  const [compareRight, setCompareRight] = useState("");
  const [comparing, setComparing] = useState(false);
  const [compareError, setCompareError] = useState<string | null>(null);
  const [sections, setSections] = useState<SectionDiff[] | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await listVersions(masterResumeId);
      setVersions(data);
      // Default the compare picker to the two most recent versions, when
      // there are at least two, so a first-time visitor sees something
      // useful without having to pick manually.
      if (data.length >= 2) {
        setCompareLeft((prev) => prev || data[data.length - 2].id);
        setCompareRight((prev) => prev || data[data.length - 1].id);
      }
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        clearToken();
        router.push("/login");
        return;
      }
      setError(err instanceof ApiError ? err.message : "Failed to load version history.");
    } finally {
      setLoading(false);
    }
  }, [masterResumeId, router]);

  useEffect(() => {
    if (!getToken()) {
      router.push("/login");
      return;
    }
    void load();
    // Only re-run if the master resume id or router identity changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [masterResumeId, router]);

  async function handleRestore(versionId: string) {
    setRestoringId(versionId);
    setRestoreError(null);
    try {
      await restoreVersion(masterResumeId, versionId);
      await load();
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        clearToken();
        router.push("/login");
        return;
      }
      setRestoreError(
        err instanceof ApiError ? err.message : "Failed to restore this version."
      );
    } finally {
      setRestoringId(null);
    }
  }

  async function handleCompare() {
    if (!compareLeft || !compareRight) return;
    setComparing(true);
    setCompareError(null);
    setSections(null);
    try {
      const result = await compareVersions(masterResumeId, compareLeft, compareRight);
      setSections(result.sections);
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        clearToken();
        router.push("/login");
        return;
      }
      setCompareError(
        err instanceof ApiError ? err.message : "Failed to compare these versions."
      );
    } finally {
      setComparing(false);
    }
  }

  return (
    <main className="min-h-screen p-12">
      <div className="mx-auto max-w-3xl flex flex-col gap-10">
        <h1 className="text-2xl font-bold">Version history</h1>

        <section className="flex flex-col gap-3">
          {loading && <p className="text-gray-600">Loading...</p>}
          {error && (
            <p className="text-red-600" role="alert" data-testid="versions-error">
              {error}
            </p>
          )}
          {restoreError && (
            <p className="text-red-600" role="alert" data-testid="restore-error">
              {restoreError}
            </p>
          )}

          {!loading && !error && (
            <table className="w-full border-collapse" data-testid="version-list">
              <thead>
                <tr className="text-left border-b">
                  <th className="py-2">Version</th>
                  <th className="py-2">Created</th>
                  <th className="py-2" />
                </tr>
              </thead>
              <tbody>
                {versions.map((version) => (
                  <tr
                    key={version.id}
                    className="border-b"
                    data-testid="version-row"
                    data-version-id={version.id}
                  >
                    <td className="py-2">v{version.version_number}</td>
                    <td className="py-2">{new Date(version.created_at).toLocaleString()}</td>
                    <td className="py-2">
                      <div className="flex items-center gap-4">
                        <Link
                          href={`/tailor/${version.id}`}
                          className="text-sm underline"
                          data-testid={`tailor-link-${version.version_number}`}
                        >
                          Tailor
                        </Link>
                        <button
                          onClick={() => handleRestore(version.id)}
                          disabled={restoringId === version.id}
                          className="text-sm underline disabled:opacity-50"
                          data-testid={`restore-button-${version.version_number}`}
                        >
                          {restoringId === version.id ? "Restoring..." : "Restore"}
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </section>

        <section className="flex flex-col gap-4" data-testid="compare-section">
          <h2 className="text-xl font-semibold">Compare versions</h2>

          <div className="flex items-end gap-4">
            <label className="flex flex-col gap-1">
              <span className="text-sm font-medium">Version A</span>
              <select
                value={compareLeft}
                onChange={(event) => setCompareLeft(event.target.value)}
                className="border rounded px-3 py-2"
                data-testid="compare-select-left"
              >
                <option value="" disabled>
                  Select a version
                </option>
                {versions.map((version) => (
                  <option key={version.id} value={version.id}>
                    v{version.version_number}
                  </option>
                ))}
              </select>
            </label>

            <label className="flex flex-col gap-1">
              <span className="text-sm font-medium">Version B</span>
              <select
                value={compareRight}
                onChange={(event) => setCompareRight(event.target.value)}
                className="border rounded px-3 py-2"
                data-testid="compare-select-right"
              >
                <option value="" disabled>
                  Select a version
                </option>
                {versions.map((version) => (
                  <option key={version.id} value={version.id}>
                    v{version.version_number}
                  </option>
                ))}
              </select>
            </label>

            <button
              onClick={handleCompare}
              disabled={comparing || !compareLeft || !compareRight}
              className="bg-black text-white rounded px-4 py-2 disabled:opacity-50"
              data-testid="compare-submit"
            >
              {comparing ? "Comparing..." : "Compare"}
            </button>
          </div>

          {compareError && (
            <p className="text-red-600" role="alert" data-testid="compare-error">
              {compareError}
            </p>
          )}

          {sections && (
            <div className="flex flex-col gap-6" data-testid="compare-results">
              {sections.map((section) => (
                <div key={section.name} data-testid={`compare-section-${section.name}`}>
                  <h3 className="text-lg font-semibold mb-1">{section.name}</h3>
                  <DiffViewer tokens={section.word_diff} />
                </div>
              ))}
            </div>
          )}
        </section>
      </div>
    </main>
  );
}
