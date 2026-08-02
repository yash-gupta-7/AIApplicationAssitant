"use client";

/**
 * Design note: the brief describes this page as "a server component fetching
 * listResumes". That's in tension with the localStorage-based JWT storage
 * chosen in lib/api.ts — a server component runs during server-side
 * rendering, before any browser JavaScript executes, so it cannot read a
 * token that only exists in the browser's localStorage. Rather than build a
 * cookie-proxy layer (out of scope for this MVP task), this page is a client
 * component: it checks for a token on mount, redirects to /login if there
 * isn't one, and otherwise fetches the resume list client-side.
 */

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import ResumeUpload from "@/components/ResumeUpload";
import { ApiError, type MasterResume, clearToken, getToken, listResumes } from "@/lib/api";

export default function DashboardPage() {
  const router = useRouter();
  const [resumes, setResumes] = useState<MasterResume[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await listResumes();
      setResumes(data);
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        clearToken();
        router.push("/login");
        return;
      }
      setError(err instanceof ApiError ? err.message : "Failed to load resumes.");
    } finally {
      setLoading(false);
    }
  }, [router]);

  useEffect(() => {
    if (!getToken()) {
      router.push("/login");
      return;
    }
    void refresh();
    // Only run on mount (and when `refresh` identity changes, which only
    // happens if `router` changes) — not on every render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [router]);

  function handleLogout() {
    clearToken();
    router.push("/login");
  }

  return (
    <main className="min-h-screen p-12">
      <div className="mx-auto max-w-3xl">
        <div className="flex items-center justify-between mb-8">
          <h1 className="text-2xl font-bold">Your resumes</h1>
          <button onClick={handleLogout} className="text-sm underline" data-testid="logout">
            Log out
          </button>
        </div>

        <section className="mb-10">
          <ResumeUpload onUploaded={refresh} />
        </section>

        <section>
          {loading && <p className="text-gray-600">Loading...</p>}
          {error && (
            <p className="text-red-600" role="alert">
              {error}
            </p>
          )}
          {!loading && !error && resumes.length === 0 && (
            <p className="text-gray-600">No resumes uploaded yet.</p>
          )}
          {!loading && !error && resumes.length > 0 && (
            <table className="w-full border-collapse" data-testid="resume-list">
              <thead>
                <tr className="text-left border-b">
                  <th className="py-2">Name</th>
                  <th className="py-2">Uploaded</th>
                  <th className="py-2" />
                </tr>
              </thead>
              <tbody>
                {resumes.map((resume) => (
                  <tr key={resume.id} className="border-b" data-testid="resume-row">
                    <td className="py-2">{resume.name}</td>
                    <td className="py-2">{new Date(resume.created_at).toLocaleString()}</td>
                    <td className="py-2">
                      <Link
                        href={`/resumes/${resume.id}`}
                        className="text-sm underline"
                        data-testid="resume-versions-link"
                      >
                        Versions
                      </Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </section>
      </div>
    </main>
  );
}
