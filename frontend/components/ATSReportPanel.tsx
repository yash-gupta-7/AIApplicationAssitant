/**
 * Renders an `ATSReport` (see `backend/app/ats/report.py::ATSReport`):
 * a score badge, keyword coverage chips (covered vs missing, visually
 * distinct), and the templated suggestions list.
 *
 * `report === null` means the artifact wasn't available for this run (the
 * page's `GET /runs/{run_id}/download/ats_report` fetch 404'd) -- rendered
 * as an "unavailable" panel rather than being treated as a loading state
 * (the page only renders this component once loading has finished).
 */

import type { ATSReport } from "@/lib/api";

/** Keywords can contain spaces/punctuation (e.g. "CI/CD"); sanitize for use
 * in a `data-testid` attribute. */
function slug(value: string): string {
  return value.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/(^-|-$)/g, "");
}

export default function ATSReportPanel({ report }: { report: ATSReport | null }) {
  if (!report) {
    return (
      <section
        data-testid="ats-report-unavailable"
        className="border rounded p-4 text-gray-500"
      >
        ATS report is unavailable for this run.
      </section>
    );
  }

  const coveredKeywords = Object.entries(report.keyword_coverage).filter(
    ([, present]) => present
  );
  const missingKeywords = Object.entries(report.keyword_coverage).filter(
    ([, present]) => !present
  );

  return (
    <section className="border rounded p-4 flex flex-col gap-4" data-testid="ats-report">
      <div className="flex items-center gap-3">
        <h2 className="text-lg font-semibold">ATS compatibility</h2>
        <span
          data-testid="ats-score"
          className="inline-flex items-center rounded-full bg-blue-600 text-white text-sm font-bold px-3 py-1"
        >
          {report.score}/100
        </span>
      </div>

      <div>
        <h3 className="text-xs font-semibold uppercase tracking-wide text-gray-500 mb-1">
          Keyword coverage
        </h3>
        <div className="flex flex-wrap gap-2" data-testid="ats-keyword-coverage">
          {coveredKeywords.map(([kw]) => (
            <span
              key={kw}
              data-testid={`ats-keyword-covered-${slug(kw)}`}
              className="rounded-full bg-green-100 text-green-800 text-xs px-2 py-1"
            >
              {kw}
            </span>
          ))}
          {missingKeywords.map(([kw]) => (
            <span
              key={kw}
              data-testid={`ats-keyword-missing-${slug(kw)}`}
              className="rounded-full bg-red-100 text-red-800 text-xs px-2 py-1"
            >
              {kw}
            </span>
          ))}
        </div>
      </div>

      {report.missing_keywords.length > 0 && (
        <div>
          <h3 className="text-xs font-semibold uppercase tracking-wide text-gray-500 mb-1">
            Missing keywords
          </h3>
          <ul
            data-testid="ats-missing-keywords"
            className="list-disc list-inside text-sm text-gray-700"
          >
            {report.missing_keywords.map((kw) => (
              <li key={kw} data-testid={`ats-missing-keyword-${slug(kw)}`}>
                {kw}
              </li>
            ))}
          </ul>
        </div>
      )}

      {report.suggestions.length > 0 && (
        <div>
          <h3 className="text-xs font-semibold uppercase tracking-wide text-gray-500 mb-1">
            Suggestions
          </h3>
          <ul
            data-testid="ats-suggestions"
            className="list-disc list-inside text-sm text-gray-700"
          >
            {report.suggestions.map((suggestion, index) => (
              <li key={index}>{suggestion}</li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}
