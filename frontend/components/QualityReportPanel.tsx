/**
 * Renders a `QualityReport` (see
 * `backend/app/quality/analyzer.py::QualityReport`): an overall score
 * badge and the list of `QualityFinding`s (block id, issue type, detail,
 * suggestion).
 *
 * `report === null` means the artifact wasn't available for this run --
 * rendered as an "unavailable" panel (same convention as
 * `ATSReportPanel`).
 */

import type { QualityReport } from "@/lib/api";

export default function QualityReportPanel({ report }: { report: QualityReport | null }) {
  if (!report) {
    return (
      <section
        data-testid="quality-report-unavailable"
        className="border rounded p-4 text-gray-500"
      >
        Quality report is unavailable for this run.
      </section>
    );
  }

  return (
    <section className="border rounded p-4 flex flex-col gap-4" data-testid="quality-report">
      <div className="flex items-center gap-3">
        <h2 className="text-lg font-semibold">Resume quality</h2>
        <span
          data-testid="quality-score"
          className="inline-flex items-center rounded-full bg-purple-600 text-white text-sm font-bold px-3 py-1"
        >
          {report.overall_score}/100
        </span>
      </div>

      {report.findings.length === 0 ? (
        <p className="text-sm text-gray-500" data-testid="quality-no-findings">
          No quality issues found.
        </p>
      ) : (
        <ul className="flex flex-col gap-3" data-testid="quality-findings">
          {report.findings.map((finding, index) => (
            <li
              key={index}
              data-testid={`quality-finding-${index}`}
              className="border-l-4 border-purple-300 pl-3 flex flex-col gap-0.5"
            >
              <div className="flex items-center gap-2 text-xs text-gray-500">
                <span className="font-semibold uppercase text-purple-700">
                  {finding.issue_type.replace(/_/g, " ")}
                </span>
                <span>block {finding.block_id}</span>
              </div>
              <p className="text-sm text-gray-800">{finding.detail}</p>
              <p className="text-sm italic text-gray-600">{finding.suggestion}</p>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
