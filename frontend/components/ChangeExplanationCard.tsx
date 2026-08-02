/**
 * One card per accepted edit (a `ChangeReportEntry` from `getRun`'s
 * `change_report`), showing Original / Updated (with inline diff
 * highlighting via `DiffViewer`) / Reason, per the Task 25 brief's Step 4.
 *
 * `RejectedEditBadge` renders a visually distinct "rejected" entry for
 * `rejected_edits` -- those are just strings (the LLM's/validator's reason
 * an edit was rejected), not full `ChangeReportEntry` objects, per
 * `TailoringRunResponse.rejected_edits: list[str]`.
 */

import DiffViewer from "@/components/DiffViewer";
import type { ChangeReportEntry } from "@/lib/api";

export default function ChangeExplanationCard({ entry }: { entry: ChangeReportEntry }) {
  return (
    <div
      className="border rounded p-4 flex flex-col gap-3"
      data-testid={`change-card-${entry.block_id}`}
    >
      <div>
        <h3 className="text-xs font-semibold uppercase tracking-wide text-gray-500">
          Original
        </h3>
        <p data-testid={`change-original-${entry.block_id}`} className="text-gray-700">
          {entry.original}
        </p>
      </div>

      <div>
        <h3 className="text-xs font-semibold uppercase tracking-wide text-gray-500">
          Updated
        </h3>
        <div data-testid={`change-updated-${entry.block_id}`}>
          <DiffViewer tokens={entry.word_diff} />
        </div>
      </div>

      <div>
        <h3 className="text-xs font-semibold uppercase tracking-wide text-gray-500">
          Reason
        </h3>
        <p data-testid={`change-reason-${entry.block_id}`} className="italic text-gray-600">
          {entry.reason}
        </p>
      </div>
    </div>
  );
}

export function RejectedEditBadge({ text, index }: { text: string; index: number }) {
  return (
    <div
      data-testid={`rejected-edit-${index}`}
      className="border border-amber-400 bg-amber-50 rounded p-3 flex items-start gap-3"
    >
      <span
        data-testid={`rejected-edit-badge-${index}`}
        className="shrink-0 rounded bg-amber-500 text-white text-xs font-bold px-2 py-0.5 uppercase"
      >
        Rejected
      </span>
      <p className="text-amber-900 text-sm">{text}</p>
    </div>
  );
}
