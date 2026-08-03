/**
 * Renders a word-level diff (`DiffToken[]`, see
 * `backend/app/diffing/diff_engine.py::build_word_diff`) as inline
 * `<ins>`/`<del>` spans. Insert spans use `data-testid="diff-insert"` and
 * delete spans use `data-testid="diff-delete"` -- distinct test-ids per
 * op, per the Task 25 brief's Step 1 requirement.
 */

import type { DiffToken } from "@/lib/api";

export default function DiffViewer({ tokens }: { tokens: DiffToken[] }) {
  return (
    <p className="leading-relaxed">
      {tokens.map((token, index) => {
        const key = `${index}-${token.op}`;

        if (token.op === "insert") {
          return (
            <ins
              key={key}
              data-testid="diff-insert"
              className="bg-green-100 text-green-900 no-underline rounded px-0.5"
            >
              {token.text}{" "}
            </ins>
          );
        }

        if (token.op === "delete") {
          return (
            <del
              key={key}
              data-testid="diff-delete"
              className="bg-red-100 text-red-900 rounded px-0.5"
            >
              {token.text}{" "}
            </del>
          );
        }

        return <span key={key}>{token.text} </span>;
      })}
    </p>
  );
}
