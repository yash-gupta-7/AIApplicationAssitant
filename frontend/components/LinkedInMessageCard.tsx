"use client";

/**
 * Renders the generated LinkedIn outreach message (plain text, served by
 * `GET /runs/{run_id}/download/linkedin_message` as `text/plain` -- see
 * `backend/app/linkedin/generator.py`, which enforces a 60-120 word
 * length), a word-count display, and a copy-to-clipboard button.
 *
 * `message === null` means the artifact wasn't available for this run
 * (e.g. generation failed/was skipped because compilation failed, per
 * Task 22's handling) -- rendered as an "unavailable" panel.
 */

import { useState } from "react";

function wordCount(text: string): number {
  const trimmed = text.trim();
  return trimmed.length === 0 ? 0 : trimmed.split(/\s+/).length;
}

export default function LinkedInMessageCard({ message }: { message: string | null }) {
  const [copied, setCopied] = useState(false);

  if (message === null) {
    return (
      <section
        data-testid="linkedin-message-unavailable"
        className="border rounded p-4 text-gray-500"
      >
        LinkedIn message is unavailable for this run.
      </section>
    );
  }

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(message ?? "");
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // Clipboard API can be unavailable/denied (insecure context, missing
      // permission, unsupported browser) -- failing silently just means
      // the copy button no-ops rather than crashing the page.
    }
  }

  return (
    <section className="border rounded p-4 flex flex-col gap-3" data-testid="linkedin-message">
      <div className="flex items-center justify-between">
        <h2 className="text-lg font-semibold">LinkedIn outreach message</h2>
        <span data-testid="linkedin-word-count" className="text-sm text-gray-500">
          {wordCount(message)} words
        </span>
      </div>
      <p
        data-testid="linkedin-message-text"
        className="whitespace-pre-wrap text-gray-800 border rounded p-3 bg-gray-50"
      >
        {message}
      </p>
      <button
        type="button"
        onClick={handleCopy}
        data-testid="linkedin-copy-button"
        className="self-start rounded bg-black text-white text-sm px-3 py-1.5"
      >
        {copied ? "Copied!" : "Copy to clipboard"}
      </button>
    </section>
  );
}
