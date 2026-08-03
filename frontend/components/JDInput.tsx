"use client";

import { useRef, type ChangeEvent } from "react";

export type JDInputMode = "paste" | "file";

export interface JDInputValue {
  mode: JDInputMode;
  text: string;
  file: File | null;
  company: string;
  recruiterName: string;
  hiringManagerName: string;
}

interface JDInputProps {
  value: JDInputValue;
  onChange: (value: JDInputValue) => void;
}

/**
 * Job description input: a tab switcher between "paste text" and "upload a
 * file" (PDF/DOCX/TXT), plus optional company/recruiter/hiring-manager
 * fields that flow straight into `startTailoring`'s payload.
 *
 * Fully controlled -- all state lives in the parent (`tailor/[versionId]`)
 * so the submit handler can read it without prop-drilling refs, matching
 * the pattern the brief's polling/submit flow needs.
 */
export default function JDInput({ value, onChange }: JDInputProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);

  function setMode(mode: JDInputMode) {
    onChange({ ...value, mode });
  }

  function handleTextChange(event: ChangeEvent<HTMLTextAreaElement>) {
    onChange({ ...value, text: event.target.value });
  }

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const selected = event.target.files?.[0] ?? null;
    onChange({ ...value, file: selected });
  }

  return (
    <div className="flex flex-col gap-4 border rounded p-4" data-testid="jd-input">
      <h2 className="text-lg font-semibold">Job description</h2>

      <div className="flex gap-2 border-b">
        <button
          type="button"
          onClick={() => setMode("paste")}
          className={`px-3 py-2 text-sm font-medium border-b-2 -mb-px ${
            value.mode === "paste"
              ? "border-black"
              : "border-transparent text-gray-500"
          }`}
          data-testid="jd-tab-paste"
          aria-pressed={value.mode === "paste"}
        >
          Paste text
        </button>
        <button
          type="button"
          onClick={() => setMode("file")}
          className={`px-3 py-2 text-sm font-medium border-b-2 -mb-px ${
            value.mode === "file"
              ? "border-black"
              : "border-transparent text-gray-500"
          }`}
          data-testid="jd-tab-file"
          aria-pressed={value.mode === "file"}
        >
          Upload file
        </button>
      </div>

      {value.mode === "paste" && (
        <label className="flex flex-col gap-1">
          <span className="text-sm font-medium">Job description text</span>
          <textarea
            value={value.text}
            onChange={handleTextChange}
            rows={10}
            className="border rounded px-3 py-2"
            data-testid="jd-text"
            placeholder="Paste the job description here..."
          />
        </label>
      )}

      {value.mode === "file" && (
        <label className="flex flex-col gap-1">
          <span className="text-sm font-medium">Job description file (PDF, DOCX, or TXT)</span>
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.docx,.txt"
            onChange={handleFileChange}
            data-testid="jd-file"
          />
        </label>
      )}

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <label className="flex flex-col gap-1">
          <span className="text-sm font-medium">Company (optional)</span>
          <input
            type="text"
            value={value.company}
            onChange={(event) => onChange({ ...value, company: event.target.value })}
            className="border rounded px-3 py-2"
            data-testid="jd-company"
          />
        </label>
        <label className="flex flex-col gap-1">
          <span className="text-sm font-medium">Recruiter name (optional)</span>
          <input
            type="text"
            value={value.recruiterName}
            onChange={(event) =>
              onChange({ ...value, recruiterName: event.target.value })
            }
            className="border rounded px-3 py-2"
            data-testid="jd-recruiter-name"
          />
        </label>
        <label className="flex flex-col gap-1">
          <span className="text-sm font-medium">Hiring manager name (optional)</span>
          <input
            type="text"
            value={value.hiringManagerName}
            onChange={(event) =>
              onChange({ ...value, hiringManagerName: event.target.value })
            }
            className="border rounded px-3 py-2"
            data-testid="jd-hiring-manager-name"
          />
        </label>
      </div>
    </div>
  );
}

export const EMPTY_JD_INPUT_VALUE: JDInputValue = {
  mode: "paste",
  text: "",
  file: null,
  company: "",
  recruiterName: "",
  hiringManagerName: "",
};
