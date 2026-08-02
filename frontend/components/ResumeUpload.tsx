"use client";

import { useRef, useState, type ChangeEvent, type FormEvent } from "react";
import { ApiError, uploadResume } from "@/lib/api";

interface ResumeUploadProps {
  /** Called after a successful upload so the caller can refresh its list. */
  onUploaded?: () => void;
}

export default function ResumeUpload({ onUploaded }: ResumeUploadProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [name, setName] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const selected = event.target.files?.[0] ?? null;
    // Basic client-side validation on top of `accept=".tex"` — the accept
    // attribute is only a filter hint in the OS file picker and is not
    // enforced by browsers, so re-check the extension here too. Real
    // validation of file content still happens server-side.
    if (selected && !selected.name.toLowerCase().endsWith(".tex")) {
      setError("Please select a .tex file.");
      setFile(null);
      event.target.value = "";
      return;
    }
    setError(null);
    setFile(selected);
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError(null);

    if (!file) {
      setError("Please choose a .tex file to upload.");
      return;
    }
    const trimmedName = name.trim();
    if (!trimmedName) {
      setError("Please give the resume a name.");
      return;
    }

    setSubmitting(true);
    try {
      await uploadResume(file, trimmedName);
      setName("");
      setFile(null);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
      onUploaded?.();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Upload failed. Please try again.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <form
      onSubmit={handleSubmit}
      className="flex flex-col gap-4 border rounded p-4"
      data-testid="resume-upload-form"
    >
      <h2 className="text-lg font-semibold">Upload a resume</h2>
      <label className="flex flex-col gap-1">
        <span className="text-sm font-medium">Name</span>
        <input
          type="text"
          value={name}
          onChange={(event) => setName(event.target.value)}
          className="border rounded px-3 py-2"
          data-testid="resume-name"
        />
      </label>
      <label className="flex flex-col gap-1">
        <span className="text-sm font-medium">Resume file (.tex)</span>
        <input
          ref={fileInputRef}
          type="file"
          accept=".tex"
          onChange={handleFileChange}
          data-testid="resume-file"
        />
      </label>
      {error && (
        <p className="text-red-600 text-sm" role="alert">
          {error}
        </p>
      )}
      <button
        type="submit"
        disabled={submitting}
        className="self-start bg-black text-white rounded px-3 py-2 disabled:opacity-50"
        data-testid="resume-upload-submit"
      >
        {submitting ? "Uploading..." : "Upload"}
      </button>
    </form>
  );
}
