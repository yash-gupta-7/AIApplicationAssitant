"use client";

import type { ResumeJSON } from "@/lib/api";

interface SectionLockPanelProps {
  resume: ResumeJSON | null;
  loading: boolean;
  error: string | null;
  /** Ids of blocks the user has locked (locked blocks are preserved
   * verbatim by the tailoring pipeline -- see `locked_block_ids` on
   * `startTailoring`). */
  lockedBlockIds: Set<string>;
  onChange: (next: Set<string>) => void;
}

/**
 * Renders every section/bullet of a resume version (fetched via
 * `getResumeJson`) with a checkbox per section (toggles every block in
 * that section) and a checkbox per individual block, so the user can lock
 * exactly the content the tailoring pipeline must leave untouched.
 */
export default function SectionLockPanel({
  resume,
  loading,
  error,
  lockedBlockIds,
  onChange,
}: SectionLockPanelProps) {
  if (loading) {
    return (
      <div className="border rounded p-4" data-testid="section-lock-panel">
        <p className="text-gray-600">Loading resume sections...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="border rounded p-4" data-testid="section-lock-panel">
        <p className="text-red-600" role="alert">
          {error}
        </p>
      </div>
    );
  }

  if (!resume) {
    return null;
  }

  function toggleBlock(blockId: string, checked: boolean) {
    const next = new Set(lockedBlockIds);
    if (checked) {
      next.add(blockId);
    } else {
      next.delete(blockId);
    }
    onChange(next);
  }

  function toggleSection(blockIds: string[], checked: boolean) {
    const next = new Set(lockedBlockIds);
    for (const id of blockIds) {
      if (checked) {
        next.add(id);
      } else {
        next.delete(id);
      }
    }
    onChange(next);
  }

  return (
    <div className="flex flex-col gap-4 border rounded p-4" data-testid="section-lock-panel">
      <h2 className="text-lg font-semibold">Lock sections &amp; bullets</h2>
      <p className="text-sm text-gray-600">
        Locked content is left untouched by the tailoring pipeline.
      </p>

      {resume.sections.map((section) => {
        const blockIds = section.blocks.map((block) => block.id);
        const allLocked = blockIds.length > 0 && blockIds.every((id) => lockedBlockIds.has(id));
        const someLocked = blockIds.some((id) => lockedBlockIds.has(id));

        return (
          <fieldset key={section.name} className="border rounded p-3" data-testid="section-lock-group">
            <label className="flex items-center gap-2 font-medium mb-2">
              <input
                type="checkbox"
                checked={allLocked}
                ref={(el) => {
                  if (el) el.indeterminate = someLocked && !allLocked;
                }}
                onChange={(event) => toggleSection(blockIds, event.target.checked)}
                data-testid={`section-lock-${section.name}`}
              />
              {section.name}
            </label>

            <ul className="flex flex-col gap-1 pl-6">
              {section.blocks.map((block) => (
                <li key={block.id}>
                  <label className="flex items-start gap-2 text-sm">
                    <input
                      type="checkbox"
                      checked={lockedBlockIds.has(block.id)}
                      onChange={(event) => toggleBlock(block.id, event.target.checked)}
                      data-testid={`block-lock-${block.id}`}
                    />
                    <span>{block.text}</span>
                  </label>
                </li>
              ))}
            </ul>
          </fieldset>
        );
      })}
    </div>
  );
}
