import { test, expect } from "@playwright/test";
import path from "path";

// Fixture shared with the backend upload tests — see
// backend/tests/fixtures/sample_resume.tex and
// backend/tests/resumes/test_upload.py.
const FIXTURE_PATH = path.join(
  __dirname,
  "..",
  "..",
  "backend",
  "tests",
  "fixtures",
  "sample_resume.tex"
);

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

/**
 * Signs up, uploads the shared fixture resume, starts a real tailoring run
 * (same flow as `tests/tailor.spec.ts`), and waits for navigation to the
 * review page. Returns the run id parsed out of the URL.
 */
async function setUpReviewPage(page: import("@playwright/test").Page): Promise<string> {
  const email = `test-review-${Date.now()}-${Math.random().toString(36).slice(2)}@example.com`;
  const password = "correct-horse-battery-staple";

  await page.goto("/signup");
  await page.getByTestId("signup-email").fill(email);
  await page.getByTestId("signup-password").fill(password);
  await page.getByTestId("signup-submit").click();
  await expect(page).toHaveURL(/\/dashboard/);

  await page.getByTestId("resume-name").fill("My Resume");
  await page.getByTestId("resume-file").setInputFiles(FIXTURE_PATH);
  await page.getByTestId("resume-upload-submit").click();
  await expect(page.getByTestId("resume-list")).toContainText("My Resume");

  const token = await page.evaluate(() =>
    window.localStorage.getItem("resume_tailoring_agent_token")
  );
  expect(token).toBeTruthy();

  const authHeaders = { Authorization: `Bearer ${token}` };
  const resumesResponse = await page.request.get(`${API_URL}/resumes`, {
    headers: authHeaders,
  });
  expect(resumesResponse.ok()).toBeTruthy();
  const [masterResume] = await resumesResponse.json();

  const versionsResponse = await page.request.get(
    `${API_URL}/resumes/${masterResume.id}/versions`,
    { headers: authHeaders }
  );
  expect(versionsResponse.ok()).toBeTruthy();
  const [version] = await versionsResponse.json();

  await page.goto(`/tailor/${version.id}`);

  await page.getByTestId("jd-text").fill(
    "We are hiring a Senior Backend Engineer with experience in distributed " +
      "systems, Python, and cloud infrastructure. Kubernetes and CI/CD " +
      "experience strongly preferred."
  );
  await page.getByTestId("intensity-select").selectOption("balanced");
  await page.getByTestId("tailor-submit").click();

  await expect(page).toHaveURL(/\/tailor\/runs\/.+\/review/, { timeout: 30_000 });

  const url = new URL(page.url());
  const match = url.pathname.match(/\/tailor\/runs\/([^/]+)\/review/);
  expect(match).not.toBeNull();
  return match![1];
}

test("user reviews diffs, reports, and downloads all artifacts", async ({ page }) => {
  const runId = await setUpReviewPage(page);

  // Diff highlights: at least one insert/delete span rendered with the
  // distinct per-op test-ids DiffViewer assigns.
  await expect(page.getByTestId("change-report-section")).toBeVisible();
  const inserts = page.getByTestId("diff-insert");
  const deletes = page.getByTestId("diff-delete");
  await expect(inserts.first().or(deletes.first())).toBeVisible();

  // Each change card shows Original / Updated / Reason.
  const firstCard = page.locator('[data-testid^="change-card-"]').first();
  await expect(firstCard).toBeVisible();
  await expect(firstCard.locator('[data-testid^="change-original-"]')).toBeVisible();
  await expect(firstCard.locator('[data-testid^="change-updated-"]')).toBeVisible();
  await expect(firstCard.locator('[data-testid^="change-reason-"]')).toBeVisible();

  // ATS report: score and missing keywords render.
  await expect(page.getByTestId("ats-report")).toBeVisible();
  await expect(page.getByTestId("ats-score")).toBeVisible();
  const atsScoreText = await page.getByTestId("ats-score").textContent();
  expect(atsScoreText).toMatch(/\d+\/100/);

  // Quality report renders with a score.
  await expect(page.getByTestId("quality-report")).toBeVisible();
  await expect(page.getByTestId("quality-score")).toBeVisible();

  // LinkedIn message renders with a word count in [60, 120] (the range
  // `backend/app/linkedin/generator.py` enforces).
  await expect(page.getByTestId("linkedin-message")).toBeVisible();
  const wordCountText = await page.getByTestId("linkedin-word-count").textContent();
  const wordCount = parseInt(wordCountText ?? "0", 10);
  expect(wordCount).toBeGreaterThanOrEqual(60);
  expect(wordCount).toBeLessThanOrEqual(120);

  // All six download links are present and point at the correct backend
  // URLs (auth is handled by an onClick interceptor -- see review/page.tsx
  // -- so this only checks the href, not an actual file download).
  const artifacts = [
    "tex",
    "pdf",
    "ats_report",
    "quality_report",
    "diff_report",
    "linkedin_message",
  ];
  for (const artifact of artifacts) {
    const link = page.getByTestId(`download-link-${artifact}`);
    await expect(link).toBeVisible();
    await expect(link).toHaveAttribute(
      "href",
      `${API_URL}/runs/${runId}/download/${artifact}`
    );
  }
});
