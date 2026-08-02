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
 * Signs up a fresh user and uploads the shared fixture resume through the
 * dashboard flow (Task 23), returning the master resume id and the auth
 * headers -- mirrors `setUpTailorPage` in tests/tailor.spec.ts.
 */
async function setUpResumeWithTwoVersions(page: import("@playwright/test").Page) {
  const email = `test-versions-${Date.now()}-${Math.random().toString(36).slice(2)}@example.com`;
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
  const [v1] = await versionsResponse.json();

  // Create a second version by restoring v1 -- the simplest way to get a
  // real, distinct v2 row without depending on the (slow, LLM-backed)
  // tailoring pipeline just to set up this test.
  const restoreResponse = await page.request.post(
    `${API_URL}/resumes/${masterResume.id}/versions/${v1.id}/restore`,
    { headers: authHeaders }
  );
  expect(restoreResponse.ok()).toBeTruthy();

  return { masterResumeId: masterResume.id as string };
}

test("user views version history and compares two versions", async ({ page }) => {
  const { masterResumeId } = await setUpResumeWithTwoVersions(page);

  await page.goto(`/resumes/${masterResumeId}`);

  // Version list shows both versions.
  await expect(page.getByTestId("version-list")).toBeVisible();
  const rows = page.getByTestId("version-row");
  await expect(rows).toHaveCount(2);
  await expect(rows.nth(0)).toContainText("v1");
  await expect(rows.nth(1)).toContainText("v2");

  // Compare picker defaults to the two most recent versions and renders a
  // diff per section on submit.
  await page.getByTestId("compare-submit").click();
  await expect(page.getByTestId("compare-results")).toBeVisible();
  await expect(page.getByTestId("compare-section-Experience")).toBeVisible();
});

test("user restores a previous version", async ({ page }) => {
  const { masterResumeId } = await setUpResumeWithTwoVersions(page);

  await page.goto(`/resumes/${masterResumeId}`);
  await expect(page.getByTestId("version-row")).toHaveCount(2);

  await page.getByTestId("restore-button-1").click();

  // Restoring v1 creates v3 -- the list grows to three rows.
  await expect(page.getByTestId("version-row")).toHaveCount(3);
  await expect(page.getByTestId("version-row").nth(2)).toContainText("v3");
});
