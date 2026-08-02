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

test("user configures JD, locks a section, and starts a run", async ({ page }) => {
  const email = `test-tailor-${Date.now()}@example.com`;
  const password = "correct-horse-battery-staple";

  // Sign up and upload a resume through the existing dashboard flow (Task
  // 23), then read the token straight out of localStorage so this test can
  // fetch the master resume id / version id via the same REST API the app
  // itself uses -- there's no UI affordance yet that links a dashboard row
  // to `/tailor/[versionId]` (that wiring belongs to whichever task builds
  // the dashboard's "Tailor" action), so we navigate there directly.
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

  // Navigate to the tailoring page for this resume version.
  await page.goto(`/tailor/${version.id}`);

  // Paste a JD (the "Paste text" tab is selected by default).
  await page.getByTestId("jd-text").fill(
    "We are hiring a Senior Backend Engineer with experience in distributed " +
      "systems, Python, and cloud infrastructure."
  );

  // Lock the "Experience" section entirely (the sample resume fixture
  // includes an "Experience" section with several bullets).
  await expect(page.getByTestId("section-lock-Experience")).toBeVisible();
  await page.getByTestId("section-lock-Experience").check();

  // Select the "Aggressive" intensity.
  await page.getByTestId("intensity-select").selectOption("aggressive");

  // Submit and expect navigation to the (future) review page once the run
  // completes.
  await page.getByTestId("tailor-submit").click();
  await expect(page).toHaveURL(/\/tailor\/.+\/review/, { timeout: 30_000 });
});
