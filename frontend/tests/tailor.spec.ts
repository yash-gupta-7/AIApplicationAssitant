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
 * Signs up a fresh user, uploads the shared fixture resume, and navigates to
 * that resume version's `/tailor/[versionId]` page. Returns the page ready
 * for JD entry / intensity selection / submission.
 */
async function setUpTailorPage(page: import("@playwright/test").Page) {
  const email = `test-tailor-${Date.now()}-${Math.random().toString(36).slice(2)}@example.com`;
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
}

test("user configures JD, locks a section, and starts a run", async ({ page }) => {
  // Sign up and upload a resume through the existing dashboard flow (Task
  // 23), then read the token straight out of localStorage so this test can
  // fetch the master resume id / version id via the same REST API the app
  // itself uses -- there's no UI affordance yet that links a dashboard row
  // to `/tailor/[versionId]` (that wiring belongs to whichever task builds
  // the dashboard's "Tailor" action), so we navigate there directly.
  await setUpTailorPage(page);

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
  await expect(page).toHaveURL(/\/tailor\/runs\/.+\/review/, { timeout: 30_000 });
});

test("submitting without touching the intensity dropdown uses a valid default", async ({
  page,
}) => {
  // Regression test for a bug where the default/pre-selected intensity value
  // ("moderate") didn't match any value in the backend's `TailoringIntensity`
  // enum (`conservative` | `balanced` | `aggressive`), so any submission that
  // left the dropdown untouched hit a 422 from `POST
  // /resumes/{version_id}/tailor` and surfaced as a generic "Failed to start
  // the tailoring run" error. This test intentionally never calls
  // `selectOption` on `intensity-select`, so it exercises exactly the path
  // the other test's explicit "aggressive" selection does not cover.
  await setUpTailorPage(page);

  await page.getByTestId("jd-text").fill(
    "We are hiring a Senior Backend Engineer with experience in distributed " +
      "systems, Python, and cloud infrastructure."
  );

  // Sanity-check the dropdown's default value is itself one the backend
  // enum actually accepts (`conservative` | `balanced` | `aggressive`) --
  // this is the assertion that would have caught the "moderate" mismatch.
  await expect(page.getByTestId("intensity-select")).toHaveValue("balanced");

  // Submit without selecting an intensity and confirm the run starts
  // successfully (navigates to the review page) rather than failing with a
  // validation error (which would leave us on this page with a
  // `role="alert"` submit error and no navigation).
  await page.getByTestId("tailor-submit").click();
  await expect(page).toHaveURL(/\/tailor\/runs\/.+\/review/, { timeout: 30_000 });
});
