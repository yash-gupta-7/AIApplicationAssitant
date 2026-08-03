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

test("user can sign up, log in, and upload a resume", async ({ page }) => {
  const email = `test-${Date.now()}@example.com`;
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

  // Log out, then log back in with the same credentials to exercise the
  // login flow (not just signup) end to end.
  await page.getByTestId("logout").click();
  await expect(page).toHaveURL(/\/login/);

  await page.getByTestId("login-email").fill(email);
  await page.getByTestId("login-password").fill(password);
  await page.getByTestId("login-submit").click();

  await expect(page).toHaveURL(/\/dashboard/);
  await expect(page.getByTestId("resume-list")).toContainText("My Resume");
});
