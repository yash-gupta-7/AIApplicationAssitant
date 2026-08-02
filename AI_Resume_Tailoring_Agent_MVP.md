# AI Resume Tailoring Agent (Final MVP)

## Objective

Build an AI-powered Resume Tailoring Agent that customizes an existing **LaTeX resume** for a specific Job Description while preserving formatting, structure, and factual accuracy.

The system is **NOT** a resume generator.

It is an **AI Resume Editor**.

The uploaded resume is always the source of truth.

---

# Inputs

## Required

- Master Resume (.tex)
- Job Description
  - Paste text
  - PDF
  - DOCX
  - TXT

## Optional

- Company Name
- Recruiter Name
- Hiring Manager Name

---

# Outputs

- Tailored Resume (.tex)
- Tailored Resume (.pdf)
- ATS Report
- Resume Quality Report
- Resume Difference Report
- Explanation for Every Change
- Personalized LinkedIn Recruiter Message

---

# Core Principles

## Never fabricate information

The AI must never invent:

- Experience
- Projects
- Companies
- Skills
- Technologies
- Certifications
- Metrics
- Dates
- Achievements

Only existing information may be rewritten.

## Preserve information

Preserve approximately 95–100% of the original content.

Do NOT:

- Remove projects
- Remove achievements
- Remove experience
- Shorten sections
- Summarize content

## Preserve formatting

Never regenerate the resume.

Preserve:

- Fonts
- Margins
- Spacing
- Tables
- Icons
- Hyperlinks
- Layout
- Page structure
- LaTeX commands

Only editable text changes.

---

# Critical Engineering Requirement

Never ask the LLM to rewrite the entire resume.

The resume is immutable.

Only individual text blocks are editable.

---

# Resume Architecture

Store every resume in three representations:

1. Original LaTeX (.tex)
2. Structured JSON
3. Embedding Representation

Purpose:

- Original → formatting
- JSON → editing
- Embeddings → semantic matching

---

# Resume Processing Pipeline

1. Upload Resume (.tex)

2. Parse LaTeX

3. Convert to structured JSON

4. Parse Job Description

5. Extract:
   - Skills
   - Technologies
   - Responsibilities
   - Seniority
   - ATS Keywords

6. Rank resume sections

7. Rewrite ONLY individual text blocks:
   - One summary paragraph
   - One bullet
   - One project description

8. Validate

9. Reassemble original LaTeX

10. Compile PDF

11. Generate outputs

---

# Small Batch Editing Rules

Never send the whole resume to the LLM.

Only send:

- One bullet
- One project
- One summary paragraph

Replace only the edited block.

Leave every other block unchanged.

---

# Resume Quality Analyzer

Before tailoring, analyze:

- Weak bullet points
- Passive wording
- Grammar issues
- Repetitive wording
- Weak action verbs
- Long sentences
- Opportunities to improve clarity

Generate a report before editing.

---

# Resume Tailoring

Allowed:

- Better wording
- Better grammar
- Better action verbs
- Better ATS alignment
- Better readability
- Reorder bullets (optional)

Forbidden:

- Hallucinations
- Keyword stuffing
- Fake experience
- Fake metrics
- Fake technologies
- Summarization
- Compression

---

# Resume Validation

Validate before returning output:

- Experience unchanged
- Projects unchanged
- Skills preserved
- Education unchanged
- Certifications unchanged
- Contact information unchanged
- Resume length approximately unchanged
- Formatting preserved
- No hallucinations

If validation fails, stop generation.

---

# Resume Diff Viewer

Display:

Original

↓

Updated

Highlight:

- Added words
- Removed words
- Modified wording

---

# Change Explanation Engine

Every modification must include:

Original

Updated

Reason for change

The explanation should clearly state why the modification improves alignment with the Job Description while remaining truthful.

---

# ATS Report

Generate:

- ATS Score
- Keyword Coverage
- Missing Keywords
- Strengths
- Weaknesses
- Suggestions

Suggestions must never require inventing experience.

---

# Resume Version History

Master Resume

↓

Version 1

↓

Version 2

↓

Version 3

The master resume is never modified.

Users can restore previous versions.

---

# Tailoring Intensity

Support:

- Conservative
- Balanced (Default)
- Aggressive (Truthful only)

---

# LinkedIn Recruiter Message

Generate a personalized message.

Requirements:

- 60–120 words
- Professional
- Friendly
- Truthful
- Personalized
- Never ask directly for a referral

Tone:

- Professional
- Friendly
- Confident

---

# Resume Tailoring Constraints

Allow users to lock sections.

Examples:

- Lock Summary
- Lock Experience
- Lock Projects
- Lock Skills
- Lock Education
- Lock Individual Bullet Points

Locked content must never be modified.

---

# Tech Stack

Frontend

- Next.js
- Tailwind CSS

Backend

- FastAPI

Resume Processing

- LaTeX Parser
- Structured Resume JSON
- pdflatex

AI

- Pluggable LLM (OpenAI / Claude)

Storage

- PostgreSQL
- Local or S3-compatible object storage

Deployment

- Docker Compose

---

# Development Roadmap

## Phase 1

- Authentication
- User Profile
- Resume Upload
- Multiple Master Resumes
- Resume Versioning

## Phase 2

- LaTeX Parser
- Structured JSON Model
- PDF Compilation

## Phase 3

- Resume Quality Analyzer
- Job Description Analyzer
- Resume Section Ranking

## Phase 4

- Small Batch Resume Editing
- Resume Validation
- Resume Diff Viewer
- Change Explanation Engine

## Phase 5

- ATS Report
- LinkedIn Message Generator
- Downloads
- UI Polish

---

# Definition of Done

A user can:

1. Upload one or more master LaTeX resumes.
2. Upload or paste a Job Description.
3. Generate a tailored resume preserving formatting and factual accuracy.
4. Review every change with explanations.
5. Compare versions.
6. Download:
   - Updated .tex
   - Updated PDF
   - ATS Report
   - Resume Quality Report
   - Resume Diff Report
   - LinkedIn Recruiter Message

---

# Out of Scope

- Job Search
- Auto Apply
- Browser Automation
- Recruiter Discovery
- Email Automation
- Interview Coach
- Salary Intelligence
- Career Dashboard
- Learning Agent

This MVP focuses on one goal: producing the highest-quality, truthful, ATS-friendly resume while preserving the original LaTeX document.
