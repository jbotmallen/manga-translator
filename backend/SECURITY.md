# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in this project, please **do not open
a public issue**. Instead, email the maintainer directly or use GitHub's
private security advisory feature ("Security" tab → "Report a vulnerability").

Please include:
- A description of the issue and its impact
- Steps to reproduce
- Affected version / commit SHA

You should expect an initial response within 7 days.

## Scope

This project loads ML model weights (`.pt` / pickle format) from local disk
and from Hugging Face Hub. Loading a tampered weights file can result in
arbitrary code execution. Only use the pinned model revisions shipped in this
repository, or weights you trust and have verified.

## Third-Party Data

The pipeline can send image content and OCR text to:
- Google Gemini API (primary translation path)
- Google Translate via `deep-translator` (fallback path, unofficial scraper)

Do not pass material you are not licensed to upload to those services.
