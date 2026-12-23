# AGENTS.md - Development Rules & Guidelines

- **Testing**: Run relevant tests after every code modification.
- **Integrity**: Do not fabricate test results or benchmark metrics.
- **AI Usage Log**: Update `docs/AI_USAGE_LOG.md` whenever AI tools are used for development or modifications.
- **Reviews**: Place all review reports inside `docs/ai_reviews/`.
- **API Quota Management**: Avoid sending overly large contexts or batching too many heavy file reads/terminal outputs in a single turn to prevent exceeding Gemini free-tier TPM (Tokens Per Minute) limits. Keep requests concise and modular.

## Project Context & Initialization

Before starting any development task:

1. Read `README.md` to understand the project architecture and usage.
2. Read `PROJECT_STATUS.md` to understand the latest development progress, completed tasks, and pending work.
3. Follow all applicable rules in this `AGENTS.md`.
4. Do not duplicate completed work or modify existing implementations without a clear reason.

## Progress Maintenance

1. Update `PROJECT_STATUS.md` after completing significant development tasks.
2. Record completed work, test results, known issues, and remaining tasks.
3. Keep the progress record consistent with the actual codebase.
4. Never mark a task as completed without verifying its implementation.