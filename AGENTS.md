# AGENTS.md - Development Rules & Guidelines

- **Testing**: Run relevant tests after every code modification.
- **Integrity**: Do not fabricate test results or benchmark metrics.
- **AI Usage Log**: Update `docs/AI_USAGE_LOG.md` whenever AI tools are used for development or modifications.
- **Scope exception**: When the user explicitly limits the allowed files, modify only those files. Do not edit `docs/AI_USAGE_LOG.md`, `PROJECT_STATUS.md`, or any other file merely to satisfy a general rule; report the scope limitation instead.
- **AI Usage Log Format**: 新紀錄一律插在 `docs/AI_USAGE_LOG.md` 第 2 節表格的 `|---|---|---|---|---|` 正下方；前後不得留空行，不得修改其他紀錄。每完成一個 Stage 就要記錄，不需等使用者提醒。
- **Reviews**: Place all review reports inside `docs/ai_reviews/`.
- **Conda Environment**: `mvtec-benchmark` (必須使用 `conda activate mvtec-benchmark` 進行虛擬環境啟用與所有測試/操作)

- **API Quota Management**: Avoid sending overly large contexts or batching too many heavy file reads/terminal outputs in a single turn to prevent exceeding Gemini free-tier TPM limits. Keep requests concise.




## File Safety and Version-Control Protection

The following rule applies to Cline, Codex, and every other AI Coding Agent:

> AI Coding Agents do not possess project-file restore, delete, or overwrite authority. Any operation that could cause an existing change to be lost requires explicit user authorization. When file state is unclear, preserve the current state and stop instead of attempting an automatic repair.

### Required pre-task Git inspection

Before making any change, run and inspect:

1. `git status`
2. `git diff`
3. `git diff --staged` when staged changes exist or may be relevant

Identify all existing modified, deleted, staged, and untracked paths. Treat changes that are not clearly part of the current task as belonging to the user or another Agent. If any change is unfamiliar, conflicting, or impossible to attribute, stop and ask the user. Do not repair, clean, revert, or overwrite it.

### Prohibited without explicit authorization

Do not run or invoke any operation whose purpose or effect is to discard, restore, replace, or clean existing project content, including:

- `git restore`, `git checkout -- <file>`, `git reset --hard`, `git clean`, or equivalent Git commands.
- IDE or tool actions such as Discard Changes, Revert Changes, Restore, Reset, or Rollback.
- Bulk overwrite, regeneration, replacement, deletion, move, or rename of existing files.
- Conflict resolution that selects one side by overwriting the other side.
- Reverting a file merely to make tests pass, resolve a conflict, or return to a clean working tree.

Explicit authorization must identify the target file(s) and the intended restore, delete, or overwrite purpose. Authorization for one file or operation does not apply to other files.

### Strict modification scope

- State the allowed file list or directory scope before editing.
- Modify only files necessary for the requested task. Do not edit `src/`, `scripts/`, `tests/`, `README.md`, experiment outputs, or unrelated documentation unless the user explicitly includes them.
- Preserve user and other-Agent changes exactly, including unrelated formatting and diff hunks.
- Prefer the smallest local patch. Do not rewrite an entire file because existing content could be improved.
- Do not delete, move, rename, or recreate an existing file without explicit authorization.
- If implementation requires expanding the authorized scope, stop and request approval before editing additional files.
- If a conflict is encountered, preserve the existing content and stop to report the conflict. Never choose a version autonomously.

### Required post-task Git inspection

After every task that changes files, run and inspect:

1. `git status`
2. `git diff`
3. `git diff --stat`
4. `git diff --staged` when staged changes exist or staging is relevant

Confirm that every changed path is authorized, no file was unexpectedly deleted or restored, and no user or other-Agent change was overwritten. If an unexpected change is found, stop and report it; never use Git restore or destructive cleanup to hide it.

### Required completion report

Every final task report must list:

- Files modified and the purpose of each modification.
- Git operations performed, including status and diff inspections.
- Tests executed and their actual results, or that testing was explicitly not requested.
- Whether unexpected file changes were found.
- Unresolved conflicts, blockers, or remaining risks.

## Project Context & Initialization

Before starting any development task:

1. Read `README.md` to understand the project architecture and usage.
2. Read `PROJECT_STATUS.md` to understand the latest development progress, completed tasks, and pending work.
3. Follow all applicable rules in this `AGENTS.md`.
4. Read any other repository Agent instruction files discovered during the initial inspection.
5. Run and inspect the required pre-task Git status and diff checks above.
6. Do not duplicate completed work or modify existing implementations without a clear reason.

## Progress Maintenance

1. Update `PROJECT_STATUS.md` after completing significant development tasks.
2. Record completed work, test results, known issues, and remaining tasks.
3. Keep the progress record consistent with the actual codebase.
4. Never mark a task as completed without verifying its implementation.
