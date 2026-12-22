# Design note: reading resumes from Amazon S3 or Azure Blob Storage

**Status:** Amazon S3 is built on the `cloudStorage` branch (read-only, next to the local inbox) and has not
been tested against a real bucket yet. Azure Blob Storage is still planned.
**Written against:** commit `8f11514` on the `development` branch. Line numbers may drift as the code changes.

## What was built for S3 (`cloudStorage` branch)

- `src/talent_agent/sources/`: `base.py` (the `RoleFolder` / `InputFile` interface), `local.py` (the local
  folder logic moved out of `inbox.py`, unchanged) and `s3.py` (`S3RoleSource`: lists the bucket once per
  Refresh, downloads lazily, caches by ETag, enforces the file size limit, never writes).
- `services/inbox.py`: reads roles from both sources. Closing an S3 role archives only its reports and
  records it as closed; reopening brings it back. A local folder wins a name clash.
- `config.py` (`INBOX_S3_*` settings), `services/container.py` (builds the S3 source when a bucket is set),
  `services/upcoming.py` (names already used by an S3 role are refused), the Roles UI (Source column, close
  wording), `.env.example` and `README.md`.
- Decisions taken: read-only access; results stay local; AWS credential chain only; opt-in.
- Not done yet: `boto3` is not added to `pyproject.toml` / `uv.lock` (needs approval and internet), and there
  are no S3 tests (`moto` or a fake client).

## Goal

Let folder-based screening read job descriptions and resumes from cloud storage (Amazon S3 or Azure Blob
Storage) as well as from a local folder. The local folder stays the default, and the cloud options are opt-in.

## Where inputs are read today

Every read or move of role files happens in two places:

- [`services/inbox.py`](../src/talent_agent/services/inbox.py) scans role folders, reads `job.md` and the
  resumes, and moves folders when a role is closed or reopened.
- [`services/upcoming.py`](../src/talent_agent/services/upcoming.py) creates, lists and activates upcoming-role
  folders.

The rest of the app receives only file names and file contents: the LangGraph workflow, scoring, duplicate
detection, reports, review packs, API and UI. Those parts do not need to change.

**Approach:** put the folder operations behind one interface (`RoleSource`) with three implementations: local
folder (today's behaviour), S3 and Azure Blob.

## New files

| File | Purpose |
|---|---|
| `src/talent_agent/sources/__init__.py` | Package exports. |
| `src/talent_agent/sources/base.py` | `RoleSource` interface: `list_roles()`, `read_job(role)`, `list_resumes(role)`, `read_resume(role, name)`, `move_role(role, target)` (close, reopen, activate). |
| `src/talent_agent/sources/local.py` | Today's local-folder logic, moved out of `inbox.py` unchanged: role scan, symlink and outside-folder checks, `_job_file`, `_resume_files`. |
| `src/talent_agent/sources/s3.py` | Amazon S3 version, using AWS's official `boto3` library. Layout: `s3://<bucket>/<prefix>/<role>/job.md` and `.../<role>/resumes/`. |
| `src/talent_agent/sources/azure_blob.py` | Azure Blob version, using Microsoft's `azure-storage-blob` and `azure-identity` libraries, with the same layout inside a container. |
| `src/talent_agent/sources/factory.py` | Picks the source from settings, like [`storage/factory.py`](../src/talent_agent/storage/factory.py) does for the database. |
| `tests/test_sources.py` | The same contract tests for every source, offline: S3 with `moto` (a fake S3 for tests), Azure with a mocked client. No cloud account needed. |

## Files to change

| File | Change |
|---|---|
| [`config.py`](../src/talent_agent/config.py) | New settings: `INBOX_SOURCE` (`local` default, `s3`, `azure`); `S3_BUCKET`, `S3_PREFIX`, `S3_REGION`; `AZURE_ACCOUNT_URL`, `AZURE_CONTAINER`, `AZURE_PREFIX`; a maximum download size per file. |
| [`services/inbox.py`](../src/talent_agent/services/inbox.py) | Replace direct file access with source calls in: `_scan_role_folders` (lines ~428–439), `_read_inputs` (~441–443), `job_text` / `resume_text` (~140–156), `close_role` / `reopen_role` moves (~161–277), and the helpers `_job_file`, `_resume_files`, `_title_from_job`, `_read_text` (~548–584). Fingerprints and reuse already work on file contents, so they stay the same. |
| [`services/upcoming.py`](../src/talent_agent/services/upcoming.py) | Use the source for create, list and activate instead of local folders. |
| [`services/container.py`](../src/talent_agent/services/container.py) | Build the source and pass it to `RoleInbox`, which passes it on to `UpcomingRoles`. |
| [`ui/modules/upcoming.py`](../src/talent_agent/ui/modules/upcoming.py) (~line 180), [`ui/modules/screening.py`](../src/talent_agent/ui/modules/screening.py) | Change the "put resumes in this folder" wording so it also fits cloud storage. |
| [`ui/views/about.py`](../src/talent_agent/ui/views/about.py) | Show where inputs come from (local folder, S3 or Azure). |
| `pyproject.toml`, `uv.lock` | Optional install groups: `s3 = ["boto3"]`, `azure = ["azure-storage-blob", "azure-identity"]`; `moto` in `dev`. Updating `uv.lock` needs internet access. |
| `.env.example`, `README.md`, `Dockerfile` | Document the settings and how to sign in. Install the optional group in the Docker image if used. |

**No change needed:** API endpoints, the LangGraph workflow, matching and scoring, duplicate detection, reports,
forwarding and review packs.

## Decisions to make before building

1. **Read-only or read-write cloud access.** Closing a role or activating an upcoming one moves folders today. In
   S3 or Azure a "move" means copying and then deleting, which needs delete permission. *Recommended:* read-only
   access, with the app tracking closed and upcoming roles locally.
2. **Where results are saved.** *Recommended:* reports, archives, review packs and plans stay on the local
   machine (`REPORTS_DIR`). Only the inputs come from the cloud.
3. **Credentials.** Never put cloud keys in `.env` or the repo. Use the standard sign-in on the machine (an AWS
   profile or SSO, or `az login` / a managed identity), with a least-privilege role: read-only, one bucket or
   container, one prefix.
4. **Privacy.** Opt-in only. Local stays the default, and choosing S3 or Azure means the app makes network calls
   to that provider.
5. **Speed and cost.** Each Refresh lists the bucket. Use each object's change marker (ETag) to skip downloading
   resumes that have not changed.

## Security checklist for the implementation

- Accept only role names that match the existing `_ROLE_NAME` pattern. Never build keys or paths from raw
  request input.
- Read only under the configured prefix. Ignore keys outside it, and names starting with `_` or `.`.
- Enforce the existing file-type and size limits before parsing a download.
- Download into memory only; do not write resumes to temporary files.
- Keep all source tests offline (`moto` and mocks). No real cloud account in CI.
