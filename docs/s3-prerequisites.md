# Prerequisites: reading resumes from Amazon S3

Talentenza can read roles (job description and resumes) from an Amazon S3 bucket, next to the local inbox
folder. The code is in [`src/talent_agent/sources/s3.py`](../src/talent_agent/sources/s3.py). It is **off by
default** and **has not been tested against a real bucket yet**. This page lists everything needed before
turning it on.

How it behaves (read-only, Source column, closing an S3 role, name clashes) is described in the README under
[Resumes from Amazon S3](../README.md#resumes-from-amazon-s3-optional).

## 1. AWS account and bucket

- [ ] An AWS account, preferably one meant for this purpose rather than a personal or production account.
- [ ] An S3 bucket in a region that fits your data rules (for example an EU region for candidates in the EU).
- [ ] **Block Public Access** turned on for the bucket (the AWS default for new buckets).
- [ ] Encryption at rest. S3 encrypts new objects with SSE-S3 by default. If the bucket uses **SSE-KMS** with
      your own key, the login in step 3 also needs `kms:Decrypt` on that key.
- [ ] Optional: versioning, a lifecycle rule for old resumes, and CloudTrail data events for an access log.

## 2. Bucket layout

Use the same layout as the local inbox, under one prefix (for example `roles/`):

```
s3://<bucket>/roles/
├── data-engineer/
│   ├── job.md                 # or job.txt
│   └── resumes/
│       ├── 01_jane_doe.pdf    # .pdf, .docx, .txt or .md, up to 10 MB each
│       └── 02_john_roe.docx
└── qa-lead/
    ├── job.md
    └── resumes/
```

- Role folder names: letters, numbers, spaces, `-`, `_` or `.`, starting with a letter or number. Anything
  else is ignored, including names starting with `_` or `.`.
- Files in deeper sub-folders, other file types and hidden files are ignored.

## 3. A read-only AWS login

Talentenza never writes to or deletes from the bucket, so a read-only policy is enough. Replace `<bucket>`
and `roles` with your bucket name and prefix:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "ListRoles",
      "Effect": "Allow",
      "Action": "s3:ListBucket",
      "Resource": "arn:aws:s3:::<bucket>",
      "Condition": { "StringLike": { "s3:prefix": ["roles/*"] } }
    },
    {
      "Sid": "ReadRoleFiles",
      "Effect": "Allow",
      "Action": "s3:GetObject",
      "Resource": "arn:aws:s3:::<bucket>/roles/*"
    }
  ]
}
```

- [ ] Attach it to an IAM Identity Center (SSO) permission set, or to a role used only by Talentenza.
- [ ] Do **not** use the AWS root user, and do not create long-lived access keys for this.

## 4. Sign in on the machine that runs Talentenza

- [ ] Install the **AWS CLI v2** from AWS's official site (docs.aws.amazon.com/cli). Installing it changes
      the machine, so get approval first.
- [ ] Set up a profile, for example `aws configure sso --profile talentenza-s3`, then sign in with
      `aws sso login --profile talentenza-s3`. Logins expire, so sign in again when needed.
- [ ] Check access: `aws s3 ls s3://<bucket>/roles/ --profile talentenza-s3`.
- [ ] **Never** put AWS access keys in `.env`, in the code or in the repository.

When deployed on AWS (EC2, ECS, Lambda), use the instance or task role instead of a profile.

## 5. The boto3 package

Talentenza loads `boto3` (AWS's official Python SDK) only when a bucket is configured, and it is **not
installed yet**. Adding it downloads packages from PyPI and changes `pyproject.toml` and `uv.lock`, so get
approval first. Then:

```bash
source scripts/env.sh
uv add --optional s3 boto3      # records it as an optional extra and updates uv.lock
uv sync --extra s3 --extra dev  # installs it, keeping the test tools
```

- [ ] To make sure the launcher always includes it, add `--extra s3` to the `uv run` commands in
      [`scripts/env.sh`](../scripts/env.sh) (`ta_api`, `ta_api_claude`).
- [ ] If Docker is used, install the extra in the [`Dockerfile`](../Dockerfile) too.

Without `boto3`, setting a bucket stops the app at startup with a message pointing here.

## 6. Settings in `.env`

```
INBOX_S3_BUCKET=<bucket>
INBOX_S3_PREFIX=roles
INBOX_S3_REGION=eu-west-1          # the bucket's region
INBOX_S3_PROFILE=talentenza-s3     # the profile from step 4
INBOX_S3_ENDPOINT_URL=             # leave empty for AWS
```

Then restart Talentenza. The API log shows `Inbox: also reading roles from s3://<bucket>/roles/ (read-only)`.

## 7. Network, privacy and cost

- [ ] The machine needs HTTPS access to `s3.<region>.amazonaws.com` (and the SSO sign-in pages). Behind a
      company proxy, set `HTTPS_PROXY`.
- [ ] **Privacy:** resumes are downloaded from AWS to this machine. Nothing is uploaded to S3. If Claude test
      mode is on, the resumes are then also sent to Anthropic, so use made-up resumes only.
- [ ] **Cost:** AWS charges for storage, for LIST and GET requests (one listing per Refresh, plus downloads of
      new or changed files) and for data transfer out of AWS. Check current S3 pricing for your region.

## 8. Before relying on it: tests to add

The S3 code has no tests yet. Add them before using real candidate data:

- [ ] `moto` (a fake S3 for tests, offline): `uv add --optional dev "moto[s3]"`.
- [ ] `tests/test_s3_source.py`:
  - the bucket is listed into roles;
  - job and resume files are picked up;
  - unsafe names, deeper files and unsupported types are ignored;
  - files over 10 MB are refused;
  - unchanged files are not downloaded twice (ETag cache);
  - a role that changes between listing and download gives an error, not stale data.
- [ ] Inbox tests:
  - S3 and local roles are listed together, with the Source shown;
  - closing and reopening an S3 role leaves the bucket unchanged;
  - a local folder wins a name clash;
  - local roles keep working when S3 can't be reached.
- [ ] A manual check with a test bucket and made-up resumes, before any real data.

## Later: Azure Blob Storage

Not built. It would follow the same pattern as S3:

- a `src/talent_agent/sources/azure_blob.py` with an `AzureRoleSource` using Microsoft's
  `azure-storage-blob` and `azure-identity` libraries (sign in with `az login` or a managed identity);
- `INBOX_AZURE_*` settings in [`config.py`](../src/talent_agent/config.py), built in
  [`services/container.py`](../src/talent_agent/services/container.py);
- `RoleInbox` in [`services/inbox.py`](../src/talent_agent/services/inbox.py) taking a list of remote sources
  instead of one S3 source.
