---
description: Screen resumes against a job description with the talent-agent MCP server (no API key needed)
argument-hint: <job-description-file> <resume-folder-or-files>
---

Screen candidates with the **talent-agent** MCP tools. Arguments: $ARGUMENTS
(first the job description file, then the resume folder or files).

1. Read the job description file, then call `evaluate_candidates` with `job_description` (its full text)
   and `resume_paths` (absolute paths).
2. If the result is a Markdown report, the server had its own model: summarise it and stop.
3. If the result is JSON with `"mode": "host-driven ..."`, YOU are the reasoning engine. Follow each
   `next_step` exactly and apply the `guidelines` the server returns:
   - `submit_job_requirements`: atomic requirements R1..Rn, must_have only when the posting requires it,
     3-8 search keywords each.
   - For **every** candidate: `get_candidate_evidence`, then `submit_candidate_assessment` with one entry
     per requirement. Copy evidence quotes **verbatim** from `resume_text`. Include `profile` when
     `needs_profile` is true. If the reply lists `unverified_quotes`, resubmit that candidate with exact quotes.
   - `get_ranking`, then `finalize_screening` with a neutral narrative (never change scores or ranking)
     and interview kits: one role-level kit (`candidate_id: null`) plus one per id in `interview_kits_needed`.
4. Present the ranking table, the key evidence for the top two candidates, the main risks to verify,
   and the top three interview questions per shortlisted candidate.

Judge only job-relevant evidence. Never consider age, gender, ethnicity, nationality, religion, family
status, health or other protected characteristics. The result is decision support; a human decides.
