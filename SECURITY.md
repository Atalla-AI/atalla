# Security

Report vulnerabilities privately through GitHub: **Security → Report a
vulnerability** on this repository. Do not open a public issue.

## What is and is not protected

* File access is confined to a workspace folder; symlinks are resolved first.
* SQL runs as one read-only statement with external access, extension loading
  and configuration changes disabled, in a worker process with time, row and
  output limits. This is defence in depth, **not** an operating-system sandbox.
* The local runtime binds to 127.0.0.1 and requires a per-session token plus a
  recognized Host and Origin. Anyone holding the token can use the workspace.
* PII handling is pattern-based and does **not** anonymize data.
* Memory limits apply to DuckDB steps; Polars steps are bounded only by row limits.
