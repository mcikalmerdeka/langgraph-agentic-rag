# Security and privacy policy

## Scope and principles

This policy applies to every Orrery Labs employee, contractor, and service that
touches company or customer data. We follow three principles: collect the
minimum data needed, give every record an owner and a classification, and make
access auditable. Security is a product requirement, not a compliance checkbox.

## Data classification

| Class | Examples | Handling |
| --- | --- | --- |
| Public | Marketing site, public docs, open-source code | No restriction |
| Internal | Roadmaps, internal metrics, non-sensitive design docs | Company accounts only |
| Confidential | Customer telemetry, contracts, billing data, incident details | Need-to-know; encrypted at rest and in transit |
| Restricted | Credentials, encryption keys, government IDs, health data | Vault-only; never in tickets, chat, or logs |

Customer telemetry is **Confidential**. It may be stored in the EU (Frankfurt)
or the US (Virginia) region selected by the customer. Cross-region replication
requires a signed data processing addendum. Customer data must never appear in
application logs, analytics events, or LLM prompts outside the approved
processing boundary.

## Access control

Production access is role-based and just-in-time. The requirements are:

1. A completed access review with the manager and the system owner.
2. Current security training.
3. A named buddy for the first five production changes.
4. An access grant scoped to the systems the person actually needs.

New hires do not receive production write access during their first **10
business days**. Read-only observability access may be granted in week one with
manager approval. Break-glass access exists for on-call responders; every use
creates an audit record and a follow-up review.

Passwords are managed in 1Password. Multi-factor authentication is required for
all company accounts. Service accounts use short-lived credentials where the
provider supports them. Secrets are never committed to Git; the pre-commit hook
and secret scanner block common patterns.

## Vendor risk

Any vendor that processes Confidential or Restricted data must complete:

- A security questionnaire and a review by the Security team.
- A data processing agreement.
- A SOC 2 Type II report or ISO/IEC 27001 certificate covering the relevant
  services.
- A documented data-retention and deletion commitment.

Vendor contracts follow the purchasing thresholds in the employee handbook. The
CFO approves annual contract values above $50,000; the CEO approves values above
$250,000. A security review is required regardless of contract value when
Confidential or Restricted data is involved.

## Incident response

Security incidents follow the same severity model as operations incidents, with
additional notification requirements:

- **Sev-1 security incident:** page the CISO within 15 minutes; open a bridge;
  preserve evidence; do not delete logs.
- **Suspected personal data breach:** notify Legal within 1 hour. Legal
  determines whether the 72-hour GDPR regulator notification applies.
- **Customer notification:** only after Legal and the CISO approve the wording.
- **Postmortem:** within 5 business days; blameless; action items tracked in
  Linear.

Report a suspected incident to `security@orrery.example` or the
`#security-incident` Slack channel. Do not investigate alone if customer data
may be exposed.

## Logging, retention, and backups

- Application logs: 30 days hot storage, 13 months cold storage.
- Audit logs: 1 year, immutable.
- Customer data: deleted within 30 days of contract termination, unless a legal
  hold applies.
- Backups: 35-day retention, encrypted with customer-specific keys on
  Enterprise.
- Dead-letter queues: 14 days for Cinder events.

Logs must not contain Restricted data. If a log line contains Confidential data,
it must be redacted before it leaves the production boundary.

## Compliance

Orrery Labs maintains a SOC 2 Type II report covering 2025-04-01 through
2026-03-31, issued on 2026-04-15. The company has been ISO/IEC 27001 certified
since 2025-11-20. An external penetration test is performed annually; the
executive summary is available under NDA. The next SOC 2 audit window begins in
April 2027.

## Reporting and questions

Security questions: `security@orrery.example`.
Privacy questions: `privacy@orrery.example`.
This policy is reviewed annually and after every Sev-1 security incident.
