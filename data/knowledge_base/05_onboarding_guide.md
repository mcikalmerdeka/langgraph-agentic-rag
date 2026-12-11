# Onboarding guide

## Before day one

People Ops ships the laptop and account invitations before the start date. Your
manager assigns a buddy and a first-week schedule. Complete the emergency
contact form and the equipment agreement in the HR portal. If anything is
missing, email `people@orrery.example`.

## Week 1: orientation

- Attend the company overview, product walkthrough, and security training.
- Meet your team and your buddy; book 30-minute intro chats with the people you
  will work with most.
- Read the employee handbook, the security and privacy policy, and your team's
  charter.
- Set up Slack, Linear, Notion, GitHub, Grafana, PagerDuty, and 1Password.
- Shadow one on-call handoff or one customer call, depending on your role.
- Ship one documentation-only change to practice the review workflow.

You will not receive production write access in week one. Read-only
observability access may be granted with manager approval so you can follow
along during shadowing.

## Week 2: context and first change

- Clone the repositories your team owns and run the local development setup.
- Read the last three ADRs and the most recent postmortem for your area.
- Pick a small, well-scoped change with your buddy. It should be shippable
  within the week.
- Open a draft pull request early and ask for feedback before polishing.
- Learn the deployment pipeline in staging; do not deploy to production yet.

## Weeks 3–4: first real contribution

- Complete a scoped project with a clear acceptance criterion.
- Present what you learned at the team demo.
- Meet your manager for a 30-day check-in: what is working, what is confusing,
  and what you want to learn next.
- Update the onboarding guide with anything that was missing or wrong. New hires
  are the best reviewers of onboarding.

## Production access

Production write access is granted only after all of the following:

1. At least **10 business days** of employment.
2. A completed access review with your manager and the system owner.
3. Current security training.
4. A named buddy for your first five production changes.

Access is scoped to the systems you need and expires after 90 days unless
renewed. On-call responders can use break-glass access; every use is audited and
reviewed.

## Tools and accounts

| Tool | Purpose | Owner |
| --- | --- | --- |
| Slack | Communication | IT |
| Linear | Tracked work | Your team |
| Notion | Durable documentation | Your team |
| GitHub | Code and reviews | Engineering |
| Grafana | Dashboards and alerts | SRE |
| PagerDuty | On-call and incidents | SRE |
| 1Password | Secrets and credentials | Security |

If a tool is missing, ask your manager to open an IT request. Do not create a
personal account for company work.

## Who to ask

- **Your manager:** priorities, scope, and career questions.
- **Your buddy:** day-to-day questions and local conventions.
- **People Ops:** benefits, payroll, and leave.
- **Security:** suspected incidents, access reviews, and data handling.
- **IT:** laptop, accounts, and access problems.

## Glossary

- **ADR:** architecture decision record; a short document explaining a
  consequential technical choice.
- **Atlas:** the knowledge graph platform.
- **Beacon:** the AI operations agent and incident tooling.
- **Cinder:** the internal data pipeline owned by Platform Data.
- **Kestrel:** the September 2026 Atlas gateway outage.
- **Sev-1:** a customer-facing outage, data loss, or confirmed security breach.
- **SLO:** service level objective; the reliability target a team commits to.
- **SOC 2:** an independent audit report on security controls.

Welcome to Orrery Labs. Ask questions early and often; the documentation improves
when people use it.
