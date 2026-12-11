# Beacon operations and incident runbook

## What Beacon is

Beacon is Orrery Labs' AI operations agent. It watches telemetry, correlates
signals, proposes remediation steps, and can execute approved runbooks. Beacon
is designed to reduce mean time to detection and to keep incident responders
focused on decisions rather than dashboards.

Beacon is not autonomous by default. Proposed actions require human approval
unless the customer explicitly enables auto-remediation for a named runbook.

## Deployment modes

- **Orrery-managed cloud:** Beacon runs in Orrery's EU or US region with a
  dedicated tenant. This is the default for Starter and Growth.
- **Customer VPC:** Beacon runs inside the customer's cloud account. The
  customer owns the network boundary and the encryption keys. This is available
  on Enterprise.

Both modes emit audit events to the customer's SIEM. Beacon never stores
customer credentials in plaintext; secrets are held in the customer's vault or
in Orrery's managed secret store with envelope encryption.

## On-call model

Beacon Operations runs a 24/7 on-call rotation:

- **Primary:** first responder, one-week rotation.
- **Secondary:** backup, same rotation, engaged after 5 minutes without
  acknowledgement.
- **Engineering manager:** engaged after 15 minutes for Sev-1 or Sev-2.
- **CTO:** engaged after 30 minutes for Sev-1.

Rotation handoff is Monday at 10:00 Central European Time. The schedule lives in
PagerDuty under the service `beacon-ops`. Swap requests must be accepted in
PagerDuty at least 24 hours before the shift.

## Severity definitions

| Severity | Definition | Acknowledgement | Update cadence |
| --- | --- | --- | --- |
| Sev-1 | Customer-facing outage, data loss, or confirmed security breach | 5 minutes | Every 30 minutes |
| Sev-2 | Significant degradation or a single-customer outage | 30 minutes | Every 2 hours |
| Sev-3 | Minor issue with a workaround | Next business day | Daily |

## Sev-1 runbook

1. **Acknowledge** the page in PagerDuty within 5 minutes.
2. **Open the incident bridge** within 10 minutes. The bridge link is in the
   PagerDuty incident and the `#incident` Slack channel.
3. **Assign roles:** incident commander, communications lead, and scribe. The
   on-call primary is the default incident commander until relieved.
4. **Post the first status update** on `status.orrery.example` within 15
   minutes. State the affected product, region, and customer impact without
   speculating about the cause.
5. **Notify the executive on-call** within 30 minutes.
6. **Update every 30 minutes** until the incident is mitigated, even if there
   is no new information.
7. **Declare mitigation** when the customer-facing symptom is gone. Keep the
   incident open until the root cause is understood and monitoring is stable.
8. **Schedule the postmortem** within 5 business days. Postmortems are
   blameless and focus on systems, not individuals.

If the incident involves a suspected security breach, also page the CISO and
follow the security incident process. Do not discuss customer data in the
public status page.

## Communications

The communications lead owns the status page and customer notifications. Use
plain language, avoid internal jargon, and never include customer names without
approval from Legal. The status page has three states: investigating,
identified, and monitoring. A resolved update is posted after mitigation.

## Postmortems

Every Sev-1 and Sev-2 gets a written postmortem. The template covers summary,
impact, timeline, root cause, detection, response, remediation with owners and
dates, and lessons. Action items are tracked in Linear with the label
`postmortem`. The incident commander owns the document; the engineering manager
owns the follow-through.

## Tools

- PagerDuty service: `beacon-ops`
- Status page: `status.orrery.example`
- Runbooks: Notion → Beacon Operations → Runbooks
- Dashboards: Grafana → Beacon / Golden Signals
- Incident channel: `#incident`
