# Kestrel outage postmortem

## Summary

On **2026-09-14**, the Atlas API in the EU region was degraded for **47
minutes**, from 13:12 to 13:59 UTC. Approximately **12% of Atlas Growth
customers** in the EU region saw elevated latency and intermittent `503`
responses. No data was lost. The incident was caused by connection-pool
exhaustion in `atlas-gateway` after a customer webhook retry storm.

## Impact

- 47 minutes of degraded API availability.
- 12% of EU Growth customers affected; Starter and Enterprise tenants were not
  affected because they use separate gateway pools.
- p99 latency peaked at 9.8 seconds; error rate peaked at 38%.
- No customer data was lost or exposed.
- Two customers reported failed background jobs; both were replayed after
  mitigation.

## Timeline (UTC)

| Time | Event |
| --- | --- |
| 13:05 | Grafana alerts on `atlas-gateway` p99 latency above 5 seconds. |
| 13:09 | Atlas on-call is paged. |
| 13:12 | Sev-1 declared; incident bridge opened. |
| 13:18 | Communications lead posts the first status update. |
| 13:22 | Status page moved to "investigating". |
| 13:31 | Connection-pool saturation identified in `atlas-gateway`. |
| 13:38 | Affected tenant's webhook retries disabled; pool scaled from 40 to 120. |
| 13:46 | Error rate falls below 5%; latency improving. |
| 13:59 | Mitigated; status page moved to "monitoring". |
| 14:20 | Metrics stable for 20 minutes; incident resolved. |

## Root cause

A customer's webhook consumer was misconfigured to retry every failed delivery
five times with no jitter and no retry budget. A downstream schema change made
the consumer fail fast, so every event was retried in a tight loop. The retries
arrived at `atlas-gateway` faster than the connection pool could recycle
connections.

The gateway pool had a hard limit of 40 connections. The circuit breaker was
configured to open at a 90% error rate, which was too high to protect the pool.
Once the pool was exhausted, healthy requests queued behind retries, driving
p99 latency to 9.8 seconds and producing `503` responses.

## Contributing factors

- No per-tenant concurrency limit on webhook ingestion.
- Circuit breaker threshold (90%) was too permissive.
- The runbook did not include a pool-scaling step.
- The dashboard showed error rate and latency but not pool saturation.
- The customer's retry configuration was not validated during onboarding.

## Remediation

| Action | Owner | Status |
| --- | --- | --- |
| Add connection-pool autoscaling (40–200) | Atlas Platform | Done 2026-09-21 |
| Add retry jitter and a retry budget to webhook delivery | Integrations | Done 2026-09-28 |
| Lower circuit breaker threshold to 50% | Atlas Platform | Done 2026-09-21 |
| Add per-tenant webhook concurrency limits | Integrations | Done 2026-10-05 |
| Add pool saturation panel to the Atlas dashboard | SRE | Done 2026-09-19 |
| Add pool-scaling step to the Sev-1 runbook | Beacon Ops | Done 2026-09-16 |
| Add a webhook retry-configuration check to onboarding | Customer Success | In progress |
| Run a game day with a synthetic retry storm | SRE | Scheduled 2026-11-12 |

## Lessons

1. **Retries need budgets, not just limits.** Five retries without jitter can
   amplify an outage. Every retry policy needs a budget and backoff.
2. **Alert on saturation, not only errors.** Pool usage would have paged us
   earlier than latency did.
3. **Tenant isolation is a reliability control.** A single customer's
   misconfiguration should not exhaust a shared pool.
4. **Runbooks must include the boring fix.** Scaling the pool was the fastest
   mitigation, but it was not in the runbook.
5. **Test the failure mode.** The game day will exercise a retry storm against a
   staging gateway before the next quarter.

## Appendix: key metrics

- Peak requests per second: 18,400 (baseline 4,200).
- Peak pool utilization: 100% for 22 minutes.
- Peak p99 latency: 9.8 seconds.
- Peak error rate: 38%.
- Time to detect: 3 minutes.
- Time to mitigate: 47 minutes.
