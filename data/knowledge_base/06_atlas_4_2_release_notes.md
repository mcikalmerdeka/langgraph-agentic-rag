# Atlas 4.2 release notes

## Release summary

Atlas 4.2 was released on **2026-05-18**. It focuses on faster graph sync,
better lineage, and policy-aware retrieval. All customers on Starter, Growth,
and Enterprise receive the update automatically; no maintenance window is
required.

## New features

### Incremental graph sync

Atlas now reconciles only changed source records instead of rebuilding the
entire graph. Incremental sync is available for PostgreSQL, Snowflake,
BigQuery, S3, and Kafka connectors. In internal benchmarks, a 10-million-entity
graph synced 6.4× faster than in 4.1.

### Column-level lineage

The lineage view now traces a graph property back to a specific source column,
not just the source table. This is available for PostgreSQL, Snowflake, and
BigQuery. S3 JSON sources show table-level lineage only.

### Policy-aware search

Search results now respect Atlas policies at query time. A user who cannot see
an entity will not see it in search results, suggestions, or graph traversal.
Policy-aware search is generally available on Growth and Enterprise; Starter
customers receive it in 4.3.

### Connector health dashboard

The connector health dashboard shows sync lag, error rate, last successful run,
and a per-connector timeline. Data can be delayed by up to five minutes during
the 4.2 rollout.

## Deprecations

### Legacy REST connector (`atlas-rest-v1`)

The legacy REST connector is deprecated. **End of life is 2026-06-30.** After
that date, `atlas-rest-v1` stops syncing. The replacement is `atlas-http-v2`,
which supports OAuth 2.0, cursor pagination, and signed webhooks. Customers must
migrate by **2026-09-30** to keep historical connector configuration.

Migration steps:

1. Create an `atlas-http-v2` connector in the Atlas console.
2. Re-authorize the source with OAuth 2.0.
3. Update webhook signatures to the `X-Atlas-Signature` header.
4. Run a dry-run sync in staging and compare entity counts.
5. Disable the legacy connector after the first successful full sync.

### Webhook payload changes

Webhook deliveries now include a `schema_version` field. Consumers should
ignore unknown fields and tolerate additive changes. The old payload remains
valid until 2026-09-30.

## Pricing changes

Effective **2026-07-01**:

- Starter overage changes from **$0.35** to **$0.40 per 1,000 API calls**.
- Growth now includes **2,000,000 API calls per month**, up from 1,500,000.
- Enterprise pricing is unchanged and remains negotiated.

The Starter base fee remains $499 per month. Customers with an annual commitment
keep their contracted overage rate until renewal.

## Upgrade notes

- No action is required for managed cloud customers.
- Customer VPC deployments should upgrade the Atlas agent to `4.2.1` before
  enabling incremental sync.
- The GraphQL schema adds fields; it does not remove any fields in 4.2.
- The `atlas-rest-v1` connector is hidden for new tenants immediately.

## Known issues

- Connector health data may lag by five minutes during the rollout.
- Column-level lineage is not available for S3 JSON sources.
- Policy-aware search is in beta for Enterprise tenants with more than 50
  million entities.
- The audit log export may include duplicate rows for events between 2026-05-18
  and 2026-05-20.

## Support

Contact support through the Atlas console or `support@orrery.example`. For
migration help, ask for the Atlas 4.2 migration playbook.
