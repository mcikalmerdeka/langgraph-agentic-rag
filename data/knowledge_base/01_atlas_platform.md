# Atlas platform guide

## What Atlas is

Atlas is Orrery Labs' knowledge graph platform. It ingests structured and
unstructured data from customer systems, resolves entities, and exposes a
policy-aware graph through a GraphQL API. Teams use Atlas to answer questions
across data that would otherwise be trapped in separate tools.

Atlas is available as a managed cloud service in the EU (Frankfurt) and the US
(Virginia). Customer data stays in the region selected at provisioning time
unless the customer signs a cross-region addendum.

## Core concepts

- **Entity:** a node in the graph, such as a customer, product, or contract.
- **Relationship:** a typed edge between entities, with provenance metadata.
- **Connector:** an integration that syncs data into Atlas.
- **Policy:** a rule that controls which users or services can see an entity or
  relationship.
- **Graph sync:** the process that reconciles source changes with the graph.

Every entity and relationship carries provenance: source system, source record
ID, last-seen timestamp, and the connector that produced it. Atlas never
silently overwrites a conflicting value; conflicts are surfaced in the
reconciliation queue.

## Connectors

Atlas ships with connectors for PostgreSQL, Snowflake, BigQuery, Amazon S3,
Apache Kafka, and generic REST sources. The legacy REST connector
(`atlas-rest-v1`) is deprecated in Atlas 4.2; see the release notes for the
migration timeline.

Connector limits by tier:

| Tier | Connectors | API calls included / month | SLA |
| --- | --- | --- | --- |
| Starter | 5 | 500,000 | 99.5% |
| Growth | 25 | 2,000,000 | 99.9% |
| Enterprise | Unlimited | Negotiated | 99.95% |

Connectors run on a schedule or in response to change events. The minimum sync
interval is 15 minutes for Starter and 5 minutes for Growth and Enterprise.
Incremental sync is available for PostgreSQL, Snowflake, BigQuery, S3, and
Kafka.

## Pricing

| Tier | Monthly base | Included API calls | Overage |
| --- | --- | --- | --- |
| Starter | $499 | 500,000 | $0.40 per 1,000 calls |
| Growth | $1,900 | 2,000,000 | $0.30 per 1,000 calls |
| Enterprise | Custom | Negotiated | Negotiated |

Prices are exclusive of tax. Annual commitments receive a 15% discount on the
base fee. Overage is billed monthly in arrears and is capped at the customer's
contracted ceiling; customers can set a hard cap in the billing console.

## API limits and quotas

The GraphQL API is rate-limited per tenant. Starter allows 50 requests per
second with bursts up to 100; Growth allows 200 requests per second with bursts
up to 400; Enterprise limits are negotiated. A `429` response includes a
`Retry-After` header. Bulk exports use the asynchronous export API and are not
counted against the interactive rate limit.

## Support and service levels

- **Starter:** email support, response within 24 business hours.
- **Growth:** email and Slack Connect, response within 8 business hours; Sev-1
  response within 2 hours.
- **Enterprise:** dedicated support, Sev-1 response within 1 hour, quarterly
  service reviews.

The SLA covers API availability, not data freshness. Planned maintenance is
announced at least five business days in advance and is excluded from the SLA.

## Security and compliance

Atlas is covered by the Orrery Labs SOC 2 Type II report for the period
2025-04-01 through 2026-03-31, issued on 2026-04-15. Orrery Labs has been
ISO/IEC 27001 certified since 2025-11-20. A penetration test is performed
annually by an external firm; the executive summary is available under NDA.

Atlas supports SSO through SAML and OIDC, SCIM provisioning, audit logs, and
customer-managed encryption keys on Enterprise. Data classification and
retention rules are described in the security and privacy policy.

## Atlas 4.2

Atlas 4.2 was released on 2026-05-18. It adds incremental graph sync,
column-level lineage, policy-aware search, and connector health dashboards.
See the Atlas 4.2 release notes for deprecations and upgrade steps.
