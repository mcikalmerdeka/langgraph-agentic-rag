# Cinder architecture and ownership

## What Cinder is

Cinder is Orrery Labs' internal data pipeline. It ingests product telemetry,
billing events, and customer configuration changes, transforms them into
analytics-ready tables, and publishes curated marts to Atlas and to the internal
warehouse. Cinder is not a customer-facing product, but Atlas and Beacon both
depend on it.

## Architecture

Cinder has five stages:

1. **Ingest:** producers write Avro events to Kafka topics. Every event has a
   schema ID registered in the schema registry.
2. **Validate:** a Flink validation job checks schema compatibility, required
   fields, and tenant isolation. Invalid events go to a dead-letter topic with
   the failure reason.
3. **Transform:** Flink jobs deduplicate, join, and enrich events. State is
   checkpointed to object storage every 30 seconds.
4. **Store:** transformed data lands in Apache Iceberg tables partitioned by
   tenant and event date.
5. **Publish:** dbt models build curated marts; a publisher syncs approved marts
   into Atlas.

The Cinder Scheduler is a Rust service that runs cron schedules and DAGs. It
provides per-tenant isolation, exactly-once handoff to Flink, and backpressure
signals. It is not Apache Airflow.

## Ownership and on-call

Cinder is owned by the **Platform Data** team, led by Elena Marchetti. The
on-call rotation is:

- **Primary:** `data-oncall@orrery.example`
- **Secondary:** `data-secondary@orrery.example`
- **Engineering manager:** Platform Data manager, engaged after 15 minutes for
  a Sev-1.

The rotation changes Monday at 09:00 UTC. PagerDuty service: `cinder-pipeline`.
The team also monitors the `#data-platform` Slack channel during business hours.

## Service levels

- Pipeline freshness SLO: 99.9% of tenant partitions refreshed within 15
  minutes of the source event.
- Data completeness SLO: 99.95% of valid source events reach the curated marts.
- Recovery time objective: 1 hour for a single-tenant replay; 4 hours for a
  regional Kafka outage.
- Recovery point objective: 15 minutes, based on Iceberg snapshots and Kafka
  retention.

Cinder retains raw Kafka events for 72 hours, Iceberg snapshots for 30 days, and
dead-letter events for 14 days.

## ADR-014: why Cinder does not use Airflow

Cinder originally used cron jobs and considered Apache Airflow in 2024. ADR-014
chose a purpose-built scheduler plus Flink for three reasons:

1. **Exactly-once handoff:** the scheduler commits offsets to Flink only after a
   checkpoint succeeds. Airflow's task model made this awkward.
2. **Multi-tenant isolation:** a noisy tenant must not delay another tenant's
   pipeline. The Cinder Scheduler enforces per-tenant queues and quotas.
3. **Backpressure:** Flink exposes backlog metrics that the scheduler uses to
   slow ingestion before the warehouse is overwhelmed.

The tradeoff is operational complexity: the team maintains its own scheduler
and has fewer off-the-shelf integrations than an Airflow deployment. The
decision is reviewed annually; the next review is scheduled for 2027-03.

## Data contracts and backfills

Every producer owns a data contract in the schema registry. A breaking schema
change requires a new major version, a migration plan, and sign-off from
Platform Data. Backfills require approval from the Platform Data manager and are
run through the `cinder-backfill` CLI; they are rate-limited to protect the
warehouse.

## Requesting a new pipeline

Open a Linear issue with the label `cinder-request`. Include the source, the
desired freshness, the tenant scope, the retention requirement, and the
downstream consumer. Platform Data reviews requests weekly and publishes a
design note before implementation.

## Incident playbook

1. Check the Cinder overview dashboard and the Kafka consumer lag panel.
2. If a single tenant is affected, isolate the tenant queue before restarting
   jobs.
3. If a Flink job is checkpointing slowly, scale the task managers rather than
   increasing parallelism blindly.
4. For a bad schema, roll back the producer or route events to the dead-letter
   topic; do not mutate the schema registry in place.
5. Open a Beacon incident if Atlas or a customer-facing product is affected.
