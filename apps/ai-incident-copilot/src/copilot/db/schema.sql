-- Copyright (c) 2026 Oracle and/or its affiliates.
-- Licensed under the Universal Permissive License v 1.0
-- as shown at https://oss.oracle.com/licenses/upl/.
-- Modified by palak: PostgreSQL + pgvector instead of Oracle 26ai.
--
-- AI Incident Copilot — schema
-- All embedding columns are 384-dim float4 (sentence-transformers/all-MiniLM-L6-v2).

CREATE EXTENSION IF NOT EXISTS vector;

-- Idempotent DROPs so re-runs are clean.
DROP TABLE IF EXISTS incident_runbooks, incidents, runbooks, services CASCADE;

-- Service catalog: pure relational, joined to incidents by service name.
CREATE TABLE services (
    service_id     int GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    service_name   varchar(120) NOT NULL UNIQUE,
    owner_team     varchar(120) NOT NULL,
    on_call_handle varchar(120) NOT NULL,
    tier           smallint     NOT NULL CHECK (tier BETWEEN 0 AND 3)
);

-- Past incidents — body + structured fields + embedding.
CREATE TABLE incidents (
    incident_id   int GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    service_name  varchar(120) NOT NULL,
    category      varchar(60)  NOT NULL,
    severity      smallint     NOT NULL CHECK (severity BETWEEN 0 AND 3),
    region        varchar(40),
    occurred_at   timestamptz  NOT NULL,
    summary       varchar(400) NOT NULL,
    body          text         NOT NULL,
    embedding     vector(384)
);

-- Operational runbooks — title + body + embedding + category mapping.
CREATE TABLE runbooks (
    runbook_id    int GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    title         varchar(200) NOT NULL,
    category      varchar(60)  NOT NULL,
    body          text         NOT NULL,
    embedding     vector(384)
);

-- Many-to-many link from incidents to runbooks (which runbook resolved which incident).
CREATE TABLE incident_runbooks (
    incident_id int NOT NULL,
    runbook_id  int NOT NULL,
    PRIMARY KEY (incident_id, runbook_id),
    FOREIGN KEY (incident_id) REFERENCES incidents(incident_id),
    FOREIGN KEY (runbook_id)  REFERENCES runbooks(runbook_id)
);

-- HNSW vector indexes — cosine because MiniLM is L2-normalised by default.
CREATE INDEX incidents_embedding_hnsw
    ON incidents USING hnsw (embedding vector_cosine_ops);

CREATE INDEX runbooks_embedding_hnsw
    ON runbooks USING hnsw (embedding vector_cosine_ops);

-- B-tree indexes for the WHERE clauses we expect to filter on alongside vector search.
CREATE INDEX incidents_service_idx  ON incidents (service_name);
CREATE INDEX incidents_category_idx ON incidents (category);
CREATE INDEX runbooks_category_idx  ON runbooks  (category);
