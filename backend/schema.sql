-- Groundwork schema.
--
-- Postgres does three jobs here: dense vector search (pgvector), lexical search
-- (native full-text), and LangGraph checkpoint storage (tables created at
-- runtime by AsyncPostgresSaver.setup(), not declared here).

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id           BIGSERIAL PRIMARY KEY,
    url          TEXT        NOT NULL UNIQUE,
    title        TEXT        NOT NULL,
    content_hash TEXT        NOT NULL,
    fetched_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id           BIGSERIAL PRIMARY KEY,
    document_id  BIGINT      NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    chunk_index  INT         NOT NULL,
    content      TEXT        NOT NULL,
    -- Ordered H1..Hn trail, e.g. {"Persistence","Checkpointers","AsyncPostgresSaver"}.
    -- Prepended to the embedded text so a chunk carries its own context.
    heading_path TEXT[]      NOT NULL DEFAULT '{}',
    -- Slug of the deepest heading, so a citation can deep-link to the section.
    anchor       TEXT,
    token_count  INT         NOT NULL,
    content_hash TEXT        NOT NULL,
    dense_embedding vector(768),
    tsv          tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (document_id, chunk_index)
);

-- Dense arm. HNSW over cosine distance.
CREATE INDEX IF NOT EXISTS chunks_dense_idx
    ON chunks USING hnsw (dense_embedding vector_cosine_ops);

-- Lexical arm. This is what catches exact identifiers (`AsyncPostgresSaver`,
-- `interrupt_before`) that dense embeddings reliably blur away.
CREATE INDEX IF NOT EXISTS chunks_tsv_idx
    ON chunks USING gin (tsv);

CREATE INDEX IF NOT EXISTS chunks_document_id_idx ON chunks (document_id);
