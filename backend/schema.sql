-- Groundwork schema.
--
-- Postgres does three jobs here: dense vector search (pgvector), lexical search
-- (native full-text), and LangGraph checkpoint storage (tables created at
-- runtime by AsyncPostgresSaver.setup(), not declared here).
--
-- Idempotent: `make migrate` re-runs this file against an existing database and
-- brings it up to date without touching the indexed data.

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
    -- The same trail flattened ("Persistence > Checkpointers > ..."), written by
    -- the ingester. It exists only to feed `tsv`: a generated column needs an
    -- immutable expression, and array_to_string() is merely stable.
    heading_text TEXT        NOT NULL DEFAULT '',
    -- Slug of the deepest heading, so a citation can deep-link to the section.
    anchor       TEXT,
    token_count  INT         NOT NULL,
    content_hash TEXT        NOT NULL,
    dense_embedding vector(768),
    -- Headings weigh 'A', body 'B': a chunk *titled* AsyncPostgresSaver outranks
    -- one that mentions it in passing, mirroring the heading trail the dense arm
    -- embeds.
    tsv          tsvector GENERATED ALWAYS AS (
                     setweight(to_tsvector('english', heading_text), 'A')
                     || setweight(to_tsvector('english', content), 'B')
                 ) STORED,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (document_id, chunk_index)
);

-- Upgrade a pre-weighting database (tsv over `content` only). Dropping the
-- generated column drops its GIN index too; both are recreated below.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_name = 'chunks' AND column_name = 'heading_text'
    ) THEN
        ALTER TABLE chunks ADD COLUMN heading_text TEXT NOT NULL DEFAULT '';
        UPDATE chunks SET heading_text = array_to_string(heading_path, ' > ');
        ALTER TABLE chunks DROP COLUMN tsv;
        ALTER TABLE chunks ADD COLUMN tsv tsvector GENERATED ALWAYS AS (
            setweight(to_tsvector('english', heading_text), 'A')
            || setweight(to_tsvector('english', content), 'B')
        ) STORED;
    END IF;
END
$$;

-- Dense arm. HNSW over cosine distance.
CREATE INDEX IF NOT EXISTS chunks_dense_idx
    ON chunks USING hnsw (dense_embedding vector_cosine_ops);

-- Lexical arm. This is what catches exact identifiers (`AsyncPostgresSaver`,
-- `interrupt_before`) that dense embeddings reliably blur away.
CREATE INDEX IF NOT EXISTS chunks_tsv_idx
    ON chunks USING gin (tsv);

CREATE INDEX IF NOT EXISTS chunks_document_id_idx ON chunks (document_id);
