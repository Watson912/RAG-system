import logging
from fastapi import FastAPI
import inngest
import inngest.fast_api
from inngest.experimental import ai
from dotenv import load_dotenv
import uuid
import os
import datetime
from data_loader import load_and_chunk_pdf, embed_texts
from vector_db import QdrantStorage
from custom_types import *

load_dotenv()

inngest_client = inngest.Inngest(
    app_id="rag_app",
    logger=logging.getLogger("uvicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer(),
)


@inngest_client.create_function(
    fn_id="RAG: Inngest PDF", trigger=inngest.TriggerEvent(event="rag/ingest_pdf")
)
def rag_ingest_pdf(ctx: inngest.ContextSync):
    # getting pdf path and load
    def _load(ctx: inngest.ContextSync) -> RAGChunkAndSrc:
        pdf_path = str(ctx.event.data["pdf_path"])
        source_id = str(ctx.event.data.get("source_id", pdf_path))
        chunks = load_and_chunk_pdf(pdf_path)
        return RAGChunkAndSrc(chunks=chunks, source_id=source_id)

    def _upsert(chunks_and_src: RAGChunkAndSrc) -> RAGUpsertResult:
        chunks = chunks_and_src.chunks
        source_id = chunks_and_src.source_id
        vecs = embed_texts(chunks)
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}")) for i in range(len(chunks))]
        payloads = [{"source": source_id, "text":chunks[i]} for i in range(len(chunks))]
        QdrantStorage().upsert(ids, vecs, payloads)
        return RAGUpsertResult(ingested=len(chunks))
    
    # Steps
    chunks_and_src = ctx.step.run("loading-chunking", lambda:_load(ctx), output_type=RAGChunkAndSrc)
    inngested = ctx.step.run("embedding-upserting", lambda:_upsert(chunks_and_src), output_type=RAGUpsertResult)
    # convert to json or python objects
    return inngested.model_dump()


app = FastAPI()

# Server inngest endpoint
inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf])
