import asyncio
import logging
from fastapi import FastAPI
import inngest
import inngest.fast_api
from inngest.experimental import ai
from dotenv import load_dotenv
import uuid
import os
import datetime
import typing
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
async def rag_ingest_pdf(ctx: inngest.Context):
    # getting pdf path and load
    async def _load(ctx: inngest.Context) -> RAGChunkAndSrc:
        pdf_path = str(ctx.event.data["pdf_path"])
        source_id = str(ctx.event.data.get("source_id", pdf_path))
        chunks = await asyncio.to_thread(load_and_chunk_pdf, pdf_path)
        return RAGChunkAndSrc(chunks=chunks, source_id=source_id)

    async def _upsert(chunks_and_src: RAGChunkAndSrc) -> RAGUpsertResult:
        chunks = chunks_and_src.chunks
        source_id = chunks_and_src.source_id
        vecs = await asyncio.to_thread(embed_texts, chunks)
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}")) for i in range(len(chunks))]
        payloads = [{"source": source_id, "text":chunks[i]} for i in range(len(chunks))]
        await asyncio.to_thread(lambda: QdrantStorage().upsert(ids, vecs, payloads))
        return RAGUpsertResult(ingested=len(chunks))

    # Steps
    chunks_and_src = await ctx.step.run("loading-chunking", _load, ctx, output_type=RAGChunkAndSrc)
    inngested = await ctx.step.run("embedding-upserting", _upsert, chunks_and_src, output_type=RAGUpsertResult)
    # convert to json or python objects
    return inngested.model_dump()

@inngest_client.create_function(
    fn_id="RAG: Query PDF",
    trigger=inngest.TriggerEvent(event="rag/query_pdf_ai")
)

async def rag_query_pdf(ctx: inngest.Context):
    async def _search(question: str, top_k: int) -> RAGSearchResult:
        query_vec = embed_texts([question])[0]
        store = QdrantStorage()
        found = store.search(query_vec, top_k)
        return RAGSearchResult(contexts=found["contexts"], sources=found["source"])

    question = str(ctx.event.data["question"])
    top_k = int(str(ctx.event.data.get("top_k", 5)))

    found = await ctx.step.run("embedding-searching", _search, question, top_k, output_type=RAGSearchResult)
    context_block = "\n\n".join(f"- {c}" for c in found.contexts)
    user_content = (
        "Use the following context to answer the question.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question:\n{question}\n"
        "Answer concisely using the context above."
    )

    adapter = ai.openai.Adapter(
        auth_key=os.environ["OPENAI_API_KEY"],
        model="gpt-4o-mini"
    )

    res = await ctx.step.ai.infer(
        "llm-answers",
        adapter=adapter,
        body={
            "max_tokens": 1024,
            "temperature": 0.2,
            "messages":[
                {"role": "system", "content": "You answer questions using only the provided context."},
                {"role": "user", "content": user_content}
            ]
        }
    )

    answer = typing.cast(typing.Any, res)["choices"][0]["message"]["content"]
    return {"answer": answer, "sources": found.sources, "num_contexts": len(found.contexts)}

app = FastAPI()

# Server inngest endpoint
inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf, rag_query_pdf])
