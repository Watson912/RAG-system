# RAG System

This is a Retrieval-Augmented Generation system that is built to ingest PDF files, chunk them into blocks of text that are then embedded and stored in a vector DB for fast retrieval. Users can upload their PDFs and ask questions about them. The system searches for the embedded text that matches the user's query the most and retrieves it to ask the LLM, instead of having the LLM read the entire PDF, which would be slow and expensive.

This RAG system is built using a combination of Inngest, FastAPI, Uvicorn, Qdrant Vector Database, Docker and OpenAI.

## Prerequisites

Before starting, you should have the following:

- Python 3.13 or newer.
- uv: a Python package manager built in Rust by Astral that is designed to be 10-100x faster than pip.
- Docker: packages an application together with all the dependencies that it needs into an isolated container to run. The environment is portable and stays the same everywhere that it goes, no matter the OS.
- Node.js: runs JavaScript outside the browser. It's needed for `npx`, which starts the Inngest server.
- OpenAI account: access to OpenAI API keys to use their embedding and LLM models.

Install the dependencies:

```
uv sync
```

Create a `.env` file in the project folder with your API key:

```
OPENAI_API_KEY=your-key-here
```

## How it works

Inngest is a workflow engine that lets people run workflows reliably. Workflows run reliably because after each successful step, the result gets saved for later retries. A failed step makes Inngest retry: Inngest runs the workflow again from the top but skips the code of the successful steps, for which `step.run` returns the saved result, until it reaches the failed step. In the code, we can see that loading-chunking and embedding-upserting are different steps. The embedding-upserting step waits for loading-chunking to finish, and if embedding-upserting fails, the result of loading-chunking has already been saved to chunks_and_src, so that code doesn't have to run again. Only embedding-upserting has to run again.

```
chunks_and_src = await ctx.step.run("loading-chunking", _load, ctx, output_type=RAGChunkAndSrc)
inngested = await ctx.step.run("embedding-upserting", _upsert, chunks_and_src, output_type=RAGUpsertResult)
```

FastAPI is used to serve the Python functions over HTTP endpoints, as it exposes the functions for Inngest to use.

Uvicorn is the server used to host FastAPI functions.

The process runs like this:

```
Uvicorn
    └─ calls FastAPI
         └─ calls the Inngest SDK handler
              └─ calls your function
```

Handlers are the functions that run when their event or request arrives, like rag_query_pdf running when a rag/query_pdf_ai event is sent.

Instead of talking directly to FastAPI, the client sends requests to Inngest. Inngest then puts them in the correct format and sends them to FastAPI to call our function, and it handles error tracing, retries and logging.

Inngest functions are actually just Python functions wrapped inside an Inngest decorator.
The first function is for loading, chunking, embedding and storing:

```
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

```

The second function is for querying the user's question:

```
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
        "Use the following context to answer the question. \n\n"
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
```

The first Inngest function workflow looks like this: loading uploaded PDFs -> chunking the text inside them -> embedding the text into vector representations -> storing the vectors inside the Qdrant Vector DB. PDFs with no extractable text, like scans without Optical Character Recognition, will return 0 chunks.

The second Inngest workflow queries the PDFs and finds an appropriate answer to the user's question. When a user asks a question, it is embedded using the same embedding model that embeds the PDF text, turning the question into a vector representation. This is used to query the vector database, which returns the text chunks most likely related to the answer, along with the sources they are from. The chunks found are then combined, and the server sends a request to OpenAI through the API, using OPENAI_API_KEY, to answer the question from that context. The answer is generated with a max length of 1024 tokens and a randomness (temperature) of 0.2, to keep the model from being too creative with its answer.

The model I'm using for this project is gpt-4o-mini.

## Qdrant

Qdrant is a vector database that runs in Docker. With Docker running, create the container from the project folder (first time only):

```
docker run -d --name qdrantRAGDb -p 6333:6333 -v "$(pwd)/qdrant_storage:/qdrant/storage" qdrant/qdrant
```

After that, you can start it with:

```
docker start qdrantRAGDb
```

The data is saved in `qdrant_storage/`, so it's still there after a restart. You can check if it's running by looking at the Docker dashboard or <http://localhost:6333/dashboard>.

## Uvicorn

Uvicorn is the server that runs FastAPI. To start it, run:

```
uv run uvicorn main:app
```

While developing, when you are changing the functions that FastAPI serves, like adding functions or updating existing ones, use this instead. It restarts the server automatically when you save a file:

```
uv run uvicorn main:app --reload
```

## Inngest

To run the Inngest server (needs Node.js):

```
npx inngest-cli@latest dev -u http://127.0.0.1:8000/api/inngest --no-discovery
```

The Inngest server connects to FastAPI, which runs on Uvicorn, so start Uvicorn first. You can open the Inngest dashboard at <http://localhost:8288>. There you can view logs and retries, and invoke functions to test them.

## Streamlit

Streamlit is a Python framework that turns data, scripts, and models into an interactive frontend UI without the need for actually writing frontend code or an API layer. It is important to know that since it is a frontend, you will need to have Qdrant, Uvicorn and Inngest running before you start it.

To run it:

```
uv run streamlit run streamlit_app.py
```

Open <http://localhost:8501>. In the sidebar, choose your PDFs and click **Add to library**. Then type a question in the box at the bottom. Answers show which files they came from.
