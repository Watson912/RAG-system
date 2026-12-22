from numpy import load
from openai import OpenAI
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from dotenv import load_dotenv
import openai

load_dotenv()

client = OpenAI()
EMBED_MODEL = "text-embedding-3-large"
EMBED_DIM = 3072

# for letter not words
splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)


def load_and_chunk_pdf(path: str):
    docs = PDFReader().load_data(file=path)
    texts = [d.text for d in docs if getattr(d, "text", None)]
    chunks = []
    for t in texts:
        chunks.extend(splitter.split_text(t))

    return chunks


def embed_texts(texts: list[str]) -> list[list[float]]:
    embeddings = []
    # OpenAI allows at most 300,000 tokens per request; 100 chunks of 1000 stays under it
    for i in range(0, len(texts), 100):
        response = client.embeddings.create(
            model=EMBED_MODEL,
            input=texts[i : i + 100],
        )
        embeddings.extend(item.embedding for item in response.data)
    return embeddings
