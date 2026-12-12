from langchain_ollama import ChatOllama, OllamaEmbeddings
from qdrant_client import QdrantClient

llm = ChatOllama(model="qwen2.5:7b")
print("LLM:", llm.invoke("Say hello in 5 words").content)

emb = OllamaEmbeddings(model="nomic-embed-text")
print("Embedding size:", len(emb.embed_query("sofa")))

print("Qdrant collections:", QdrantClient(url="http://localhost:6333").get_collections())