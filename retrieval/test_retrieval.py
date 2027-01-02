from retrieval.dense_retriever import DenseRetriever


if __name__ == "__main__":
    retriever = DenseRetriever()
    for query in (
        "how does RAG reduce hallucination in language models",
        "what is the role of KL divergence in RLHF",
    ):
        print(f"\nQuery: {query}")
        for hit in retriever.retrieve(query):
            print(f"{hit['score']:.4f} {hit['title'][:80]}: {hit['text'][:150]}")
