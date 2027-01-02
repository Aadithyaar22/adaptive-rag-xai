import unittest
from unittest.mock import patch

from retrieval.router import QueryRouter


class QueryRouterRankingTests(unittest.TestCase):
    def setUp(self):
        bm25 = patch("retrieval.router.BM25Retriever")
        dense = patch("retrieval.router.DenseRetriever")
        self.bm25 = bm25.start().return_value
        self.dense = dense.start().return_value
        self.addCleanup(bm25.stop)
        self.addCleanup(dense.stop)
        self.router = QueryRouter()

    def test_shared_chunk_combines_scores_and_moves_up(self):
        self.dense.retrieve.return_value = [
            {"chunk_id": "dense-only", "score": 1.0, "retriever": "dense"},
            {"chunk_id": "shared", "score": 0.8, "retriever": "dense"},
            {"chunk_id": "dense-floor", "score": 0.0, "retriever": "dense"},
        ]
        self.bm25.retrieve.return_value = [
            {"chunk_id": "shared", "score": 10.0, "retriever": "bm25"},
            {"chunk_id": "keyword-only", "score": 5.0, "retriever": "bm25"},
            {"chunk_id": "keyword-floor", "score": 0.0, "retriever": "bm25"},
        ]

        output = self.router.retrieve("compare dense and keyword retrieval", top_k=6)

        self.assertEqual(
            [(chunk["chunk_id"], chunk["score"]) for chunk in output["results"]],
            [
                ("shared", 0.86),
                ("dense-only", 0.7),
                ("keyword-only", 0.15),
                ("dense-floor", 0.0),
                ("keyword-floor", 0.0),
            ],
        )
        self.assertEqual(output["results"][0]["retriever"], "dense")
        self.assertEqual(output["results"][0]["score_normalized"], 0.8)
        self.dense.retrieve.assert_called_once_with(output["query"], top_k=6)
        self.bm25.retrieve.assert_called_once_with(output["query"], top_k=3)

    def test_duplicates_in_one_retriever_do_not_add_weight(self):
        self.dense.retrieve.return_value = [
            {"chunk_id": "shared", "score": 0.9},
            {"chunk_id": "shared", "score": 0.9},
        ]
        self.bm25.retrieve.return_value = [
            {"chunk_id": "shared", "score": 10.0},
            {"chunk_id": "shared", "score": 10.0},
        ]

        results = self.router.retrieve("compare both retrievers", top_k=4)["results"]

        self.assertEqual([(chunk["chunk_id"], chunk["score"]) for chunk in results], [("shared", 1.0)])

    def test_hybrid_query_keeps_keyword_results_when_dense_is_empty(self):
        self.dense.retrieve.return_value = []
        self.bm25.retrieve.return_value = [{"chunk_id": "keyword-only", "score": 5.0}]

        results = self.router.retrieve("compare both retrievers", top_k=2)["results"]

        self.assertEqual(results, [{"chunk_id": "keyword-only", "score": 0.3, "score_normalized": 1.0}])

    def test_single_hybrid_result_can_come_from_keywords_alone(self):
        self.dense.retrieve.return_value = []
        keywords = [{"chunk_id": "keyword-only", "score": 5.0}]
        self.bm25.retrieve.side_effect = lambda query, top_k: keywords[:top_k]

        output = self.router.retrieve("compare both retrievers", top_k=1)

        self.assertEqual([r["chunk_id"] for r in output["results"]], ["keyword-only"])
        self.assertEqual(output["results"][0]["score"], 0.3)
        self.bm25.retrieve.assert_called_once_with(output["query"], top_k=1)

    def test_simple_query_keeps_raw_keyword_scores(self):
        keyword_results = [{"chunk_id": "keyword-only", "score": 5.0}]
        self.bm25.retrieve.return_value = keyword_results

        output = self.router.retrieve("what is RAG", top_k=2)

        self.assertEqual(output["results"], keyword_results)
        self.assertEqual(output["strategy"], "BM25 (keyword)")
        self.bm25.retrieve.assert_called_once_with("what is RAG", top_k=2)
        self.dense.retrieve.assert_not_called()
