import unittest
from unittest.mock import Mock, patch

from app.config import settings
from app.services.retrieval.embeddings import (
    JINA_API_URL,
    JINA_EMBEDDING_DIM,
    JINA_MODEL,
    embed_query,
    embed_texts,
)


class JinaEmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.api_key_patch = patch.object(settings, "JINA_API_KEY", "test-api-key")
        self.api_key_patch.start()
        self.addCleanup(self.api_key_patch.stop)

    @patch("app.services.retrieval.embeddings.requests.post")
    def test_ingestion_and_query_use_matching_model_with_role_specific_tasks(self, post):
        vector = [0.1] * JINA_EMBEDDING_DIM
        response = Mock()
        response.status_code = 200
        response.json.return_value = {
            "data": [{"embedding": vector, "index": 0}]
        }
        post.return_value = response

        self.assertEqual(embed_texts(["document"]), [vector])
        self.assertEqual(embed_query("question"), vector)

        self.assertEqual(post.call_count, 2)
        document_request = post.call_args_list[0]
        query_request = post.call_args_list[1]
        self.assertEqual(document_request.args[0], JINA_API_URL)
        self.assertEqual(document_request.kwargs["headers"]["Authorization"], "Bearer test-api-key")
        self.assertEqual(
            document_request.kwargs["json"],
            {
                "model": JINA_MODEL,
                "input": ["document"],
                "task": "retrieval.passage",
                "dimensions": JINA_EMBEDDING_DIM,
                "normalized": True,
            },
        )
        self.assertEqual(query_request.kwargs["json"]["model"], JINA_MODEL)
        self.assertEqual(query_request.kwargs["json"]["task"], "retrieval.query")
        self.assertEqual(query_request.kwargs["json"]["input"], ["question"])

    def test_empty_ingestion_does_not_make_an_api_request(self):
        with patch("app.services.retrieval.embeddings.requests.post") as post:
            self.assertEqual(embed_texts([]), [])
        post.assert_not_called()


if __name__ == "__main__":
    unittest.main()
