
from app.gateway.response_cache import SQLiteResponseCache

cache = SQLiteResponseCache(
    db_path="./test_cache.db",
    ttl_seconds=60,
)

prompt = "What is Retrieval-Augmented Generation?"
response = "RAG combines information retrieval with language generation."

# 1. Clear previous test data
cache.clear()

# 2. First lookup: should be a cache miss
first_lookup = cache.get(prompt)
print("First lookup:", first_lookup)

# 3. Save the response
cache.set(prompt, response)

# 4. Second lookup: should return the stored response
second_lookup = cache.get(prompt)
print("Second lookup:", second_lookup)

# 5. Verify
assert first_lookup is None
assert second_lookup == response

print("Cache test passed!")

cache.close()
