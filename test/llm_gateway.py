from app.gateway.llm_gateway import gateway

prompt = "Explain what a vector database is."

# First request
response_1 = gateway.invoke(prompt, cacheable=True)

# Second request
response_2 = gateway.invoke(prompt, cacheable=True)

print("First response:", response_1.content)
print("Second response:", response_2.content)

assert response_1.content == response_2.content