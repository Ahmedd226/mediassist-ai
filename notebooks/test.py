from sentence_transformers import SentenceTransformer

# Load BGE-small
model = SentenceTransformer("BAAI/bge-small-en-v1.5")

# Test with a clinical sentence
test_sentence = "Patient presents with bilateral pneumonia and elevated troponin levels."

embedding = model.encode(test_sentence)

print(f"Model loaded successfully")
print(f"Embedding dimensions: {embedding.shape}")
print(f"First 5 values: {embedding[:5]}")