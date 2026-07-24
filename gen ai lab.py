# Install (run once)


import gensim.downloader as api

# Load pre-trained model
model = api.load("word2vec-google-news-300")

# 1. Explore word vectors (similarity)
print("Similarity (cat, dog):", model.similarity("cat", "dog"))

# 2. Explore similar words
print("\nWords similar to 'happy':")
for w, s in model.most_similar("happy", topn=5):
    print(w, round(s, 4))

# 3. Word relationships (vector arithmetic)
def word_relation(a, b, c):
    print(f"\n{a} - {b} + {c}:")
    for w, s in model.most_similar(positive=[a, c], negative=[b], topn=5):
        print(w, round(s, 4))

# Examples
word_relation("king", "man", "woman")
word_relation("paris", "france", "germany")