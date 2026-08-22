# HNSW Indexing

HNSW (Hierarchical Navigable Small World) indexing is the approximate
nearest-neighbour strategy used by pgvector. It builds a multi-layer graph
where upper layers hold long-range shortcuts and the bottom layer holds every
vector. Searches descend layer by layer, greedily following the closest
neighbours until the entry point for the next layer is found.

Construction parameters matter. The parameter m controls how many neighbours
each node keeps per layer, and ef_construction controls the candidate list
size while inserting. The Privacy-Optimised RAG system fixes m=16 and
ef_construction=64, which balances recall against index size.

## Query-Time Behaviour

At query time the ef_search parameter controls how many candidates are
explored on the bottom layer. Higher ef_search improves recall at the cost of
latency. Cosine distance is the configured operator, so embeddings must stay
normalised.

## Hybrid Search

Keyword recall rides on a GIN-indexed tsvector column. Reciprocal rank fusion
merges the vector and keyword rank lists with k=60 so a chunk ranked highly by
both signals wins. The fusion runs server-side in a single round trip.
