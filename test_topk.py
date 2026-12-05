import numpy as np

# Test the top-k sparsification logic
print("Testing top-k sparsification logic...")
print("=" * 60)

# Create a sample correlation matrix
np.random.seed(42)
C = 5
corr = np.random.rand(C, C)
# Make it symmetric (correlation matrix should be symmetric)
corr = (corr + corr.T) / 2
# Set diagonal to 1
np.fill_diagonal(corr, 1.0)
# Make absolute
corr = np.abs(corr)

print("Original correlation matrix:")
print(corr)

# Apply top-k sparsification with k=2
k = 2
print(f"\nApplying top-k sparsification with k={k}:")

topk_indices = np.argpartition(corr, -k, axis=1)[:, -k:]
print("Top-k indices per row:", topk_indices)

sparsified = np.zeros_like(corr)
for i in range(C):
    row_vals = corr[i, topk_indices[i]]
    mask = np.isin(corr[i, :], row_vals)
    sparsified[i, :] = corr[i, :] * mask
    print(f"Row {i}: original={corr[i]}, top-k values={row_vals}, mask={mask}, sparsified={sparsified[i]}")

# Verify: each row should have at most k non-zero entries (excluding diagonal which is added later)
print("\nNon-zero counts per row (before diagonal):")
for i in range(C):
    row_nnz = int(np.count_nonzero(sparsified[i, :]))
    print(f"  Row {i}: {row_nnz} non-zeros")

# Add self-loops after sparsification (as per original code)
sparsified_with_loops = sparsified.copy()
np.fill_diagonal(sparsified_with_loops, 1.0)
print("\nMatrix with self-loops:")
print(sparsified_with_loops)

print("\n" + "=" * 60)
print("Test completed successfully!")
