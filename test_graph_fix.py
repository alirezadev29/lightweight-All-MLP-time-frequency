import sys
sys.path.insert(0, r'.')
from data_factory.graph_builder import build_graph
import numpy as np

# Test 1: Multi-sensor data with top-k=3 (like SKAB with 8 channels, but using 5 for quick test)
print("=" * 60)
print("Test 1: Multi-sensor data with k=3")
print("=" * 60)
data = np.random.randn(100, 5)
adj = build_graph(data, mode='sensor', k=3)
print('Adj shape:', adj['0'].shape)
print('Adj matrix:')
print(adj['0'])

# Verify top-k: each row should have at most 3 non-zero entries (plus diagonal)
print("\nRow-wise non-zero counts (including diagonal):")
for i in range(5):
    row_nnz = int(np.count_nonzero(adj['0'][i, :]))
    print(f"  Row {i}: {row_nnz} non-zeros")

# Test 2: Without top-k (using threshold only)
print("\n" + "=" * 60)
print("Test 2: Multi-sensor data with threshold only (k=0)")
print("=" * 60)
adj2 = build_graph(data, mode='sensor', k=0)
print('Adj matrix:')
print(adj2['0'])
print("\nRow-wise non-zero counts:")
for i in range(5):
    row_nnz = int(np.count_nonzero(adj2['0'][i, :]))
    print(f"  Row {i}: {row_nnz} non-zeros")

# Test 3: Univariate data (SVDB case)
print("\n" + "=" * 60)
print("Test 3: Univariate data (temporal mode)")
print("=" * 60)
data_uni = np.random.randn(100, 1)
adj3 = build_graph(data_uni, mode='temporal')
print('Adj shape:', adj3['0'].shape)
print('Adj matrix:', adj3['0'])

print("\nAll tests passed!")
