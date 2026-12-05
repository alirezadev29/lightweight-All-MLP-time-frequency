import sys
sys.path.insert(0, r'C:\Users\Jaberi\Desktop\lightweight All-MLP time–frequency')
from solver import Solver
import argparse
import os

# Minimal config for SVDB with graph
config_text = '''
use_graph=True
dataset=SVDB
data_path=SVDB
input_c=1
output_c=1
win_size=105
local_size=[20]
global_size=[60]
anormly_ratio=0.5
r=0.3
num_epochs=3
batch_size=128
lr=0.0001
d_model=128
use_gpu=False
loss_fuc=MSE
index=137
mode=train
model_save_path=checkpoints
graph_mode=auto
graph_threshold=0.5
graph_gate=1.0
graph_abs=1
graph_self_loops=1
graph_norm=1
'''
# Parse args
exec("config = argparse.Namespace()\nfor line in '''{}'''.split('\\n'):\n    if '=' in line:\n        k, v = line.split('=', 1)\n        setattr(config, k.strip(), eval(v.strip()))\n".format(config_text))
config.local_size = [int(x) for x in config.local_size]

print("Config parsed:", config.use_graph, config.dataset, config.data_path)

# Create solver
solver = Solver(vars(config))
print("Solver created, adj shape:", {k: v.shape for k, v in solver.adj.items()} if solver.adj else "None")
print("Graph mode:", solver.graph_mode)
print("Done!")
''')