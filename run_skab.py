import sys
import os

# Add the project directory to the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Set up arguments
import argparse
from utils.utils import *
from solver import Solver
import time
import warnings
warnings.filterwarnings('ignore')

def str2bool(arg):
    return str(arg).lower() in ('1', 'true', 'yes', 'y', 'on')

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default='dataset')
parser.add_argument('--data_path', type=str, default='dataset')
parser.add_argument('--use_graph', type=str2bool, default=True, help='enable the sparse correlation graph branch')
parser.add_argument('--graph_k', type=int, default=0, help='Top-k sparsification')
parser.add_argument('--use_gpu', type=str2bool, default=False, help='use gpu (CPU-only by default)')

args = parser.parse_args([
    '--dataset', 'SKAB',
    '--data_path', 'SKAB',
    '--use_graph', 'True',
    '--graph_k', '3',
    '--use_gpu', 'False'
])

# Override use_gpu to force CPU
args.use_gpu = False

# Set seed
import torch
import numpy as np
from torch.backends import cudnn
set_seed = lambda: torch.manual_seed(42) or torch.cuda.manual_seed(42) or torch.cuda.manual_seed_all(42) or np.random.seed(42) or torch.backends.cudnn.deterministic.__setattr__('True') or torch.backends.cudnn.benchmark.__setattr__('False')
set_seed()

# Configure
cudnn.benchmark = True
if not os.path.exists('checkpoints'):
    os.makedirs('checkpoints')

# Force CPU
if torch.cuda.is_available() and args.use_gpu:
    print("GPU available but use_gpu=False, forcing CPU")
    args.use_gpu = False

if not torch.cuda.is_available():
    args.use_gpu = False
    print("No GPU available, using CPU")

# Modify config - simulate the main function's config handling
config = args
config.use_gpu = True if torch.cuda.is_available() and config.use_gpu else False

# Run main
from main import main as main_func
solver = main_func(config)

# Get results from solver
print("Training complete")
print("Checking for metrics...")

# Try to get F1 score from solver
if hasattr(solver, 'history') and solver.history:
    print("History keys:", list(solver.history.keys()))
    
if hasattr(solver, 'test_results'):
    print("Test results:", solver.test_results)