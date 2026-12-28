import argparse
from torch.backends import cudnn
from utils.utils import *
from solver import Solver
import time
import warnings
warnings.filterwarnings('ignore')
import sys

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class Logger(object):
    def __init__(self, filename='default.log', add_flag=True, stream=sys.stdout):
        self.terminal = stream
        self.filename = filename
        self.add_flag = add_flag

    def write(self, message):
        if self.add_flag:
            with open(self.filename, 'a+') as log:
                self.terminal.write(message)
                log.write(message)
        else:
            with open(self.filename, 'w') as log:
                self.terminal.write(message)
                log.write(message)

    def flush(self):
        pass



def find_nearest(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return int(array[idx-1])


def main(config):
    cudnn.benchmark = True
    if (not os.path.exists(config.model_save_path)):
        mkdir(config.model_save_path)
    solver = Solver(vars(config))
    if config.mode == 'train':
        # Solver.run() performs the full training loop and calls self.test() at the end
        solver.run()
    if config.mode == 'test':
        solver.test()

    return solver

if __name__ == '__main__':

    def list_type(arg):
        return [int(item) for item in arg.split(',')]

    def str2bool(arg):
        return str(arg).lower() in ('1', 'true', 'yes', 'y', 'on')

    parser = argparse.ArgumentParser()

    # Alternative
    parser.add_argument('--win_size', type=int, default=90)
    parser.add_argument('--local_size', type=list_type, default=[5])
    parser.add_argument('--global_size', type=list_type, default=[15])
    parser.add_argument('--anormly_ratio', type=float, default=0.98)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--num_epochs', type=int, default=3)
    parser.add_argument('--r', type=float, default=0.5)
    parser.add_argument('--d_model', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42, help='random seed')


    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--use_gpu', type=str2bool, default=False, help='use gpu (CPU-only by default)')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=True)
    parser.add_argument('--devices', type=str, default='0,1,2,3',help='device ids of multile gpus')
    parser.add_argument('--loss_fuc', type=str, default='MSE')
    parser.add_argument('--index', type=int, default=137)
    parser.add_argument('--input_c', type=int, default=1)
    parser.add_argument('--output_c', type=int, default=1)
    parser.add_argument('--dataset', type=str, default='dataset')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'test'])
    parser.add_argument('--data_path', type=str, default='dataset')
    parser.add_argument('--model_save_path', type=str, default='checkpoints')
    # ---- Sparse Graph Correlation (idea #1) ----
    parser.add_argument('--use_graph', type=str2bool, default=True,
                        help='enable the sparse correlation graph branch (0 to reproduce the baseline)')
    parser.add_argument('--graph_mode', type=str, default='auto',
                        choices=['auto', 'sensor', 'temporal', 'off'],
                        help="auto: sensor if input_c>1 else temporal; off: no graph")
    parser.add_argument('--graph_threshold', type=float, default=0.5,
                        help='|Pearson r| / |autocorrelation| below this value is removed (sparsity)')
    parser.add_argument('--graph_gate', type=float, default=1.0,
                        help='initial value of the learnable gate of the graph residual')
    parser.add_argument('--graph_abs', type=int, default=1, choices=[0, 1],
                        help='1: use |correlation| as edge weight (negative edges become positive)')
    parser.add_argument('--graph_self_loops', type=int, default=1, choices=[0, 1],
                        help='1: add the identity matrix (A <- A + I)')
    parser.add_argument('--graph_norm', type=int, default=1, choices=[0, 1],
                        help='1: symmetric normalisation D^-1/2 (A+I) D^-1/2')
    parser.add_argument('--graph_k', type=int, default=0,
                        help='Top-k sparsification: keep only top-k strongest edges per sensor (0 = use threshold)')
    # ---- Adaptive time-frequency gate (idea #2) ----
    parser.add_argument('--use_tf_gate', type=str2bool, default=False,
                        help='enable the input-dependent time/frequency gate (idea #2)')
    parser.add_argument('--tf_gate_hidden', type=list_type, default=[16, 8],
                        help='hidden layer sizes of the small adaptive gate MLP')
    parser.add_argument('--tf_gate_temp', type=float, default=1.0,
                        help='softmax temperature of the adaptive gate (>1 = softer)')
    parser.add_argument('--tf_gate_balance', type=float, default=0.0,
                        help='weight of KL(p||Uniform) regulariser that discourages gate collapse')



    config = parser.parse_args()
    set_seed(config.seed)
    args = vars(config)
    config.local_size = [int(index) for index in config.local_size]

    
    config.use_gpu = True if torch.cuda.is_available() and config.use_gpu else False
    if config.use_gpu and config.use_multi_gpu:
        config.devices = config.devices.replace(' ','')
        device_ids = config.devices.split(',')
        config.device_ids = [int(id_) for id_ in device_ids]
        config.gpu = config.device_ids[0]
    
    if (not os.path.exists(config.model_save_path)):
        mkdir(config.model_save_path)

    sys.stdout = Logger("result/"+ config.data_path +".log", sys.stdout)
    if config.mode == 'train':
        print("\n\n")
        print(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))
        print('================ Hyperparameters ===============')
        for k, v in sorted(args.items()):
            print('%s: %s' % (str(k), str(v)))
        print('====================  Train  ===================')
        
    main(config)

    
