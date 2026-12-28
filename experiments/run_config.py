"""Train one LTFAD configuration and evaluate it at one or more ratios.

The training split is traversed once; every additional ``anormly_ratio`` is
evaluated on the *same* trained model with the RNG state restored, so results
are identical to separate ``main.py`` runs with the same seed (``anormly_ratio``
only changes the percentile threshold at test time).

Example (SKAB baseline):
    python experiments/run_config.py --dataset SKAB --use_graph 0 \
        --ratios 0.3 --seed 42 --tag baseline --out result/skab_baseline.json
"""
import argparse
import io
import json
import os
import re
import sys
import time

import numpy as np
import torch

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT not in sys.path:
    sys.path.insert(0, PROJECT)
os.chdir(PROJECT)

from main import set_seed  # noqa: E402
from solver import Solver  # noqa: E402

DATASET_DEFAULTS = {
    'SKAB': dict(input_c=8, output_c=8, win_size=90, local_size=[5],
                 global_size=[13], r=0.1, num_epochs=2, batch_size=128,
                 ratio=0.3),
    'SVDB': dict(input_c=1, output_c=1, win_size=105, local_size=[20],
                 global_size=[60], r=0.3, num_epochs=3, batch_size=128,
                 ratio=0.55),
}


class Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def parse_list(s):
    return [int(x) for x in s.split(',')]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['SKAB', 'SVDB'], default='SKAB')
    p.add_argument('--ratios', type=str, default=None,
                   help='comma-separated anomaly ratios (default: dataset ratio)')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num_epochs', type=int, default=None)
    p.add_argument('--use_graph', type=int, choices=[0, 1], default=0)
    p.add_argument('--graph_threshold', type=float, default=0.5)
    p.add_argument('--graph_k', type=int, default=0)
    p.add_argument('--graph_gate', type=float, default=1.0)
    p.add_argument('--graph_mode', type=str, default='auto')
    p.add_argument('--use_tf_gate', type=int, choices=[0, 1], default=0)
    p.add_argument('--tf_gate_hidden', type=str, default='16,8')
    p.add_argument('--tf_gate_temp', type=float, default=1.0)
    p.add_argument('--tf_gate_balance', type=float, default=0.0)
    p.add_argument('--tag', type=str, default='')
    p.add_argument('--out', type=str, required=True)
    args = p.parse_args()

    d = DATASET_DEFAULTS[args.dataset]
    ratios = ([float(x) for x in args.ratios.split(',')]
              if args.ratios else [d['ratio']])
    num_epochs = args.num_epochs if args.num_epochs is not None else d['num_epochs']
    tf_hidden = parse_list(args.tf_gate_hidden)

    cfg = dict(
        win_size=d['win_size'],
        local_size=d['local_size'],
        global_size=d['global_size'],
        anormly_ratio=ratios[0],
        batch_size=d['batch_size'],
        num_epochs=num_epochs,
        r=d['r'],
        d_model=128,
        lr=1e-4,
        use_gpu=False,
        gpu=0,
        use_multi_gpu=True,
        devices='0,1,2,3',
        loss_fuc='MSE',
        index=137,
        input_c=d['input_c'],
        output_c=d['output_c'],
        dataset=args.dataset,
        mode='train',
        data_path=args.dataset,
        model_save_path='checkpoints',
        use_graph=bool(args.use_graph),
        graph_mode=args.graph_mode,
        graph_threshold=args.graph_threshold,
        graph_gate=args.graph_gate,
        graph_abs=1,
        graph_self_loops=1,
        graph_norm=1,
        graph_k=args.graph_k,
        use_tf_gate=bool(args.use_tf_gate),
        tf_gate_hidden=tf_hidden,
        tf_gate_temp=args.tf_gate_temp,
        tf_gate_balance=args.tf_gate_balance,
        seed=args.seed,
    )

    torch.set_num_threads(12)
    t_start = time.time()
    set_seed(args.seed)

    captured_log = io.StringIO()
    real_stdout = sys.stdout
    sys.stdout = Tee(real_stdout, captured_log)
    try:
        solver = Solver(cfg)

        graph_info = None
        if solver.adj is not None:
            A = solver.adj['0'].detach().cpu().numpy()
            graph_info = dict(
                mode=solver.graph_mode,
                shape=list(A.shape),
                nonzeros=int(np.count_nonzero(A)),
                density=float(np.count_nonzero(A) / A.size),
                row_sum_min=float(A.sum(axis=1).min()),
                row_sum_max=float(A.sum(axis=1).max()),
            )

        state = {}
        first = {}
        original_test = solver.test

        def wrapped_test():
            state['torch'] = torch.get_rng_state()
            state['numpy'] = np.random.get_state()
            chunk = io.StringIO()
            sys.stdout = Tee(real_stdout, captured_log, chunk)
            try:
                result = original_test()
            finally:
                sys.stdout = Tee(real_stdout, captured_log)
            first['value'] = result
            first['log'] = chunk.getvalue()
            return result

        solver.test = wrapped_test
        solver.run()
        t_train = time.time() - t_start

        def gate_means(log_text):
            m = re.search(r'TF gate mean: time=([0-9.]+), freq=([0-9.]+)', log_text)
            return (float(m.group(1)), float(m.group(2))) if m else (None, None)

        def graph_gate_eff(log_text):
            m = re.search(r'Learned graph gate \(sigmoid\): ([0-9.]+)', log_text)
            return float(m.group(1)) if m else None

        rows = []
        gate_t, gate_f = gate_means(first.get('log', ''))
        acc, prec, rec, f1 = first['value']
        rows.append(dict(ratio=ratios[0], accuracy=float(acc), precision=float(prec),
                         recall=float(rec), f1=float(f1),
                         gate_time_mean=gate_t, gate_freq_mean=gate_f,
                         graph_gate_sigmoid=graph_gate_eff(first.get('log', ''))))

        for ratio in ratios[1:]:
            torch.set_rng_state(state['torch'])
            np.random.set_state(state['numpy'])
            solver.anormly_ratio = ratio
            chunk = io.StringIO()
            sys.stdout = Tee(real_stdout, captured_log, chunk)
            try:
                acc, prec, rec, f1 = original_test()
            finally:
                sys.stdout = Tee(real_stdout, captured_log)
            gate_t, gate_f = gate_means(chunk.getvalue())
            rows.append(dict(ratio=ratio, accuracy=float(acc), precision=float(prec),
                             recall=float(rec), f1=float(f1),
                             gate_time_mean=gate_t, gate_freq_mean=gate_f,
                             graph_gate_sigmoid=graph_gate_eff(chunk.getvalue())))
    finally:
        sys.stdout = real_stdout

    params = re.search(r'Parameters: total=(\d+)\s+graph=(\d+)\s+tf_gate=(\d+)\s+base=(\d+)',
                       captured_log.getvalue())
    payload = dict(
        args=vars(args),
        ratios=ratios,
        config=cfg,
        seed=args.seed,
        graph=graph_info,
        parameters=(dict(total=int(params.group(1)), graph=int(params.group(2)),
                         tf_gate=int(params.group(3)), base=int(params.group(4)))
                    if params else None),
        train_seconds=round(t_train, 1),
        total_seconds=round(time.time() - t_start, 1),
        rows=rows,
    )
    out_path = args.out if os.path.isabs(args.out) else os.path.join(PROJECT, args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    print('WROTE', out_path)
    for r in rows:
        print('ratio=%(ratio)s acc=%(accuracy).4f prec=%(precision).4f rec=%(recall).4f f1=%(f1).4f '
              'gate_time=%(gate_time_mean)s gate_freq=%(gate_freq_mean)s' % r)


if __name__ == '__main__':
    main()
