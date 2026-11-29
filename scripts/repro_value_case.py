"""单局面 value 复现器 —— 给「另一个代理」做交叉核对的**唯一入口**。

设计原则：不依赖 web 服务、不依赖 pandas、不依赖项目里的其它脚本，
只依赖 torch + numpy + 训练脚本本身（Gomoku-v0_pt_v24b.py 里的 AlphaZeroNet / make_input）。
输出固定格式的「机读行」，两边比对时逐行比即可。

用法：
  ~/AlphaZero_Gomoku_15x15_v24/.venv/bin/python scripts/repro_value_case.py
  .../repro_value_case.py --weight <path> --stones <json> [--json]

默认：复现「题目:白棋反杀点」（web/positions.json 里第一条含该名字的局面）
      权重 it158
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys

import numpy as np
import torch

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LETTERS = 'ABCDEFGHIJKLMNO'
DEFAULT_WEIGHT = os.path.expanduser('~/v24d_m4/gomoku_checkpoints_v24/weights_it158_v24.pt')


def coord(r, c):
    return '%s%d' % (LETTERS[c], 15 - r)


def load_mod(quiet=False):
    path = os.path.join(PROJ, 'Gomoku-v0_pt_v24b.py')
    spec = importlib.util.spec_from_file_location('gv', path)
    m = importlib.util.module_from_spec(spec)
    if quiet:
        # --json 模式必须保证 stdout 只有一行 JSON：训练脚本 import 时会打印
        # 「使用设备: cpu」（logging 绑在 stdout），不压掉就会污染机读输出 ✗
        import contextlib
        import io
        import logging
        _buf = io.StringIO()
        _root = logging.getLogger()
        _old = _root.handlers[:]
        for _h in _old:
            _root.removeHandler(_h)
        with contextlib.redirect_stdout(_buf):
            spec.loader.exec_module(m)
        for _h in _old:
            _root.addHandler(_h)
    else:
        spec.loader.exec_module(m)
    return m


def load_case():
    pos_file = os.path.join(PROJ, 'web', 'positions.json')
    positions = json.load(open(pos_file))
    pos = next(p for p in positions if '白棋反杀点' in (p.get('name') or ''))
    return pos


def build_board(stones):
    board = np.zeros((15, 15), dtype=np.int8)
    for s in stones:
        board[int(s['r']), int(s['c'])] = int(s['v'])
    return board


def forward(mod, net, inp):
    x = torch.from_numpy(np.asarray(inp, dtype=np.float32)).unsqueeze(0)
    with torch.no_grad():
        pr, v = net(x)
    return pr.squeeze(0).numpy(), float(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weight', default=DEFAULT_WEIGHT)
    ap.add_argument('--stones', default=None, help='JSON 文件或内联 JSON（[{r,c,v}]，按落子顺序）')
    ap.add_argument('--json', action='store_true', help='只输出一行 JSON，便于程序比对')
    a = ap.parse_args()

    if a.stones:
        if os.path.exists(a.stones):
            stones = json.load(open(a.stones))
        else:
            stones = json.loads(a.stones)
    else:
        stones = load_case()['stones']

    board = build_board(stones)
    nb, nw = int((board == 1).sum()), int((board == -1).sum())
    player = 1 if nb == nw else -1                 # 黑先手约定
    last = stones[-1]
    last_move = (int(last['r']), int(last['c']))

    mod = load_mod(quiet=a.json)
    sd = torch.load(a.weight, map_location='cpu')
    sd = sd.get('state_dict', sd) if isinstance(sd, dict) else sd
    net = mod.AlphaZeroNet()
    net.load_state_dict(sd)
    net.eval()

    canonical = (player * board).astype(np.float32)
    inp = np.asarray(mod.make_input(canonical, last_move=last_move, player=player),
                     dtype=np.float32)
    policy, value = forward(mod, net, inp)
    best = int(np.argmax(policy))

    md5 = hashlib.md5(open(a.weight, 'rb').read()).hexdigest()

    out = {
        'weight': os.path.basename(a.weight),
        'weight_md5': md5,
        'weight_bytes': os.path.getsize(a.weight),
        'n_tensors': len(sd),
        'n_params': int(sum(t.numel() for t in sd.values())),
        'python': sys.version.split()[0],
        'torch': torch.__version__,
        'numpy': np.__version__,
        'device': 'cpu',
        'n_black': nb,
        'n_white': nw,
        'n_stones': len(stones),
        'player': player,
        'last_move': list(last_move),
        'last_move_coord': coord(*last_move),
        'plane_nonzero': [int((inp[i] > 0).sum()) for i in range(inp.shape[0])],
        'plane3_at': [int(x) for x in np.argwhere(inp[3] > 0).ravel()] or None,
        'value': round(value, 6),
        'policy_argmax_index': best,
        'policy_argmax_coord': coord(best // 15, best % 15),
        'policy_argmax_logp': round(float(policy[best]), 6),
        'policy_sum_logp': round(float(policy.sum()), 4),
    }

    # 变体对照（用于定位双方口径差异）
    variants = {}
    x2 = np.asarray(mod.make_input(board.astype(np.float32), last_move=last_move, player=1),
                    dtype=np.float32)
    variants['no_flip_canonical_is_black'] = round(forward(mod, net, x2)[1], 6)
    x3 = np.asarray(mod.make_input(canonical, last_move=None, player=player), dtype=np.float32)
    variants['plane3_all_zero'] = round(forward(mod, net, x3)[1], 6)
    x4 = np.asarray(mod.make_input(canonical, last_move=(int(stones[0]['r']), int(stones[0]['c'])),
                                   player=player), dtype=np.float32)
    variants['plane3_first_move'] = round(forward(mod, net, x4)[1], 6)
    x5 = np.asarray(mod.make_input(canonical, last_move=last_move, player=-player),
                    dtype=np.float32)
    variants['player_param_flipped'] = round(forward(mod, net, x5)[1], 6)
    out['variants'] = variants

    if a.json:
        print(json.dumps(out, ensure_ascii=False, sort_keys=True))
        return

    print('=== 局面 ===')
    print('黑 %d / 白 %d（共 %d 子）→ player=%+d（%s下）'
          % (nb, nw, len(stones), player, '黑' if player == 1 else '白'))
    print('上一手: %s (r=%d,c=%d)' % (coord(*last_move), last_move[0], last_move[1]))
    print('\n=== 权重 ===')
    print('%s  md5=%s  %d 字节  张量 %d  参数 %.2fM'
          % (out['weight'], md5, out['weight_bytes'], out['n_tensors'], out['n_params'] / 1e6))
    print('\n=== 输入平面 ===')
    names = ['ch0 该谁下那方的子', 'ch1 对手的子', 'ch2 恒 1', 'ch3 上一手']
    for i in range(inp.shape[0]):
        print('  ch%d 非零 %3d   %s' % (i, out['plane_nonzero'][i], names[i]))
    print('\n=== 输出 ===')
    print('  value = %+.6f   （当前玩家=白方视角，负=白方要输）' % value)
    print('  policy argmax = %s  index=%d  logp=%.6f'
          % (out['policy_argmax_coord'], best, policy[best]))
    print('  全盘 log 概率和 = %.4f（均匀=%.4f）' % (policy.sum(), -np.log(225) * 225))
    print('\n=== 变体对照 ===')
    for k, v in variants.items():
        print('  %-28s %+.6f' % (k, v))


if __name__ == '__main__':
    main()
