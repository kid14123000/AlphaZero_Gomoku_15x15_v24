"""「白棋反杀点」局面的多权重 value 扫描 + MCTS 搜索对照。

目的：value 头说白方 -0.97（要输），而 policy 头把杀招手 I13 排第 1。
本脚本回答三个问题：
  1. 这个负 value 是不是个别权重的问题（扫 it150~最新）
  2. MCTS(sim=800) 搜索是否纠正了 value（找到白胜）
  3. value 与「policy 首选手之后的 value」是否自相矛盾

用法: .venv/bin/python scripts/probe_position_value_mcts.py [sims]
"""
import glob
import importlib.util
import json
import os
import re
import sys

import numpy as np
import torch

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POS = os.path.join(PROJ, 'web', 'positions.json')
ROOTS = [os.path.expanduser('~/v24d_m4/gomoku_checkpoints_v24'),
         os.path.join(PROJ, 'gomoku_checkpoints_v24')]
SIMS = int(sys.argv[1]) if len(sys.argv) > 1 else 800
LETTERS = 'ABCDEFGHIJKLMNO'


def coord(r, c):
    return '%s%d' % (LETTERS[c], 15 - r)


def load_mod():
    spec = importlib.util.spec_from_file_location('gv', os.path.join(PROJ, 'Gomoku-v0_pt_v24b.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def all_weights():
    seen = {}
    for root in ROOTS:
        for f in glob.glob(os.path.join(root, 'weights_it*_v24.pt')):
            n = int(re.search(r'it(\d+)_', os.path.basename(f)).group(1))
            seen.setdefault(n, f)      # 先出现的（本地训练目录）优先
    return sorted(seen.items())


def main():
    pos = next(p for p in json.load(open(POS)) if '白棋反杀点' in (p.get('name') or ''))
    stones = pos['stones']
    board = np.zeros((15, 15), dtype=np.int8)
    for s in stones:
        board[s['r'], s['c']] = s['v']
    player = -1                      # 白下（黑 15 : 白 14）
    lm = (stones[-1]['r'], stones[-1]['c'])
    mod = load_mod()
    canonical = (player * board).astype(np.float32)
    inp = torch.from_numpy(np.asarray(mod.make_input(canonical, last_move=lm, player=player),
                                      dtype=np.float32)).unsqueeze(0)

    ws = all_weights()
    ws = [(n, p) for n, p in ws if n >= 145] or ws[-12:]
    print('=== value 扫描（白方视角；负=白方要输）%d 个权重 ===' % len(ws))
    print('%-6s %-10s %-10s' % ('代', 'value', 'policy#1'))
    vals = []
    for n, path in ws:
        sd = torch.load(path, map_location='cpu')
        sd = sd.get('state_dict', sd) if isinstance(sd, dict) else sd
        net = mod.AlphaZeroNet()
        net.load_state_dict(sd)
        net.eval()
        with torch.no_grad():
            pr, v = net(inp)
        pr = pr.squeeze(0).numpy()
        best = int(np.argmax(pr))
        vals.append(float(v))
        print('it%-4d %+9.4f  %s' % (n, float(v), coord(best // 15, best % 15)))
    if vals:
        print('均值 %+.4f | 最小 %+.4f | 最大 %+.4f | 负值占比 %d/%d'
              % (np.mean(vals), min(vals), max(vals), sum(1 for x in vals if x < 0), len(vals)))

    # ── MCTS 对照（最新权重）──
    newest = ws[-1][1]
    print('\n=== MCTS sim=%d（%s）===' % (SIMS, os.path.basename(newest)))
    import gym
    sd = torch.load(newest, map_location='cpu')
    sd = sd.get('state_dict', sd) if isinstance(sd, dict) else sd
    net = mod.AlphaZeroNet()
    net.load_state_dict(sd)
    net.eval()

    class _Net:
        """把 net 塞进 agent 期望的接口（policy_value_fn）"""
        def __init__(self, m, n):
            self.m, self.n = m, n

        def policy_value_fn(self, env):
            cur = env.current_player
            b = env.board.astype(np.float32)
            last = env.last_move if hasattr(env, 'last_move') else None
            x = np.asarray(self.m.make_input((cur * b).astype(np.float32),
                                             last_move=last, player=cur), dtype=np.float32)
            with torch.no_grad():
                pr, v = self.n(torch.from_numpy(x).unsqueeze(0))
            pr = pr.squeeze(0).numpy()
            locs = list(zip(*np.where(env.availables)))
            return list(zip(locs, pr)), float(v)

    env = gym.make('Gomuku-v0')
    env.reset()
    for s in stones:
        env.step((s['r'], s['c']))
    agent = mod.AlphaZeroAgent(env=env, kwargs={}, sim_count=SIMS, batches=1, batch_size=8)
    agent.net = net
    try:
        move, acts, probs, max_v = agent.mcts.get_move(
            lambda e: _Net(mod, net).policy_value_fn(e), env, is_selfplay=False, dirichlet=False)
    except TypeError:
        move, acts, probs, max_v = agent.mcts.get_move(
            lambda e: _Net(mod, net).policy_value_fn(e), env, is_selfplay=False)
    print('MCTS 首选: %s  搜索根价值=%+.4f' % (coord(*move) if move else '—', float(max_v)))
    if probs is not None and acts:
        order = np.argsort(-np.asarray(probs))[:8]
        print('  访问分布 top8: ' + ' '.join(
            '%s(%.2f)' % (coord(*acts[i]), probs[i]) for i in order))


if __name__ == '__main__':
    main()
