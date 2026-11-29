"""核对「白棋反杀点」局面的 4 通道输入与 value。

目的：页面说 value≈-0.97（白方视角=白方要输），但用户认为这是白棋的反杀局面。
逐项验证：
  1. 4 个平面各自的内容与计数（ch0=该谁下那方的子, ch1=对手, ch2 恒 1, ch3=上一手）
  2. 平面语义是否与训练一致（用 make_input 的规范做法 vs 手工构造对照）
  3. 同一局面换 last_move / 不做 player 翻转 时 value 怎么变（判断是不是输入口径问题）
  4. MCTS(sim=800) 的判定与 policy 首选，看搜索是否找到白棋的杀
用法: .venv/bin/python scripts/probe_position_planes.py
"""
import importlib.util
import json
import os
import sys

import numpy as np
import torch

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POS = os.path.join(PROJ, 'web', 'positions.json')
WEIGHT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    PROJ, 'gomoku_checkpoints_v24', 'weights_it158_v24.pt')

LETTERS = 'ABCDEFGHIJKLMNO'


def coord(r, c):
    return '%s%d' % (LETTERS[c], 15 - r)


def load_mod():
    spec = importlib.util.spec_from_file_location('gv', os.path.join(PROJ, 'Gomoku-v0_pt_v24b.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def show_board(board):
    print('   ' + ' '.join(LETTERS))
    for r in range(15):
        row = ''.join('X' if board[r, c] == 1 else ('O' if board[r, c] == -1 else '·')
                      for c in range(15))
        print('%2d ' % (15 - r) + ' '.join(row))


def main():
    positions = json.load(open(POS))
    pos = next(p for p in positions if '白棋反杀点' in (p.get('name') or ''))
    stones = pos['stones']
    board = np.zeros((15, 15), dtype=np.int8)
    for s in stones:
        board[s['r'], s['c']] = s['v']
    nb, nw = int((board == 1).sum()), int((board == -1).sum())
    player = 1 if nb == nw else -1
    last = stones[-1]
    last_move = (last['r'], last['c'])

    print('=== 局面 ===')
    print('黑 %d / 白 %d → 轮到 %s 下（player=%+d）' % (nb, nw, '黑' if player == 1 else '白', player))
    print('最后一手: %s (%s)  %s' % (coord(*last_move), last_move, '黑' if last['v'] == 1 else '白'))
    print('答案点:', [coord(a['r'], a['c']) for a in pos.get('answer', [])])
    show_board(board)

    mod = load_mod()
    sd = torch.load(WEIGHT, map_location='cpu')
    sd = sd.get('state_dict', sd) if isinstance(sd, dict) else sd
    net = mod.AlphaZeroNet()
    net.load_state_dict(sd)
    net.eval()
    print('\n权重: %s' % os.path.basename(WEIGHT))

    canonical = (player * board).astype(np.float32)

    def run(inp, tag):
        x = torch.from_numpy(np.asarray(inp, dtype=np.float32)).unsqueeze(0)
        with torch.no_grad():
            pr, v = net(x)
        pr = pr.squeeze(0).numpy()
        top = np.argsort(-pr)[:8]
        tops = ['%s(%.3f)' % (coord(int(i // 15), int(i % 15)), pr[i]) for i in top]
        print('\n[%s] value=%+.4f   —— 从「%s」视角' % (tag, float(v),
              {1: '黑', -1: '白'}.get(player, '?')))
        print('   policy top8: ' + ' '.join(tops))
        return float(v), pr

    print('\n===== 4 通道逐项核对（标准做法：make_input(canonical, last_move, player)）=====')
    inp = np.asarray(mod.make_input(canonical, last_move=last_move, player=player), dtype=np.float32)
    print('shape=%s  dtype=%s' % (inp.shape, inp.dtype))
    for ch in range(inp.shape[0]):
        nz = int((inp[ch] > 0).sum())
        uniq = np.unique(inp[ch])
        desc = {0: 'ch0 = 该谁下那方的子（应为白 %d 子）' % nw,
                1: 'ch1 = 对手的子（应为黑 %d 子）' % nb,
                2: 'ch2 = 恒定 1（v24 起）',
                3: 'ch3 = 上一手位置（应只有 1 个 1）'}.get(ch, 'ch%d' % ch)
        print('  ch%d 非零=%3d  取值=%s   %s' % (ch, nz, uniq[:4], desc))
    v_std, pr_std = run(inp, '标准输入')

    print('\n===== 反例对照（判断 value 是不是输入口径造成的）=====')
    # A. 不做 player 翻转（ch0=黑子）—— 常见错误口径
    inpA = np.asarray(mod.make_input(board.astype(np.float32), last_move=last_move, player=1),
                      dtype=np.float32)
    vA, _ = run(inpA, '不翻转：ch0=黑子, player=+1')
    # B. plane3 = 0（漏传 last_move）
    inpB = np.asarray(mod.make_input(canonical, last_move=None, player=player), dtype=np.float32)
    vB, _ = run(inpB, '标准但 last_move=None（plane3 全 0）')
    # C. plane3 用错（指向第一手）
    inpC = np.asarray(mod.make_input(canonical, last_move=(stones[0]['r'], stones[0]['c']),
                                     player=player), dtype=np.float32)
    vC, _ = run(inpC, 'plane3=第一手 %s' % coord(stones[0]['r'], stones[0]['c']))

    print('\n===== 小结 =====')
    print('标准输入 value = %+.4f' % v_std)
    print('不翻转         = %+.4f  (Δ%+.4f)' % (vA, vA - v_std))
    print('plane3 全 0    = %+.4f  (Δ%+.4f)' % (vB, vB - v_std))
    print('plane3 用首手  = %+.4f  (Δ%+.4f)' % (vC, vC - v_std))

    # 答案点在 policy 里的名次
    ans = pos.get('answer') or []
    for a in ans:
        idx = a['r'] * 15 + a['c']
        rank = int((np.argsort(-pr_std) == idx).argmax()) + 1
        print('答案点 %s: policy=%.4f  排名 %d/225' % (coord(a['r'], a['c']), pr_std[idx], rank))


if __name__ == '__main__':
    main()
