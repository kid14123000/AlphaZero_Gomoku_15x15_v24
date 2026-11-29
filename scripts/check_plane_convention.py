"""4 通道「该谁下」口径自检 —— 防止 canonical 忘了翻转。

背景：另一个代理在算 value 时漏了 `canonical = player * board`，
得到 **+0.96**（黑方视角），而正确口径是 **−0.97**（白方视角）。
两个数是**同一个判断的两个视角**（相加 ≈ 0），不是互相矛盾 ——
但符号错了，凡是把 value 当「当前方优势/白胜率」用的地方就全反了。

隐蔽之处：**只有轮到白棋下的局面才会暴露**。
轮黑时 canonical = board（翻转乘 +1 等于没变），所以 bug 在轮黑局面永远看不出来，
轮白局面才有症状 ⇒ 一半样本静默出错。

本脚本对任意局面做硬校验，PASS/FAIL 明确：

用法（喂一个 positions.json 或纯 stones 数组）：
  .venv/bin/python scripts/check_plane_convention.py                 # 用 web/positions.json 全量
  .venv/bin/python scripts/check_plane_convention.py --stones f.json
  .venv/bin/python scripts/check_plane_convention.py --weight <pt>   # 附带 value 符号一致性
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import torch

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LETTERS = 'ABCDEFGHIJKLMNO'


def coord(r, c):
    return '%s%d' % (LETTERS[c], 15 - r)


def load_mod(quiet=True):
    spec = importlib.util.spec_from_file_location('gv', os.path.join(PROJ, 'Gomoku-v0_pt_v24b.py'))
    m = importlib.util.module_from_spec(spec)
    if quiet:
        import contextlib
        import io
        import logging
        buf = io.StringIO()
        root = logging.getLogger()
        olds = root.handlers[:]
        for h in olds:
            root.removeHandler(h)
        with contextlib.redirect_stdout(buf):
            spec.loader.exec_module(m)
        for h in olds:
            root.addHandler(h)
    else:
        spec.loader.exec_module(m)
    return m


def build(stones):
    board = np.zeros((15, 15), dtype=np.int8)
    for s in stones:
        board[int(s['r']), int(s['c'])] = int(s['v'])
    return board


def check_one(mod, stones, name=''):
    """返回 (ok, 报告行列表)"""
    board = build(stones)
    nb, nw = int((board == 1).sum()), int((board == -1).sum())
    if nb == nw:
        player = 1
    elif nb == nw + 1:
        player = -1
    else:
        return False, ['✗ %s 子数不合黑先手约定: 黑%d 白%d' % (name, nb, nw)]

    last = stones[-1]
    lm = (int(last['r']), int(last['c']))
    canonical = (player * board).astype(np.float32)
    inp = np.asarray(mod.make_input(canonical, last_move=lm, player=player), dtype=np.float32)

    n_ch0 = int((inp[0] > 0).sum())
    n_ch1 = int((inp[1] > 0).sum())
    n_ch2 = int((inp[2] > 0).sum())
    n_ch3 = int((inp[3] > 0).sum())
    p3 = [int(x) for x in np.argwhere(inp[3] > 0).ravel()]

    want_ch0 = nw if player == -1 else nb
    want_ch1 = nb if player == -1 else nw
    lines, ok = [], True

    def chk(cond, msg):
        nonlocal ok
        lines.append(('  ✓ ' if cond else '  ✗ ') + msg)
        if not cond:
            ok = False

    lines.append('%s  黑%d 白%d → player=%+d（%s下），上一手 %s'
                 % (name, nb, nw, player, '黑' if player == 1 else '白', coord(*lm)))
    chk(n_ch0 == want_ch0, 'ch0 非零 %d，应为「该谁下那方」的 %d 子' % (n_ch0, want_ch0))
    chk(n_ch1 == want_ch1, 'ch1 非零 %d，应为「对手」的 %d 子' % (n_ch1, want_ch1))
    chk(n_ch2 == 225, 'ch2 非零 %d，v24 起应恒为 225（全 1）' % n_ch2)
    chk(n_ch3 == 1 and p3 == [lm[0], lm[1]],
        'ch3 应只有 1 个点且等于上一手 (r%d,c%d)，实测 %d 个 %s' % (lm[0], lm[1], n_ch3, p3))
    if n_ch0 != want_ch0 and n_ch0 == want_ch1:
        lines.append('  ⚠ 症状指向「canonical 没乘 player」：ch0 装的是对手的子')
    return ok, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stones', default=None, help='stones JSON（数组，或含 stones 字段的对象）')
    ap.add_argument('--weight', default=None, help='附带 value 符号检查（可选）')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()

    mod = load_mod()

    net = None
    if a.weight:
        sd = torch.load(a.weight, map_location='cpu')
        sd = sd.get('state_dict', sd) if isinstance(sd, dict) else sd
        net = mod.AlphaZeroNet()
        net.load_state_dict(sd)
        net.eval()

    cases = []
    if a.stones:
        d = json.load(open(a.stones)) if os.path.exists(a.stones) else json.loads(a.stones)
        if isinstance(d, dict) and 'stones' in d:
            cases = [(d.get('name') or 'stones', d['stones'])]
        elif isinstance(d, dict) and 'positions' in d:
            cases = [(p.get('name') or str(i), p['stones']) for i, p in enumerate(d['positions'])]
        else:
            cases = [('stones', d)]
    else:
        for i, p in enumerate(json.load(open(os.path.join(PROJ, 'web', 'positions.json')))):
            cases.append(('%02d %s' % (i, (p.get('name') or '')[:22]), p['stones']))
    if a.limit:
        cases = cases[:a.limit]

    npass = nfail = 0
    fails = []
    for name, stones in cases:
        if not stones:
            continue
        ok, lines = check_one(mod, stones, name)
        if ok:
            npass += 1
            print(lines[0] + '\n' + '\n'.join(lines[1:]))
        else:
            nfail += 1
            fails.append((name, lines))
            print(lines[0] + '\n' + '\n'.join(lines[1:]))
        if net is not None:
            board = build(stones)
            nb, nw = int((board == 1).sum()), int((board == -1).sum())
            player = 1 if nb == nw else -1
            lm = (int(stones[-1]['r']), int(stones[-1]['c']))
            canon = (player * board).astype(np.float32)
            with torch.no_grad():
                x = torch.from_numpy(np.asarray(
                    mod.make_input(canon, last_move=lm, player=player), dtype=np.float32)).unsqueeze(0)
                _, v1 = net(x)
                # 故意不翻转（多数误用的写法）
                x2 = torch.from_numpy(np.asarray(
                    mod.make_input(board.astype(np.float32), last_move=lm, player=1),
                    dtype=np.float32)).unsqueeze(0)
                _, v2 = net(x2)
            sum_ = float(v1) + float(v2)
            note = '  · value 正确口径 %+.4f / 未翻转 %+.4f / 和 %+.4f' % (
                float(v1), float(v2), sum_)
            print(note + ('' if abs(sum_) < 0.35 else '  ⚠ 两者不是同一判断的两视角（差太多）'))
            if player == -1 and float(v1) * float(v2) > 0:
                print('  ⚠ 轮白局面两个口径同号，value 头本身可能不稳，需人工看')

    print('\n=== 汇总：PASS %d · FAIL %d ===' % (npass, nfail))
    if fails:
        print('失败清单：' + ', '.join(n for n, _ in fails[:10]))
        sys.exit(1)


if __name__ == '__main__':
    main()
