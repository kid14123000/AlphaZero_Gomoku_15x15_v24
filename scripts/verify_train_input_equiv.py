"""决定性验证：训练循环的内联 4 通道构造 == make_input(同口径) ？

训练脚本 train() 里是**内联**拼平面的（不走 make_input），两处若口径不一致，
训练和推理/可视化就会看到一个「旋转过」的世界。本脚本按训练脚本原文
（Gomoku-v0_pt_v24b.py 第 570~592 行）复刻一遍，再与 make_input 逐元素比较。

同时验证 z / qa 标签的视角：
  z = player * winner        （应为 ±1）
  qa 视角 = 该谁走那方        （与 z 同号率 > 0.5 说明正相关）

用法: .venv/bin/python scripts/verify_train_input_equiv.py [--n 10]
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

TRAIN_PY = '/Users/kid/v24d_m4/Gomoku-v0_pt_v24b.py'
WORKER_DATA = '/Users/kid/v24d_m4/gomoku_checkpoints_v24/worker_data'


def load(path):
    try:
        return pd.read_pickle(path)
    except Exception:
        sys.path.insert(0, os.path.expanduser('~/AlphaZero_Gomoku_15x15_v24/web'))
        import pkl_compat
        return pkl_compat.load_df(path)


def train_inline(players, boards, last_moves):
    """复刻训练脚本第 570~592 行（不做 8 方向增强）"""
    canonical_boards = players[:, np.newaxis, np.newaxis] * boards
    inp = np.zeros((len(players), 4) + boards.shape[1:], dtype=np.float32)
    inp[:, 0] = canonical_boards > 0
    inp[:, 1] = canonical_boards < 0
    inp[:, 2] = 1.0
    for i, lm in enumerate(last_moves):
        if lm is not None:
            inp[i, 3, int(lm[0]), int(lm[1])] = 1.0
    return inp


def main():
    import importlib.util
    spec = importlib.util.spec_from_file_location('gv', TRAIN_PY)
    mod = importlib.util.module_from_spec(spec)
    import contextlib
    import io
    import logging
    root = logging.getLogger()
    olds = root.handlers[:]
    for h in olds:
        root.removeHandler(h)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(mod)
    for h in olds:
        root.addHandler(h)

    n = 10
    if '--n' in sys.argv:
        n = int(sys.argv[sys.argv.index('--n') + 1])

    files = sorted(glob.glob(os.path.join(WORKER_DATA, 'iter*.pkl')))[-n:]
    print('对比 %d 个 pkl：训练内联构造 vs make_input\n' % len(files))

    total_rows = mismatch = 0
    for f in files:
        df = load(f)
        if not len(df):
            continue
        players = np.asarray(df['player'].values, dtype=int)
        boards = np.stack([np.asarray(b, dtype=np.int8) for b in df['board'].values])
        if 'last_move' in df.columns:
            lms = [None if x is None else np.asarray(x, dtype=int) for x in df['last_move'].values]
        else:
            lms = [None] * len(df)

        a = train_inline(players, boards, lms)
        b = np.zeros_like(a)
        for i in range(len(df)):
            canon = (players[i] * boards[i]).astype(np.float32)
            b[i] = np.asarray(mod.make_input(canon, last_move=lms[i], player=int(players[i])),
                              dtype=np.float32)
        eq = np.array_equal(a, b)
        total_rows += len(df)
        if not eq:
            mismatch += 1
            d = np.abs(a - b).sum(axis=(1, 2, 3))
            bad_i = int(np.argmax(d))
            print('  ✗ %s 不一致（最差第 %d 行，差 %.3f）'
                  % (os.path.basename(f), bad_i, float(d[bad_i])))
        else:
            # 顺手核 z / qa
            winner = int(df['winner'].iloc[0])
            z = players * winner
            msg = '  ✓ %-24s 行%2d  输入逐元素一致  z∈{%s}  ' % (
                os.path.basename(f), len(df), ','.join(map(str, sorted(set(z.tolist())))))
            if 'qa' in df.columns:
                qa = np.asarray(df['qa'].values, dtype=float)
                good = ~np.isnan(qa)
                agree = float(np.mean(np.sign(qa[good]) == np.sign(z[good]))) if good.any() else float('nan')
                msg += 'qa 非空 %d/%d 同号率 %.2f' % (good.sum(), len(qa), agree)
            else:
                msg += '无 qa 列'
            print(msg)

    print('\n=== 汇总 ===')
    print('总行数 %d · 输入不一致的文件 %d 个' % (total_rows, mismatch))
    if mismatch:
        print('🚨 训练输入与 make_input 口径不一致 —— 训练/推理看到的世界不同')
        sys.exit(1)
    print('✅ 训练内联构造与 make_input 完全等价（同一套 canonical 翻转口径）')


if __name__ == '__main__':
    main()
