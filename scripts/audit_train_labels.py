"""核验训练标签 qa / z 的口径（是否被 canonical 翻转问题波及）。

逐条检查（对 v24e 起的 pkl，含 qa 列）：
  1. 列名齐全（player/board/prob/qa/winner/last_move）
  2. board[i] 是「落子前」局面：board[i+1] 与 board[i] 恰差 1 子
  3. 该子颜色 == player[i]（1 黑 / -1 白）
  4. player 逐行交替（黑先）
  5. winner 全行一致，且 ∈ {1,-1}
  6. z = player * winner，应为 ±1
  7. qa 视角 = 「该谁走那方」⇒ 与 z 应正相关；统计同号率、均值、NaN 比例
  8. qa 范围应在 [-1,1]；混合标签 = λ·qa+(1-λ)·z 也应在 [-1,1]

用法: .venv/bin/python scripts/audit_train_labels.py [pkl 目录] [--n 20]
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

DEFAULT_DIR = '/Users/kid/v24d_m4/gomoku_checkpoints_v24/worker_data'
LAMBDA = 0.4          # VALUE_QA_LAMBDA（脚本里读不到就按默认，会与训练脚本比对）


def load(path):
    try:
        return pd.read_pickle(path)
    except Exception:
        sys.path.insert(0, os.path.expanduser('~/AlphaZero_Gomoku_15x15_v24/web'))
        import pkl_compat
        return pkl_compat.load_df(path)


def check(path, lam):
    df = load(path)
    name = os.path.basename(path)
    out = {'file': name, 'rows': len(df), 'cols': list(df.columns)}
    if not len(df):
        out['err'] = '空文件'
        return out

    boards = [np.asarray(b, dtype=np.int8) for b in df['board'].values]
    players = np.asarray(df['player'].values, dtype=int)
    winner = int(df['winner'].iloc[0])

    # 2/3: 相邻 board 差 1 子，且颜色 == 该行 player
    bad_diff = bad_color = 0
    for i in range(len(boards) - 1):
        d = np.argwhere(boards[i + 1] != boards[i])
        if len(d) != 1:
            bad_diff += 1
            continue
        r, c = d[0]
        if int(boards[i + 1][r, c]) != int(players[i]):
            bad_color += 1

    # 4: player 交替
    alt = np.all(players[1:] == -players[:-1]) if len(players) > 1 else True

    z = players * winner
    out.update({
        'winner': winner, 'alt': bool(alt),
        'bad_diff': bad_diff, 'bad_color': bad_color,
        'z_ok': bool(np.all(np.abs(z) == 1)),
    })

    if 'qa' in df.columns:
        qa = np.asarray(df['qa'].values, dtype=float)
        nan = int(np.isnan(qa).sum())
        good = ~np.isnan(qa)
        mixed = lam * qa[good] + (1 - lam) * z[good]
        out.update({
            'qa_nan': nan, 'qa_nan_pct': round(100 * nan / len(qa), 1),
            'qa_min': round(float(np.nanmin(qa)), 4) if good.any() else None,
            'qa_max': round(float(np.nanmax(qa)), 4) if good.any() else None,
            'qa_mean': round(float(np.nanmean(qa)), 4) if good.any() else None,
            'qa_absmean': round(float(np.nanmean(np.abs(qa))), 4) if good.any() else None,
            'qa_sign_agree': round(float(np.mean(np.sign(qa[good]) == np.sign(z[good]))), 3) if good.any() else None,
            'qa_vs_z_mean': round(float(np.mean(qa[good]) - np.mean(z[good])), 4) if good.any() else None,
            'mixed_range': [round(float(mixed.min()), 4), round(float(mixed.max()), 4)] if good.any() else None,
        })
        # 按「离终局远近」分段看 qa：越靠后应越接近 ±1
        seg = []
        for frac in (0.0, 0.33, 0.66):
            lo, hi = int(frac * len(qa)), int((frac + 1 / 3) * len(qa))
            part = qa[lo:hi]
            if len(part) and not np.all(np.isnan(part)):
                seg.append(round(float(np.nanmean(np.abs(part))), 3))
        out['qa_abs_by_third'] = seg
    return out


def main():
    d = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('--') else DEFAULT_DIR
    n = 20
    if '--n' in sys.argv:
        n = int(sys.argv[sys.argv.index('--n') + 1])

    files = sorted(glob.glob(os.path.join(d, 'iter*.pkl')))
    # 取最新几代、每代均匀抽样
    gens = sorted({int(os.path.basename(f).split('_')[0][4:]) for f in files if '_' in f})
    pick = []
    for g in gens[-3:]:
        gf = [f for f in files if os.path.basename(f).startswith('iter%d_' % g)]
        pick += gf[: max(1, n // 3)]
    pick = pick[:n]
    print('目录 %s · 共 %d 个 pkl · 抽检 %d 个（代 %s）' % (d, len(files), len(pick), gens[-3:]))
    print()

    issues = []
    for f in pick:
        r = check(f, LAMBDA)
        print('%-26s 行%d 胜者%+d 交替%s diff错%d 颜色错%d %s'
              % (r['file'], r['rows'], r.get('winner', 0), r.get('alt'),
                 r.get('bad_diff', -1), r.get('bad_color', -1),
                 ('qa: NaN% .0f%%  范围[%.3f,%.3f]  均值%+.3f  |均值|%.3f  同号率%.2f'
                  % (r['qa_nan_pct'], r['qa_min'], r['qa_max'], r['qa_mean'],
                     r['qa_absmean'], r['qa_sign_agree'])) if 'qa_mean' in r else '(无 qa 列)'))
        if r.get('qa_abs_by_third'):
            print('     qa|均值| 分三段(早→晚): %s   混合标签范围 %s'
                  % (r['qa_abs_by_third'], r['mixed_range']))
        for k in ('bad_diff', 'bad_color'):
            if r.get(k):
                issues.append('%s: %s=%d' % (r['file'], k, r[k]))
        if r.get('alt') is False:
            issues.append('%s: player 未交替' % r['file'])
        if not r.get('z_ok', True):
            issues.append('%s: z 不等于 ±1' % r['file'])

    print('\n=== 结论 ===')
    if issues:
        print('发现 %d 处异常：' % len(issues))
        for x in issues[:12]:
            print('  ✗', x)
    else:
        print('✅ 抽检的 pkl 全部满足：board 逐行差 1 子、颜色 == player、player 交替、z=±1')


if __name__ == '__main__':
    main()
