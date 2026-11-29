"""按代统计 qa 软标签的可用率 —— 判断 VALUE_QA 开关是否全程生效。

陷阱：`VALUE_QA = int(os.environ.get('GOMOKU_VALUE_QA', '0'))` —— **默认是 0（关）**。
若某次启动没走 run.sh（没 export GOMOKU_VALUE_QA=1），qa 会整列为 NaN，
训练就静默退回纯 z 硬标签，而日志里不会有任何提示。
唯一可靠的判据 = **直接看 pkl 里 qa 的 NaN 比例**。

用法: .venv/bin/python scripts/audit_qa_coverage.py [worker_data 目录]
"""
import glob
import os
import re
import sys
from collections import defaultdict

import numpy as np
import pandas as pd


def load(path):
    try:
        return pd.read_pickle(path)
    except Exception:
        sys.path.insert(0, os.path.expanduser('~/AlphaZero_Gomoku_15x15_v24/web'))
        import pkl_compat
        return pkl_compat.load_df(path)


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else '/Users/kid/v24d_m4/gomoku_checkpoints_v24/worker_data'
    files = sorted(glob.glob(os.path.join(d, 'iter*.pkl')))
    if not files:
        sys.exit('没找到 pkl: %s' % d)

    per_gen = defaultdict(lambda: {'rows': 0, 'nan': 0, 'files': 0, 'absm': 0.0})
    for f in files:
        m = re.search(r'iter(\d+)_', os.path.basename(f))
        if not m:
            continue
        g = int(m.group(1))
        try:
            df = load(f)
        except Exception:
            continue
        if not len(df):
            continue
        st = per_gen[g]
        st['files'] += 1
        st['rows'] += len(df)
        if 'qa' in df.columns:
            qa = np.asarray(df['qa'].values, dtype=float)
            st['nan'] += int(np.isnan(qa).sum())
            good = ~np.isnan(qa)
            if good.any():
                st['absm'] += float(np.nanmean(np.abs(qa))) * int(good.sum())
        else:
            st['nan'] += len(df)

    print('目录 %s · %d 个 pkl · %d 代' % (d, len(files), len(per_gen)))
    print('\n%-6s %-6s %-8s %-10s %s' % ('代', '文件', '行数', 'qa NaN%', '|qa|均值'))
    bad = []
    for g in sorted(per_gen):
        st = per_gen[g]
        pct = 100.0 * st['nan'] / st['rows'] if st['rows'] else 0.0
        good_rows = st['rows'] - st['nan']
        absm = st['absm'] / good_rows if good_rows else float('nan')
        flag = ''
        if pct > 95:
            flag = '  ⚠ qa 全空 → 该代退回纯 z'
            bad.append(g)
        elif pct > 5:
            flag = '  ⚠ 部分空'
            bad.append(g)
        print('%-6d %-6d %-8d %-10.1f %.3f%s' % (g, st['files'], st['rows'], pct, absm, flag))

    print('\n=== 结论 ===')
    if bad:
        print('⚠ 这些代 qa 缺失较多: %s' % bad)
        print('  排查：启动是否走了 run.sh（export GOMOKU_VALUE_QA=1）？')
    else:
        print('✅ 所有代 qa 覆盖率良好（NaN ≈ 0）→ 软标签全程生效')


if __name__ == '__main__':
    main()
