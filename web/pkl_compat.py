#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""跨 pandas 版本的 pkl 读取兼容层。

## 为什么需要
训练搬到本机 M4 后，训练用的是 `~/AlphaZero_Gomoku_15x15_v4/.venv`
（numpy 2.5 / pandas 3.1.1），而 web 用 `~/AlphaZero_Gomoku_15x15_v24/.venv`
（numpy 1.26.4 / pandas 2.3.3 —— numpy 必须留 1.x，gym 0.26 依赖 np.bool8）。

pandas 3 写的 pickles 在 pandas 2 里读会炸：
    NotImplementedError: (<StringDtype(storage='python', na_value=nan)>, array([...]))
反过来也不行。pandas 3 又强制 numpy>=2.0.2 ⇒ 不能只升 pandas。
（升级方案实测过：pandas 3.1.1 + numpy 1.26 → ImportError: Please upgrade numpy）

## 做法
读不动时，调用训练侧解释器把 pkl 转成**纯 numpy 字典的普通 pickle**
（不含任何 pandas 对象），按 (路径, mtime) 缓存到 `_pd2_cache/`。
web 侧再把这个字典包成 DataFrame —— 列语义与原 pkl 完全一致。

环境变量 GOMOKU_PANDAS3_PYTHON 可覆盖训练侧解释器路径。
"""
import os
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd

# 训练侧解释器（pandas 3）：默认用 v4 的 venv，可用环境变量覆盖
PANDAS3_PY = (os.environ.get('GOMOKU_PANDAS3_PYTHON')
              or os.path.expanduser('~/AlphaZero_Gomoku_15x15_v4/.venv/bin/python'))
CACHE_DIRNAME = '_pd2_cache'

# 在训练侧执行：把 DataFrame 摊成 dict[str, object-array]，用 protocol 4 写普通 pickle
_CONVERT_SNIPPET = r'''
import sys, pickle
import numpy as np
import pandas as pd
src, dst = sys.argv[1], sys.argv[2]
df = pd.read_pickle(src)
out = {}
for c in df.columns:
    vals = df[c].values
    arr = np.empty(len(df), dtype=object)
    for i, v in enumerate(vals):
        arr[i] = v
    out[c] = arr
pickle.dump(out, open(dst, 'wb'), protocol=4)
'''


def _cache_path(path):
    d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(path))), CACHE_DIRNAME)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, os.path.basename(path) + '.pd2')


def _convert(path):
    """调用训练侧 python 把 pkl 转成纯 numpy 字典 pickle（带 mtime 缓存）。"""
    dst = _cache_path(path)
    try:
        if os.path.exists(dst) and os.path.getmtime(dst) >= os.path.getmtime(path):
            return dst
    except OSError:
        pass
    r = subprocess.run([PANDAS3_PY, '-c', _CONVERT_SNIPPET, path, dst],
                       capture_output=True, text=True, timeout=120)
    if r.returncode != 0 or not os.path.exists(dst):
        raise RuntimeError('pkl 转换失败(%s): %s' % (os.path.basename(path), (r.stderr or '')[-300:]))
    return dst


def load_df(path):
    """读自对弈 pkl → DataFrame。pandas 版本不兼容时自动走转换缓存。"""
    try:
        return pd.read_pickle(path)
    except Exception:
        dst = _convert(path)
        with open(dst, 'rb') as f:
            d = pickle.load(f)
        return pd.DataFrame({k: list(v) for k, v in d.items()})


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('用法: python pkl_compat.py <file.pkl> [...more]')
        sys.exit(1)
    for p in sys.argv[1:]:
        df = load_df(p)
        print('%s: %d 行, 列 %s' % (os.path.basename(p), len(df), list(df.columns)))
