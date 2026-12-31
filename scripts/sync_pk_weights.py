#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sync_pk_weights.py —— 把 ~/pk_v24c 里的里程碑权重同步进 web 的权重目录

背景
----
`~/pk_v24c/idle_eval_m4.py` 每代测评前会把 farm 的 `weights.pt` 留一份快照：
    ~/pk_v24c/weights_v24d_it2<N>.pt    （文件名前缀 "2" 是它的别名写法，<N> 才是代次）
例如 it2561 的 tensor 与 `~/v24d_m4/gomoku_checkpoints_v24/weights_it561_v24.pt` 完全相同。
web（`/api/weights`、`/mcts`、`/eval`、`/play` …）只认后者那种命名，所以要把快照改名拷过来。

用法
----
    python3 scripts/sync_pk_weights.py            # 只补缺（默认）
    python3 scripts/sync_pk_weights.py --dry      # 只列清单
    python3 scripts/sync_pk_weights.py --from 561 --to 680
    python3 scripts/sync_pk_weights.py --overwrite  # 已存在也重拷（默认跳过的原因：可能来自 v32 直拉）

规矩
----
* 已存在的不动（本地那份可能来自 v32 直拉、与 farm 快照不是同一批字节；tensor 比对过，值一致）
* 拷完逐文件 MD5 字节校验；不一致直接报错（不静默）
* 目标目录 = `~/v24d_m4/gomoku_checkpoints_v24`（web 的 LOCAL_ROOT，见 web/app.py）
"""
import argparse
import glob
import hashlib
import os
import re
import shutil
import sys

PK = os.path.expanduser('~/pk_v24c')
DST = os.path.expanduser('~/v24d_m4/gomoku_checkpoints_v24')
# it2<N>.pt → 代次 N。⚠️ 必须限 3 位数字：pk_v24c 里还有老血统的 weights_v24d_it22/it25/it28
#   这类 2 位数文件，`it2(\d+)` 会把它们误读成代 2/5/8（踩过：拷出 weights_it2_v24.pt）。
SRC_PAT = re.compile(r'^weights_v24d_it2(\d{3})\.pt$')
DST_PAT = re.compile(r'^weights_it(\d+)_v24\.pt$')


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry', action='store_true')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--from', dest='lo', type=int, default=None)
    ap.add_argument('--to', dest='hi', type=int, default=None)
    a = ap.parse_args()

    src = {}
    for p in glob.glob(os.path.join(PK, 'weights_v24d_it2*.pt')):
        m = SRC_PAT.match(os.path.basename(p))
        if not m:
            continue
        n = int(m.group(1))
        if (a.lo is None or n >= a.lo) and (a.hi is None or n <= a.hi):
            src[n] = p
    if not src:
        print('源目录没有符合的权重:', PK)
        return 1

    have = set()
    for p in glob.glob(os.path.join(DST, 'weights_it*_v24.pt')):
        m = DST_PAT.match(os.path.basename(p))
        if m:
            have.add(int(m.group(1)))

    todo = sorted(n for n in src if a.overwrite or n not in have)
    skipped = sorted(n for n in src if n in have and not a.overwrite)
    print('源 %d 个 (%d..%d) | 目标已有 %d 个 | 待补 %d 个 (%s) | 跳过 %d 个'
          % (len(src), min(src), max(src), len(have), len(todo),
             ('%d..%d' % (todo[0], todo[-1])) if todo else '-', len(skipped)))
    if a.dry or not todo:
        return 0

    bad = []
    for i, n in enumerate(todo, 1):
        s = src[n]
        d = os.path.join(DST, 'weights_it%d_v24.pt' % n)
        tmp = d + '.part'
        shutil.copy2(s, tmp)
        if md5(tmp) != md5(s):
            bad.append(n)
            os.remove(tmp)
            print('  MD5 不一致, 已丢弃: it%d' % n)
            continue
        os.replace(tmp, d)
        if i % 20 == 0 or i == len(todo):
            print('  已拷 %d/%d (it%d)' % (i, len(todo), n))
    print('完成: 拷入 %d, 校验失败 %d' % (len(todo) - len(bad), len(bad)))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
