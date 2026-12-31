#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 v32(CPU 机) 的自对弈 pkl 增量拉回本机 + 重建 replay 索引（每轮一次，可挂 launchd）。

背景 (2026-12-27):
  · 训练在 v32:16477 (SSH westb) 跑 96 工兵；M4 farm 6 工兵产 1xx 局并上传给 v32
  · web (127.0.0.1:8765) 的 /replay 读 ~/v24d_m4 的 replay_pool_index.json + worker_data
  · 所以本机要能自动跟上 v32：这脚本干两件事
      1) 拉 v32 worker_data 里本机还没有的 pkl（只列最近 12h 改动的，省 ssh 带宽）
      2) 有新增 → 跑 build_replay_index.py 重建索引（web 按 mtime 缓存，免重启）

用法: python3 pull_replay_m4.py [--once] [--loop 600]
"""
import os
import subprocess
import sys
import time

SSH_BASE = ['ssh', '-p', '16477', '-o', 'ConnectTimeout=20', '-o', 'StrictHostKeyChecking=no',
            '-o', 'UserKnownHostsFile=/dev/null', '-o', 'LogLevel=ERROR']
REMOTE = 'root@connect.westb.seetacloud.com'
RDIR = '/root/v24d_m4/gomoku_checkpoints_v24/worker_data'
LOCAL = os.path.expanduser('~/v24d_m4/gomoku_checkpoints_v24/worker_data')
CKPT = os.path.expanduser('~/v24d_m4/gomoku_checkpoints_v24')
PROJ = os.path.expanduser('~/AlphaZero_Gomoku_15x15_v24')
PY_V4 = os.path.expanduser('~/AlphaZero_Gomoku_15x15_v4/.venv/bin/python')
LOG = os.path.expanduser('~/v24d_m4/pull_replay.log')


def log(msg):
    line = '%s %s' % (time.strftime('%F %T'), msg)
    try:
        with open(LOG, 'a') as f:
            f.write(line + '\n')
    except Exception:
        pass
    print(line, flush=True)


def sh(cmd, timeout=600):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or '')
    except Exception as e:
        return 1, str(e)


def pull_once():
    local = set(os.listdir(LOCAL))
    # 只让 v32 列出「最近 12 小时内改过」的 pkl —— 避免每次传 40k 个文件名
    rc, out = sh(SSH_BASE + [REMOTE,
                             'cd %s && find . -maxdepth 1 -mmin -720 -name "*.pkl" -printf "%%f\\n"' % RDIR], 120)
    if rc != 0:
        log('remote list FAIL: %s' % out[-200:])
        return 0
    names = [n.strip() for n in out.splitlines() if n.strip().endswith('.pkl')]
    todo = sorted(n for n in names if n not in local)
    if not todo:
        return 0
    log('new pkl: %d (remote recent %d)' % (len(todo), len(names)))
    # ★ 单条 ssh 吞吐只有 ~25KB/s ⇒ 分 6 路并行 (与手工同步同套路)，否则 200+ 个 pkl 要等 5 分钟
    CH = 6
    todo = todo[:3000]
    chunks = [todo[i::CH] for i in range(CH)]
    procs = []
    for ch in chunks:
        if not ch:
            continue
        lst = '/tmp/pl_need_%d.txt' % (abs(hash(ch[0])) % 99991)
        rcmd = ('cd %s && printf "%%s\\n" %s > %s && tar cf - -T %s'
                % (RDIR, ' '.join("'%s'" % n for n in ch), lst, lst))
        p1 = subprocess.Popen(SSH_BASE + [REMOTE, rcmd], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        p2 = subprocess.Popen(['tar', 'xf', '-', '-C', LOCAL], stdin=p1.stdout, stderr=subprocess.DEVNULL)
        p1.stdout.close()
        procs.append((p1, p2))
    for p1, p2 in procs:
        try:
            p2.wait(timeout=1800)
            p1.wait(timeout=60)
        except Exception as e:
            log('wait err %r' % (e,))
    got = len(set(todo) & set(os.listdir(LOCAL)))
    log('pulled %d/%d' % (got, len(todo)))
    return got


def rebuild_index():
    rc, out = sh([PY_V4, os.path.join(PROJ, 'scripts', 'build_replay_index.py'),
                  '--version', 'v24d', '--ckpt-dir', CKPT], 900)
    head = (out or '').strip().splitlines()
    tail = head[1] if len(head) > 1 else (head[0] if head else '')
    log('index rebuild rc=%s :: %s' % (rc, tail))
    return rc == 0


def sync_weights():
    """把 ~/pk_v24c 里的里程碑权重 (weights_v24d_it2<N>.pt) 补进 ckpt 目录。

    与 pull_once 同频跑：idle_eval_m4 每代都会留一份 farm 的 weights.pt 快照，
    web 只认 weights_it<N>_v24.pt 这种命名。无新增时脚本只打一行「待补 0」。
    """
    rc, out = sh([PY_V4, os.path.join(PROJ, 'scripts', 'sync_pk_weights.py')], 600)
    last = (out or '').strip().splitlines()[-1:] or ['']
    if '待补 0' not in (out or ''):
        log('weights sync rc=%s :: %s' % (rc, last[0]))
    return rc == 0


def main():
    once = '--once' in sys.argv
    loop_s = 600
    if '--loop' in sys.argv:
        loop_s = int(sys.argv[sys.argv.index('--loop') + 1])
    while True:
        try:
            n = pull_once()
            if n:
                rebuild_index()
            sync_weights()
        except Exception as e:
            log('ERR %r' % (e,))
        if once:
            return
        time.sleep(loop_s)


if __name__ == '__main__':
    main()
