# -*- coding: utf-8 -*-
"""总调度台（/ops）：一屏汇总
 - v32 训练快照（ssh，ops_snapshot.py）
 - M4 farm 协同状态（本地 pgrep / 文件数）
 - 定时测评（Rapfi 800sim 只执黑）结果汇总（~/ops_data + ~/pk_v24c 的 jsonl）
 - 探针做题记录（unique800_log.tsv）
 - i7 侧常驻脚本状态（ops_data/state.json，由 i7 ops_push.py 推来）
"""
import glob, json, os, subprocess, threading, time
from flask import Blueprint, jsonify, send_from_directory

ops_bp = Blueprint('ops', __name__)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OPS_DIR = os.path.expanduser('~/ops_data')
LOCAL_EVAL_DIR = os.path.expanduser('~/pk_v24c')
FARM_DIR = os.path.expanduser('~/v24d_m4_farm/gomoku_checkpoints_v24')

_CACHE = {'ts': 0, 'data': None}
_LOCK = threading.Lock()
V32_SSH = ["ssh", "-p", "16477", "-o", "ConnectTimeout=8", "-o", "StrictHostKeyChecking=no",
           "-o", "UserKnownHostsFile=/dev/null", "root@connect.westb.seetacloud.com",
           "/root/miniconda3/envs/gomoku/bin/python /root/v24d_m4/ops_snapshot.py"]


def _sh(cmd, timeout=45):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or '')
    except Exception as e:
        return 1, str(e)


def _v32():
    rc, out = _sh(V32_SSH, 60)
    for line in reversed((out or '').strip().splitlines()):
        try:
            return json.loads(line)
        except Exception:
            continue
    return {'err': (out or '')[-300:]}


def _evals():
    files = {}
    for d in (OPS_DIR, LOCAL_EVAL_DIR):
        for f in glob.glob(os.path.join(d, 'rapfi_s400_it*_g20_*.jsonl')):
            if os.path.getsize(f) > 0:
                files[os.path.basename(f)] = f
    agg = {}
    for name, path in files.items():
        try:
            it = int(name[len('rapfi_s400_it'):].split('_')[0])
        except Exception:
            continue
        a = agg.setdefault(it, {'it': it, 'n': 0, 'w': 0, 'moves': 0, 'ts': 0, 's400': 0,
                               'depths': {}})
        try:
            for line in open(path, errors='ignore'):
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                a['n'] += 1
                a['w'] += 1 if d.get('net_won') else 0
                a['moves'] += int(d.get('n') or 0)
                a['s400'] += 1 if int(d.get('sims') or 0) >= 800 else 0
                # ★ 2027-01-01 用户要求: Rapfi 档位进表。jsonl 里本来就有 depth_black /
                #   depth_white —— 只执黑时「对手强度」= depth_black（eval_rapfi_v24c.py:234）
                db = d.get('depth_black')
                if db is not None:
                    k = str(int(db))
                    a['depths'][k] = a['depths'].get(k, 0) + 1
            a['ts'] = max(a['ts'], int(os.path.getmtime(path)))
        except Exception:
            continue
    out = []
    for it in sorted(agg):
        a = agg[it]
        dps = a['depths']
        if len(dps) == 1:
            depth = 'd' + next(iter(dps))
        elif dps:
            depth = '/'.join('d' + k for k in sorted(dps, key=int))
        else:
            depth = ''
        out.append({'it': it, 'n': a['n'], 'w': a['w'],
                    'rate': round(100.0 * a['w'] / a['n'], 1) if a['n'] else 0,
                    'avg_moves': round(a['moves'] / a['n'], 1) if a['n'] else 0,
                    'depth': depth,
                    'ts': time.strftime('%Y-%m-%d %H:%M', time.localtime(a['ts'])) if a['ts'] else ''})

    # ---- 执白（rapfiw_s400_it*_g20_*.jsonl，--only-white --depth 5，空闲窗口跑）----
    wfiles = {}
    for d in (OPS_DIR, LOCAL_EVAL_DIR):
        for f in glob.glob(os.path.join(d, 'rapfiw_s400_it*_g20_*.jsonl')):
            if os.path.getsize(f) > 0:
                wfiles[os.path.basename(f)] = f
    wagg = {}
    for name, path in wfiles.items():
        try:
            it = int(name[len('rapfiw_s400_it'):].split('_')[0])
        except Exception:
            continue
        a = wagg.setdefault(it, {'n': 0, 'w': 0, 'moves': 0, 'ts': 0, 'dw': None})
        try:
            for line in open(path, errors='ignore'):
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                a['n'] += 1
                a['w'] += 1 if d.get('net_won') else 0
                a['moves'] += int(d.get('n') or 0)
                if a['dw'] is None and d.get('depth_white') is not None:
                    a['dw'] = int(d['depth_white'])
            a['ts'] = max(a['ts'], int(os.path.getmtime(path)))
        except Exception:
            continue
    for o in out:
        a = wagg.get(o['it'])
        if a and a['n']:
            o['wn'] = a['n']
            o['ww'] = a['w']
            o['wrate'] = round(100.0 * a['w'] / a['n'], 1)
            o['wavg'] = round(a['moves'] / a['n'], 1)
            o['wdepth'] = ('d%d' % a['dw']) if a['dw'] is not None else ''
            o['wts'] = time.strftime('%m-%d %H:%M', time.localtime(a['ts'])) if a['ts'] else ''
    return out


def _probes():
    out = []
    p = os.path.join(LOCAL_EVAL_DIR, 'unique800_log.tsv')
    if not os.path.exists(p):
        p = os.path.join(OPS_DIR, 'unique800_log.tsv')
    if os.path.exists(p):
        for line in open(p, errors='ignore').read().splitlines()[-80:]:
            c = line.split('\t')
            if len(c) >= 4:
                out.append({'it': c[0].replace('it', ''), 'result': c[1], 'share': c[2],
                            'act': c[3], 'ts': c[4][5:16] if len(c) > 4 else ''})
    return out[-12:]


def _coop(v32):
    coop = {}
    rc, out = _sh(['pgrep', '-f', 'Gomoku-worker_v24.py 10'], 20)
    coop['m4_workers'] = len([x for x in out.split() if x.strip()])
    N = v32.get('iteration')
    if N:
        fs = glob.glob('%s/worker_data/iter%d_*' % (FARM_DIR, N))
        coop['m4_cur_files'] = len(fs)
        coop['m4_stop'] = os.path.exists('%s/worker_data/stop_iter%d' % (FARM_DIR, N))
    w = os.path.join(FARM_DIR, 'weights.pt')
    coop['m4_weights_ts'] = time.strftime('%m-%d %H:%M', time.localtime(os.path.getmtime(w))) if os.path.exists(w) else ''
    rc, out = _sh(['pgrep', '-f', 'eval_rapfi_v24c.py'], 15)
    coop['m4_eval_procs'] = len([x for x in out.split() if x.strip()])
    # 本机常驻脚本状态（2026-12-27: i7 已退出，全在 M4）
    rc, out = _sh(['pgrep', '-f', 'farm_sync_m4.py'])
    coop['sync_alive'] = bool(out.strip())
    rc, out = _sh(['pgrep', '-f', 'idle_eval_m4.py'])
    coop['idle_eval_alive'] = bool(out.strip())
    try:
        coop['sync_log'] = open('/Users/kid/v24d_m4_farm/farm_sync.log', errors='ignore').read().splitlines()[-3:]
    except Exception:
        coop['sync_log'] = []
    coop['i7'] = None
    # 空闲测评：改为 M4 本机状态（i7 不再跑测评）
    try:
        coop['idle_eval'] = json.load(open(os.path.join(LOCAL_EVAL_DIR, 'idle_eval_state.json')))
    except Exception:
        coop['idle_eval'] = None
    try:
        coop['idle_eval_log'] = open(os.path.join(LOCAL_EVAL_DIR, 'idle_eval.log'), errors='ignore').read().splitlines()[-5:]
    except Exception:
        coop['idle_eval_log'] = []
    return coop


def _build():
    data = {'time': time.strftime('%m-%d %H:%M:%S')}
    v = _v32()
    data['v32'] = v
    data['coop'] = _coop(v)
    data['evals'] = _evals()
    data['probes'] = _probes()
    try:
        hist = json.load(open(os.path.join(LOCAL_EVAL_DIR, 'health_m4_log.json')))
        data['health'] = [{'it': str(e.get('_alias') or e.get('iteration')), 'ts': str(e.get('time', ''))[5:16],
                           'act': e.get('act_mean'), 'dead': e.get('bn_dead'),
                           'pol': e.get('pol_全局ok'), 'rel': e.get('rel_排序ok'),
                           'sec': e.get('_sec')} for e in hist[-6:]]
    except Exception:
        data['health'] = []
    return data


@ops_bp.route('/ops')
def ops_page():
    return send_from_directory(os.path.join(SCRIPT_DIR, 'static'), 'ops.html')


@ops_bp.route('/api/ops')
def api_ops():
    with _LOCK:
        if _CACHE['data'] and time.time() - _CACHE['ts'] < 20:
            return jsonify(_CACHE['data'])
    data = _build()
    with _LOCK:
        _CACHE.update({'ts': time.time(), 'data': data})
    return jsonify(data)
