## 2026-12-06 14:45 ｜ 测评加「强制 Rapfi 白第一手贴身」（`--white-first`）

- `~/pk_v24c/eval_rapfi_v24c.py` md5 `f897901e…` → `2fb6adc6…`，备份 `.bak_before_whitefirst`
- `~/.hermes/scripts/v24d_rapfi_watch.sh` md5 `7fe9fdf6…` → `081fcbcc…`，备份 `.bak_before_whitefirst`

**为什么**：引擎直测证明 Rapfi 低深度开局习惯在 2~3 格外应手（d4 均值 2.3 格 / d8 2.0 / d9 1.7），
等于替我们的黑棋让出空间。实测（新口径 198 局）白首手距离 → 我们执黑胜率：
1 格 15% ｜ 2 格 37% ｜ 3 格 57%；d9 的 20 局里 **白贴身 0/10、白 3 格 6/10**。
⇒ 不限制的话，PK 胜率系统性高估，且掩盖"黑方没有贴身对抗能力"这个真问题。

**改了什么**：
```
--white-first off | auto | "r,c"
  auto（默认用于自动轮测）：在黑首手的 8 邻点里按局号轮换取一个，直接落子，不问引擎
  记录进 jsonl 的 "wf" 字段，可复核
```
冒烟：it273 / 黑首手 G8 / white-first auto → 白首手 (6,5)，距离 1 格 ✓（26 手负）

**注意**：新口径与历史"白 d4 自由开局"**不可直接比较**，历史数字一律标注为 old-protocol。
需要回归旧口径时：`GOMOKU_WHITE_FIRST=off bash v24d_rapfi_watch.sh`。

## 2026-12-07 00:55 定时 PK 口径改为「Rapfi d5 + 白棋贴身」

**文件** `~/.hermes/scripts/v24d_rapfi_watch.sh`
```
md5 前 081fcbccc6136b1f6e0350665ef10b0a
md5 后 34b6935219753d1c475dd001a4888691
备份 v24d_rapfi_watch.sh.bak_before_d5close
```

**改动（5 处，bash -n 通过）**
```
① 头注释口径：执黑 d8 / 执白 d4  →  Rapfi d5（黑/白同档）+ 白首手贴身 auto
② 派单日志文案同步
③ 主派单 --depth 4 → --depth "${RAPFI_DEPTH:-5}"
   --depth-black 8 → --depth-black "${RAPFI_DEPTH:-5}"
④ 40 局升档分支（已禁用）同步
⑤ pk_kou_jing.log 记录行改为 depth_black/white=${RAPFI_DEPTH:-5} + white_first
```

**理由**：贴身 d5 是当前唯一有区分度、且与手动实测同尺的档位
（it277 50% / it273 29% / it217 20% / v36it11 0%）。旧 d8/d4 口径系统性高估且不可比。

**语义确认**
```
--white-first 只在 net_black（我方执黑、Rapfi 执白）时生效
我方执白时不受约束（代码 eval_rapfi_v24c.py:188）
```

**未改**：cron 仍是 `0e5a31fc697d`，每小时 :10；sims 800；20 局分先；有评测在跑则跳过。

## 2026-12-08 11:20 定时评测：执黑对手改 d6 + d7 闸门

**文件** `~/.hermes/scripts/v24d_rapfi_watch.sh`
```
md5 前 647b937f69c6ef032e445f0ebe7365f0
md5 后 760fce87035270c670108f060c73c9f1
备份 v24d_rapfi_watch.sh.bak_before_d7gate
```

**改动**
```
① 执黑对手：--depth 5 → ${RAPFI_DEPTH:-6}（Rapfi 执白 d6）
② 执白对手：--depth-black → ${RAPFI_DEPTH_BLACK:-5}（保持 d5，白方序列可比）
③ 新增 4.5 节 d7 闸门：
   上一轮执黑 ≥6/10（60%）且该代未派过 d7 ⇒ 自动加派
   `--depth-black 7 --only-black --games 10 --seed 41` →
   rapfi_d7_it${it}_g10.jsonl；幂等标记 promoted.txt "it${it}_d7"
④ pk_kou_jing.log 记录 GATE_d7 事件，便于回溯
```

**验证**：bash -n 通过；SUM 解析实测 "执黑 6/10" → BW=6 BN=10 ✅
**未改**：cron 仍是 0e5a31fc697d / 每小时 :10 / 800 sims / 20 局分先 / 有评测在跑则跳过

## 2026-12-09 14:50 定时评测默认档位 d6 → d7（闸门改升 d8）

**文件** `~/.hermes/scripts/v24d_rapfi_watch.sh`
```
md5 前 760fce87035270c670108f060c73c9f1
md5 后 c4a66ee9d409645a39c55240db2ee75d
备份 v24d_rapfi_watch.sh.bak_before_d7base
```

**理由（用户）**：d6 已稳定 60%+（最近 4 代 58%），每次都要靠闸门加派 d7 ⇒ 直接把 d7 设为常规档，省一次重复派单。

**改动**
```
① 执黑对手 --depth 默认 6 → 7（RAPFI_DEPTH 可覆盖）
② 执白对手保持 d5（RAPFI_DEPTH_BLACK）
③ 闸门：d7 轮测执黑 ≥6/10 ⇒ 改派 d8（10 局只执黑），幂等标记 it${it}_d8
④ pk_kou_jing.log 记录 GATE_d8
```

**影响**：d6 序列到此为止（最后一代 it325 = 6/10）。
后续自动轮测产生的是 d7 数据，与历史 d6 不可直接比（d7 常态 20%）。

## 2026-12-11 14:30 定时评测默认档位 d7 → d8（闸门改升 d9）

**文件** `~/.hermes/scripts/v24d_rapfi_watch.sh`
```
md5 前 c4a66ee9d409645a39c55240db2ee75d
md5 后 3a5a05bfda11d9983719b82d7805fd4a
备份 v24d_rapfi_watch.sh.bak_before_d8base
```

**理由（用户）**：d7 已基本站稳 60%+，定时档位上调到 d8；d8 再上 60% 才挑战 d9。

**改动**
```
① 执黑对手 --depth 默认 7 → 8（RAPFI_DEPTH 可覆盖）
② 执白对手保持 d5
③ 闸门：d8 轮测执黑 ≥6/10 ⇒ 派 d9 挑战（10 局只执黑），幂等标记 it${it}_d9
④ pk_kou_jing.log 记录 GATE_d9
```

**影响与口径**
```
· d7 序列到此为止（最后一代 it356 = 6/10 60%，近 5 代 25/50 = 50%）
· 新基线 = d8。参考值：it340 20% ｜ it342 10% ｜ it350 30% ｜ it356 待出
· 同一权重 d8 通常比 d7 低 30~40pp ⇒ 切换后胜率会明显下降，属正常
```

## 2026-12-11 23:10 🚨 修正 --depth-black 固定 5 的错误

**问题**：watch 脚本 `--depth-black` 一直传 5，而 eval 脚本在我方执黑时用 depth_black 决定 Rapfi 深度
⇒ 所有 cron 20 局轮测的"执黑"实际都是 d5（标签 d6/d7/d8 全错）

**修复**
```
--depth-black "${RAPFI_DEPTH_BLACK:-5}"
→ --depth-black "${RAPFI_DEPTH_BLACK:-${RAPFI_DEPTH:-8}}"
md5 3a5a05bfda11d9983719b82d7805fd4a → e2cc57df1ffce740800b56ef29c58ca6
备份 v24d_rapfi_watch.sh.bak_before_depthfix
```

**影响**：12-08 之后所有"自动轮测执黑"数字应按 d5 解读；闸门 d8 与手测 d5/d6/d7 不受影响。

## 2026-12-11 23:25 定时档位改真 d6（闸门改派真 d7）

**背景**：发现 --depth-black 固定 5 导致"执黑轮测"一直是 d5，标签 d6/d7/d8 全错（见上一条）。

**文件** `~/.hermes/scripts/v24d_rapfi_watch.sh`
```
md5 e2cc57df1ffce740800b56ef29c58ca6 → 043f674f45d9c238abe1419a1f1124bd
备份 v24d_rapfi_watch.sh.bak_before_d6base
```

**改动**
```
① --depth 默认 8 → 6
② --depth-black 跟随档位（"${RAPFI_DEPTH_BLACK:-${RAPFI_DEPTH:-6}}"）⇒ 执黑对手真 d6
③ 闸门：d6 执黑 ≥6/10 ⇒ 派真 d7（--depth-black 7）
   输出改名 rapfi_gate_d7_it*，标记 it*_gate_d7（避免与历史手测 rapfi_d7_it* 冲突）
④ 日志标签改为"执黑对手 d{depth_black} / 执白对手 d{depth}"
```

**参考基线（真实口径）**
```
d5 41.5%（509 局，单代峰值 65~70%：it318 65%、it340/it350 70%）
d6 36.1%（61 局，最高 it329 50%）
d7 24.4%（90 局，最高 it318 35%）
d8 25.0%（80 局，最高 it325 40%）
```
