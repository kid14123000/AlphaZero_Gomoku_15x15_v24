# 训练代码改动记录（v24d / 15×15 五连）

> 规则：每次改训练代码，先写这里再动手；记「改了什么 / 为什么 / md5 前→后 / 备份文件名 / 实测效果」。
> md5 取前 8 位，与启动横幅「代码版本」一致。

---

## 2027-01-01 ｜ FPU 默认值改为 0.2（关需显式传 `GOMOKU_FPU=0`）

- `GOMOKU_FPU = float(os.environ.get('GOMOKU_FPU', '0.2'))` —— v24b（v32 / M4 farm / 仓库）与 v24c_pk（i7 / M4）共 5 处同改
- md5：v24b v32 `55cb5672`→`3fe7bfb2`，farm/仓库 `18ae634f`→`54f7e9bd`；pk i7 `ab100ffb`→`84802d12`，M4 `a191e12b`
- 理由：FPU 增益明显（d6 30→64%、d7 老权重 +40pp）；漏传 env 曾让一次 PK 白跑 26 分钟
  （2027-01-01 it2685 vs it503 首跑 no-FPU 4 局作废，重开已带 0.2）
- 回滚：`GOMOKU_FPU=0`

---

## 2027-01-01 ｜ 胜负判定加速：`_fast_get_winner`（numpy 四方向滑窗）

**问题**：`boardgame2.KInARowEnv.get_winner` 逐格点扫描（225 格 × 2 色 × 4 方向 + `is_index` 小函数），
实测 **4.3 ms/次**；每手 800 sims → 800 次 → **3.4 s**，占一次 decide 的 **19%**（i7 实测 17.5 s → 14.1 s）。

**改动**（v32 / M4 farm / 仓库三处同一 patch；各自备份 `Gomoku-v0_pt_v24b.py.bak_before_fastwin`）
- 新增模块级 `_fast_get_winner(b)`：numpy 四方向滑窗与（1=当前玩家, -1=对手），返回语义与 env.get_winner 一致
- 3 处调用点：`search()` 的 `self.winner[s]`、`_par_mcts()` 的 `agent.winner[s]`、`self_play()` 的 `winner`
- md5：v32 `76665fc4` → `55cb5672` ｜ farm/仓库 `f941967b` → `18ae634f`

**验证（0 mismatch）**
- i7：2000 随机局面 + 500 构造五连 + 150 局随机自对弈终局判定
- v32 与 M4 farm：各 800 随机局面
- decide(800 sims, 24 子中局)：17.5 s → 14.1 s；top3 概率逐位一致、落点相同

**生效**：本次**不重启** trainer；工兵每代重启时会载入新代码（下一个窗口起生效）。

---

## 2026-12-30 ｜ FPU（first play urgency）训练侧 + web 端同步适配

**训练侧（用户 2026-12-30 改，v32 上用 run.sh 启动，已生效）**
- `Gomoku-v0_pt_v24b.py`（v32 同份，md5 `f941967b…`）新增：
  - `GOMOKU_FPU = float(os.environ.get('GOMOKU_FPU', '0'))`（**import 时读一次**，成模块全局）
  - `reset_mcts()` 里 `self.node_v = {}`；叶子 predict 处 `self.node_v[s] = v`
  - `search()`：`q_eff = np.where(count[s]==0, node_v[s] − GOMOKU_FPU, q[s])` → 未访问子节点
    Q **不再是 0**，而是「父节点自己的 v − FPU」
  - `_par_mcts()` 同款：`np.where((c==0)&(vc==0), node_v[s] − GOMOKU_FPU, q_eff)`
- `run.sh`：`export GOMOKU_FPU="${GOMOKU_FPU:-0.2}"`（**默认开 0.2**；0=老行为）
- 备份：`~/v24d_m4_farm/Gomoku-v0_pt_v24b.py.bak_before_fpu`

**本次 web 适配**
- 仓库 `Gomoku-v0_pt_v24b.py` 从 87435 B（12-19 版）**同步到 v32/farm 最新**（99105 B, md5 `f941967b…`）
  → 同时带上 FPU/node_v/KL/MPS 兼容层；用前先跑过 `load_mod_for('v24d')` 冒烟
- `Gomoku-v0_pt_v24.py`（`v24|weights.pt` 默认权重走它）**补同款 FPU**：
  md5 `25a8118c` → `0d3016b2`（只有 FPU 那 4 处，不动其它）；备份 `/tmp/v24b_repo_before_fpu.py` 只挡 v24b，
  v24 的原版见 git HEAD
- `web/app.py`：顶部 `FPU = float(os.environ.setdefault('GOMOKU_FPU','0.2'))`（**必须在 load_mod_for 之前**，
  否则模块读到 0 默认）；`_traced_search(..., fpu=)`、`_parallel_mcts_steps(..., fpu=)` 加 FPU，
  在叶子记 `agent.node_v[s]=v`、UCB 前用 `q_eff`；`/api/mcts_viz` `/api/replay/analyze*` 收 `fpu`（默认=FPU）
- `web/static/mcts.html`：参数面板加 `FPU` 输入框（`#pFpu`，默认 0.2，`MCTS_DEFAULTS.fpu`），
  `getParams()`/`load()` 带上 → 配置预设/页面持久化自动含 fpu
- 对弈（`ai_move`→`mcts_move`→`agent.decide`）、棋力测评（`_agent_search`）走**模块自己的 `search()`**
  → 只要脚本有 FPU + env 默认 0.2，**无需改代码即生效**

**实测（同一局面：白方必败、黑 (7,4)-(7,7) 四连，400 sims）**
```
fpu=0.00  module / traced / par4+VL 三路一致：visited=213   top (7,3)12 (7,8)5
fpu=0.20  module / traced / par4+VL 三路一致：visited=3     top (7,3)249 (7,8)117 (11,13)33
fpu=0.50  module / traced / par4+VL 三路一致：visited=1     top (7,3)399
```
⇒ 三份实现（训练 use 的 search / /mcts 单线程 traced / 多线程并行+VL）FPU 语义完全一致；
FPU 把「必败局面乱试全场」压成「只研究最该挡的点」（0 → 0.2 时 visited 213 → 3）。

---

## 2026-11-28 08:20 ｜ λ 混合：vs = 0.4·qa + 0.6·z

**改了什么**
- `Gomoku-v0_pt_v24b.py`
  - 新增 `VALUE_QA_LAMBDA = float(os.environ.get('GOMOKU_QA_LAMBDA', '0.4'))`
  - `learn()` 里 `vs = np.where(isnan(qa), vz, λ*qa + (1-λ)*vz)`
- `run.sh`：`export GOMOKU_QA_LAMBDA=0.4` + 横幅一行
- md5：`Gomoku-v0_pt_v24b.py` `ad66d8df` → **`b3833fc1`**（run.sh 同步改）
- 备份：`Gomoku-v0_pt_v24b.py.bak_before_lambda`、`run.sh.bak_before_lambda`

**为什么**
- 纯 qa（λ=1）自举放大：空盘 V 从 +0.22 一路涨到 **+0.7505**（it139），
  而同一时期自对弈黑方胜率 62%→32%→21%，两者反向 ⇒ 说明闭环自闭、无从校准。
- 后果链：value 自信 ⇒ BAL3 的 `|V| ≤ 0.35`（VTH 不动）无法满足 ⇒
  弃局 0 → 487/348（通过率 100% → 17%/22%）⇒ 只有少数"温和开局"存活 ⇒
  首手塌缩（代138 E8×40、代139 H11×24）⇒ 白胜虚高 68%/79%。
- 用户 2026-11-28 拍板：**0.35 不能放宽**（放宽 = 黑方带优势开局 = 白方迟早崩），
  改 value 尺度而不是改判据。

**实测效果（改完 24 分钟内）**
- 离线试算（gen138~140，299 局/手序）：第 1 手标签 `+0.802` → **`+0.066`**；第 3 手 `+0.852` → **`+0.086`**
- 训练 140（池 503 局 = gen136~140，全量重标）：`value_loss 0.0566 → 0.2253`（正常，z 方差大）
- 空盘 V：it139 `+0.7502` → **it140 `+0.3138`**（probe 脚本与独立前向双测一致）
- 回到 it120~it131 的健康水平（0.22~0.33，那时弃局 100%、白胜 30~38%、均手 26）

**待观察**
- 代141~143 空盘 V 是否稳在 0.25~0.40（反弹 0.5+ ⇒ λ 要降到 0.3；掉到 <0.1 ⇒ 过头）
- 弃局是否回落到个位数（关键判据）
- 白胜是否从 66~79% 回落到 35~45%（真实水平）

---

## 2026-11-27 19:12 ｜ value 软标签（Q 标签）：vs = qa = Σπ·Q

**改了什么**
- `Gomoku-v0_pt_v24b.py`
  - 新增 `VALUE_QA = int(os.environ.get('GOMOKU_VALUE_QA', '0'))`（默认关）
  - 新增 `Agent.value_hat(observation)` → 根节点期望值 `Σπ(a)·Q(s,a)`，无搜索统计返回 NaN
  - `self_play` 的 trajectory 多存一列 `qa`（用**落子前**的 board/player 算）
  - `learn()`：`vs = np.where(isnan(qa), players*winner, qa)`
- `run.sh`：`export GOMOKU_VALUE_QA=1` + 横幅一行
- `run_quick.py`：cfg 加 `"value_qa"`（进 metadata）
- md5：`Gomoku-v0_pt_v24b.py` `fa2236ea` → **`ad66d8df`**
- 备份：`*.bak_before_qa`（主脚本 / run.sh / run_quick.py）

**为什么**
- 历史：v33(2026-09-05) 引入 `search_q`，v34/v35/v36 一路继承（v36 config 写死 `value_target='search_q'`）
- value 头输入是「局面 s」不含动作 a，用终局 z 当标签 = 让"局面"预测"本局结果"，
  输局里的好步也吃 −1、赢局里的坏步也吃 +1 ⇒ 信用分配噪声
- 为什么用 V̂=ΣπQ 而不是 Q(s,a_t)：温度 0.15 是采样、BAL3 还会覆盖第 3 手，
  被选中那手可能只访问几次甚至 count=0 ⇒ point 标签噪声大（v36 2026-09-14 同结论）

**实测效果**
- 冒烟：17 手样本 qa 非 NaN 100%，范围 [−0.968, 0.988]，符号严格随手序交替（视角正确）
- 标签性质：唯一值 2 个（±1）→ **117 个**（连续），标准差 1.000 → 0.823
- 逐代生效（回放池 5 代 ⇒ 软标签占比 20%→40%→60%→80%→100%）：
  `value_loss 0.2112 → 0.1330 → 0.1029 → 0.0983 → 0.0643`
- 做题（真实 37 题）：top3 82.5% → **86.5%**，名次 5.57 → **3.42**（软标签负责的指标）
- ⚠️ 副作用：|qa| 0.72 → 0.81、不确定局面 156 → 26 个、空盘 V 0.22 → 0.75（见上一条改动）

---

## 2026-11-26 17:17 ｜ BAL3_TOPK 50 → 30

- `run.sh`：`GOMOKU_BAL3_TOPK=30`
- 原因：50 时第 3 手会挑 policy 20~50 名的冷门手
- 效果：弃局 0~5/代（通过率 ~99%），无死锁；TOPK=20 会 2.5% 死锁，不可用

## 2026-11-26 12:30 ｜ 温度平台 0.01 → 0.15

- `Gomoku-v0_pt_v24b.py` 温度调度：0.5 / 0.3 / 0.2 / 之后 0.15 平台
- 原因：对齐 v36（0.01 时黑方威胁 +186% 而白方只 +63% ⇒ 白胜 43% → 27%）
- 效果：0.01 段（代79~83）白胜 24.0% → 0.15 段（代84~85）38.5%；均手持平 23.2
- 实测温度→采样：0.15 = 76% 走最优、89% 前 3、平均名次 1.76

## 2026-12-01 08:30 ｜ BAL3_TOPK 30 → 40（死锁救火）

- `run.sh`：`GOMOKU_BAL3_TOPK=30` → `40`，md5 前 `dd16be3fdb392b07d3249e09cdddb153` → 后 `0f4699de2b07784872e75e5cfaea6bfc`（备份 `.bak_before_top40`）
- **为什么**：代184 卡死。BAL3 连续 3 次不满足均衡 → 跳过该局，导致有效局数不足；
  6 工兵各 40 次尝试只产出 82/100 局，trainer `while True` 无超时，永久空等 2h45m。
- **重开量实证**：代181 2 次 / 182 17 / 183 5 / **184 559 次**（空盘 V 0.272 < 0.35 ⇒ 闸门激活）
- **top40 探针（it183 权重，6 个真实第3手前局面）**：
  每个局面 top40 内通过 |V|≤0.35 的手数 = 5 / 5 / 0 / 7 / 6 / 2；
  最小过检名次 = 31 / 25 / - / 23 / 29 / 28
  ⇒ TOPK=30 时只有 4/6 局面有解；放宽到 40 后有 5/6（仍有 1 个局面 top40 内无解）
- **预期**：弃局率显著下降；残留风险=仍有局面无均衡手，靠 TRIES=3 采样逃逸
- **待办（未实施）**：trainer 等待循环加超时 + 跳过局从 expected 扣除；`GOMOKU_MAX_GAMES` 40→60 兜底
## 2026-12-06 02:40 ｜ 加「KL 自适应学习率」（移植 junxiaosong v4 的 PPO 式控制）

- 文件：`Gomoku-v0_pt_v24b.py`，md5 前 `c5b8fd3afd1b847edfabc722094e5754` → 后 `2accdc204b97bb2ed65ae648839103bd`
- 备份：`Gomoku-v0_pt_v24b.py.bak_before_kl_20261206`
- 补丁脚本：`~/pk_v24c/patch_kl_lr_v2.py`（8 处锚点，全部断言命中）

**为什么**：每代 32 个 batch × 512 样本，一口气训完、中间不做任何检查。实测相邻两代权重的
policy KL ≈ 0.17（it205→it257，均值 0.176 / σ 0.054），是 junxiaosong v4 目标值 0.02 的 8~9 倍。
内部白胜率长期 37.6% 但每代 σ 14pp、相邻代相关 r = −0.04（无记忆）—— 表现为「每代重新掷骰子」。

**改了什么**（三条，与用户确认一致）：
1. `learn()` 每个 batch 前后各做一次 **eval 模式**前向，量 `KL(更新前 ‖ 更新后)`，累计到 `kl_gen`
2. 累计 KL > 0.08（= `kl_targ*4`，按 v4 的硬早停比例）→ 提前结束本代 batch 循环
3. 累计 KL > 0.04 → `lr_multiplier /= 1.5`（下限 0.1）；< 0.01 → `×1.5`（上限 10）；
   落盘 `~/v24d_m4/lr_multiplier.json`，重启自动恢复（对应 v4 的 `--init_lr_multiplier`）

**新增日志**（每代一行）：
`训练 N: 学习完成 ... kl=0.0412 batches=17/32 lr_mult=0.667`
早停时另有：`KL 早停: 累计 0.0812 > 0.08, 本代只做 18/32 个 batch`

**关键坑（已踩过并修正）**：KL 的 old/new 两次前向**必须都在 eval 模式**。
第一版用训练前向的输出当 old（train 模式，BN 用批统计量），与 eval 模式的 new 混用，
单 batch 假 KL = 0.85；诊断脚本 `~/pk_v24c/diag_kl.py` 证明 BN 只贡献 −0.05，真正的差异来自模式混用。

**开关**：`GOMOKU_KL=0` 可整体关掉（回退到纯固定 lr 行为，代码保留但不量 KL）。
状态文件路径可用 `GOMOKU_LR_STATE` 覆盖（冒烟测试用 /tmp 避免污染）。

**预期**：每代有效 batch 数降到 ~8~18（取决于实测 per-batch KL），lr 会按 KL 反馈下探，
内部白胜率的代间震荡（σ 14pp）应显著收窄。

**待观察**：① 实测 per-batch KL 到底是多少（冒烟里 60 局样本不可信）；
② 早停是否过严导致学不动（看 loss 是否停滞）；③ lr_multiplier 会不会一路掉到 0.1 地板。

### 2026-12-06 02:35 补充：v2 → v3（首跑即暴露两个问题，已修）

- 文件 md5 从 2accdc20... 改到 e8a59408c5aba47d0d77e5faadb5ea28，备份 .bak_kl_v2
- **问题1（严重）**：实测单个 batch 的 KL 约 0.72~0.84，远高于 v4 的 0.02 量级，
  0.08 早停线一上来就把 32 个 batch 砍到 1 个（代272 只训了 1/32 的量）。
  ⇒ 阈值改为环境变量，默认观察模式（GOMOKU_KL_STOP=999 / KL_HI=999 / KL_LO=-1），
  先跑 1~2 代拿到分布再定线。
- **问题2**：早停 break 写在 losses.append 之前 ⇒ 代272 日志 policy_loss=0.0000 value_loss=0.0000。
  ⇒ 已改成先记 loss 再量 KL。
- 新增：每代日志带前 12 个 batch 的 KL 序列（每batch=0.72,0.68,...）
- **待查的矛盾**：盘上 checkpoint 的逐代 KL 实测 0.17（32 步累计），而训练内单 batch 就 0.72。
  两者差 4 倍以上，说明「训练内 batch-KL」不等于「对外行为漂移」，
  必须先解释清楚，否则这个信号不能直接拿来当控制量。
- ⚠️ 代272 权重只有 1/32 的训练量（欠训练），已记录，分析时注意剔除或标注。

### 2026-12-06 04:03 ｜ 修「等待工兵」永久空等（12-01 CHANGELOG 的待办，今天踩了）

- 文件 md5 e8a59408... -> 64faa1d7e2058a84ebbf350b35249df8，备份 .bak_before_stall_timeout
- **现象**：代273 BAL3 反复「连续不满足均衡，跳过」，工兵0/1/3 到局39 被跳过，
  最终只产出 98/100 局；6 个工兵 CPU 全部 0%、队列空，trainer 在 while True 里空等
  （03:43 起卡死 20 分钟）。
- **修法**：等待循环加停滞检测——连续 GOMOKU_STALL_TIMEOUT（默认 600s）没有新增局，
  就打印 WARNING 并带现有数据继续；动态模式同样写 stop 文件收尾工兵。
- **影响**：代273 用 98 局训练（少 2 局，占比 2%，可接受）。
- 教训：BAL3 弃局 + 工兵单兵上限 40 局 + trainer 无超时，三个设计叠加会死锁。

---

## 2026-12-19 ｜ 搜索平局按 prior（uctie）：修白方主变深处走 A15

- 文件：`Gomoku-v0_pt_v24b.py`（M4 运行版）md5 `64faa1d7` → **`bc696c94`**；
  通用版 `Gomoku-v0_pt_v24b.py` md5 `b3833fc1` → **`e6426f69`**
- 备份：`*.bak_before_uctie_20261219`（三处：~/v24d_m4/、repo 两份）
- 补丁脚本：/tmp/apply_uctie.py（4 处锚点断言命中，ast.parse 通过）

**改了什么（两处，都是“打平时选谁”，不动搜索预算）**
1. `decide()` 贪心分支（`temperature <= 1e-2 or greedy`）：`np.argmax(prob)` → 并列时按 `policy[s]` 的 prior 取最大
2. `search()` UCB 选择：`np.nanargmax(ub)` → 并列时按 prior 取最大

**为什么**
- L37 残局白方 28 手走了 A15（prior 0.000、价值 −0.99）：根因是「未访问 q=0 比已访问 −0.99 好看」
  → 800 sims 摊平到 198 个点（多数 1 次访问）→ 并列 → `np.argmax` 取索引 0 = (0,0) = A15
- 用户 2026-12-19 拍板：不上 qinit（会把 唯一手 q69 从 PASS 翻 FAIL），只用这个保守方案

**实测（it476，800 sims）**
- 全树 A15 访问：24 子 45 → **7** ｜ 27 子 244 → **7** ｜ 唯一手 q69 43 → **4**；24 子根级 3 → 0
- 4 题：q69 PASS 0.573 → 0.594 ｜ q75 0.392 → 0.404 ｜ q76 0.716 → 0.723 ｜ q77 FAIL 0.036 (原 0.038)
- probe_search_quality（8 个中盘局面）：访问熵 2.01 → 1.90 ｜ top1 0.51 → 0.57 ｜ 节点 87 → 110 ｜ 深度 7.5 → 7.5

**副作用**
- 训练自对弈温度调度最低 0.05（> 1e-2）⇒ `decide` 贪心分支不触发，训练路径只走 UCB 平局这条
- 只在“完全并列”时生效；没并列时行为一字不变（4 题回归一致可证）

**生效**：需重启训练进程（当前进程加载的是旧模块）；本轮跑到 500 代后新代码自然生效
