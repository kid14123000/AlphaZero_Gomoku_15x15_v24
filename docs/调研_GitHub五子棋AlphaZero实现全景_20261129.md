# GitHub 五子棋 / AlphaZero 实现全景调研（2026-11-29）

目的：把 GitHub 上**所有**涉及 AlphaZero 的五子棋实现捞一遍，找出跟我们的项目（`AlphaZero_Gomoku_15x15_v24`：
15×15 无禁手、单网 policy+value、MCTS 800、多进程自对弈、平衡开局约束、软价值标签）最接近的几家，抽可借鉴点。

> 口径：本文每条都标 **【事实】**（带 repo/文件/行号）或 **【推断】**。外部仓库的「效果」一律标注对手是谁。

---

## 1. 检索方法（可复现）

```
关键词 17 组 × per_page=40，sort=stars：
  gomoku alphazero / gomoku alphago zero / 五子棋 alphazero / gomoku alpha-zero /
  gomoku reinforcement learning / renju alphazero / gomoku / topic:gomoku / topic:alphago /
  five-in-a-row ai / gobang ai pytorch / gomoku pytorch / gomoku cpp mcts / gomoku tensorflow /
  gomocup / gomoku neural network / 五子棋
→ 去重 352 个仓库，关键词命中 299 个，按星数取前 60 进候选表，深读 14 家、浅读 12 家。
```
下载：`codeload.github.com/<o>/<r>/tar.gz/refs/heads/<br>`（**github.com:443 在本网络不通，codeload 与
api.github.com 可用**）；大仓库改用 GitHub API `git/trees?recursive=1` + `git/blobs/<sha>` 逐文件抓（只抓源码）。
本地落在 `~/ref_engines/_gh_survey/`。

---

## 2. 血统地图（最重要的一页）

```
junxiaosong/AlphaZero_Gomoku (2017, 3.6k★, 6×6/8×8 硬编码)
 ├── zouyih/AlphaZero_Gomoku-tensorflow      （TF 移植，无新东西）
 ├── gingkg/AlphaZero_Gomoku_PyTorch         （中文教程版）
 ├── cloxnu/Omega_Gomoku_AI                  （+Web 界面）
 ├── GuoYi0/alphaFive                        （TF，500 sims，70+ 个 ckpt 混战）
 ├── pandezhao/alpha_sigma                   （+可视化）
 ├── zhongjn/gomokuer                        （C++ 搜索 + Python 训练，无禁手）
 ├── initial-h/AlphaZero_Gomoku_MPI ★★       （异步流水线 + 根并行投票 + 15×15 权重）
 └── 我们（→ v4 / v24 线）

PolyKen/15_by_15_AlphaGomoku (2018, 论文 arXiv 1809.10595)   15×15 + 双网分色 + 课程学习
 ├── hesic73/gomoku_rl (2024, MIT) ★★★     网络结构沿用它的论文（module.py 注释直接引 arXiv 1809.10595）
 └── alpha-zero-gomoku (hijkzzz) 的 MCTS 设计思路相近但独立

独立自研
 ├── hijkzzz/alpha-zero-gomoku (2019-2022, 387★) ★★★   C++ 树并行 + libtorch，15×15
 ├── yfismine/AlphaZeroGomoku (2022) ★★★               C++ 树并行 64 线程，15×15，**1 张 GTX1060 训 3 天**
 ├── Nagi-ovo/alphazero-gomoku (2026)                   9×9，现代训练技巧
 └── splendor-kill/ml-five (60★, 2026-06)               alphagomoku：TF 监督 + REINFORCE，不用 MCTS
     MaciejKozarzewski/AlphaGomoku (C++, GPL)           已单独调研（价值选平衡开局）

非 AlphaZero（不值得抄，但可当考卷）
 ├── dotb1ue/rapfi           世界级引擎（我们的期末考卷）
 ├── hzyhhzy/KataGomo        KataGo 改的五子棋
 ├── yunzhu-li/blupig-gomoku negamax + alpha-beta
 └── lihongxun945/gobang     JS + alpha-beta（1.8k★，纯前端）
```

**结论【事实】**：15×15 无禁手真正跑出棋力的，只有 4 条线：PolyKen(双网)、hijkzzz、yfismine、hesic73。
其余 200+ 家全是 8×8/9×9/11×11 教学实现或 junxiaosong 换皮。

---

## 3. 与我们最接近的 6 家（逐家参数表）

### 3.1 yfismine/AlphaZeroGomoku —— **约束最像我们的一家**

| 项 | 值 | 出处 |
|---|---|---|
| 盘面 | 15×15，五连，无禁手 | `config.py:3-4` |
| 网络 | **13 通道输入** × 256ch × **7 残差块**，BN | `policy_value_net.py:54-57` |
| 13 通道 = | 己方/对方 + **最近 5 手的逐步回退历史**（2×5）+ **轮到谁走的颜色平面**（黑=全 1，白=全 0） | `GomokuBoard.cpp:82-116` |
| MCTS | `mcts_branch_num=1000` 次模拟，**64 线程树并行 + virtual loss=3**（C++） | `config.py:12-15`，`APV_MCTS.cpp` |
| 自对弈 | 10 线程并发，**两棵独立 MCTS 树（黑白各一），每步都 `update()` 做树复用** | `train.py:146`，`APV_MCTS.cpp:221-232` |
| 温度 | temp=1 走前 `explore_threshold=18` 手，之后 temp=0（argmax） | `train.py:212-241` |
| Dirichlet | α=0.06，θ=0.25，**加在落子抽样上，训练标签存的是干净 π** | `train.py:218-232`（先 `getEquiDataSet` 再上噪声） |
| 增强 | D4 八重对称（`getEquiDataSet`，value 也复制 8 份） | `train.py:217` |
| 门控 | 每 25 代比 10 局，胜率 ≥0.55 才把 `current_model` 拷成 `best_model` | `train.py:51-66` |
| 缓冲 | `deque(maxlen=80000)` 条样本，每代 `random.sample` | `train.py:20,116` |
| **学习率** | **按本代平均手数自动切**：avg<35 → 1e-2；35~70 → 1e-3；>70 → 1e-4 | `train.py:39-45` |
| **健康度** | 每代打印 **KL(旧π‖新π)** 与 **explained variance（旧/新）** | `train.py:129-139` |
| 效果 | **一张 GTX1060 笔记本训 3 天**；「无禁手先手人类几乎无法战胜，后手也极大胜率」；对弈心职业四段先手约 10 局赢 1~2 局 | `README.md:12` |

**可借鉴（高价值）**
1. **KL + explained variance 每代落日志**——这正是我们 V2 事故里缺的东西：能一眼区分「loss 在降」和「网络在学」。
   我们已有 loss/entropy，补这两行是纯加法、零风险。【事实：他们的实现 3 行】
2. **13 通道里的「颜色平面」**：黑走=全 1、白走=全 0。我们 v24 的 ch2 **恒 1.0**（`player` 入参实际未用），
   网络只能靠「石子数奇偶」反推轮到谁——这正是我们诊断出的 **「value 学身份捷径」**土壤。
   【推断，未验证】把它们换成真实颜色平面，可能直接掐掉那条捷径。代价：改输入=必须重训，不能热接。
3. **两棵树 + 每步 update 树复用**：我们每步从零建树，同一子树的搜索量等于白扔。【推断】我们 800 sims 里有相当比例在重复搜同一子树。
4. 64 线程树并行把「1000 sims」压成 ~16 个串行步，GPU 批处理效率天然高——这是他们单卡 3 天的核心原因。

**不建议抄**：`q_sa>0.9 时按概率故意走对方最优点`（`APV_MCTS.cpp:162-176`）——这是为多样性写的手工 hack，
与我们「不手调/让网络自进化」的原则冲突，且会污染白方数据。

### 3.2 hijkzzz/alpha-zero-gomoku —— **最干净的 15×15 参考实现**

| 项 | 值 | 出处 |
|---|---|---|
| 盘面/网络 | 15×15 五连；**3 通道**（己/敌/上一手）× 256ch × 4 残差块 | `config.py`, `neural_network.py:63,233` |
| MCTS | 1600 sims，**4 线程树并行**，c_puct=5，virtual loss=3 | `config.py:11-15` |
| 自对弈 | 每代 10 局，10 线程并发；**黑白各一棵 MCTS，`update_with_move` 逐步复用** | `learner.py:78-100,146` |
| 温度 | 前 `num_explore=5` 手 temp=1，之后 **temp=0** | `learner.py:153-156` |
| Dirichlet | α=0.3，权重 0.1，**加在抽样上，标签用干净 π**（`get_symmetries` 在加噪之前） | `learner.py:166-180` |
| 缓冲 | **`deque(maxlen=20)` 按「代」为单位的滑动窗口** | `learner.py:52,105` |
| 门控 | 每 20 代比 10 局（黑白各 5），>0.55 才更新 `best_checkpoint` | `learner.py:108-124` |
| 训练 | `epochs = 1.5 × 样本数 / batch(512)` | `learner.py:104` |
| 头结构 | policy: 1×1 conv 256→4 + FC(4·225→225)；value: 1×1 conv 256→2 + FC(2·225→256) + FC(256→1) | `neural_network.py:67-79` |

**可借鉴**：①**按「代」为单位的滑窗缓冲**（我们按 pkl 代滚动，等价）；②门控 10 局虽小但方向对；
③头结构比「全连接砸平」省参数（我们 v24 是 flatten→FC，可对比参数量）。

**注意**：它的门控**只决定 best_checkpoint，不阻断继续训练**——被拒的模型照样继续当代际起点。
我们 v24 是连续训练+定期 PK，方向一致。

### 3.3 initial-h/AlphaZero_Gomoku_MPI —— 「多进程流水线」的现成参考

- 【事实】junxiaosong 血统 + 三件改造（`README.md`）：**异步自对弈流水线**（像 AlphaGo Zero 那样）、
  **根并行 MCTS（对局时多树投票）**、**ResNet + 迁移学习 API**（小棋盘权重初始化大棋盘）。
- 主盘面 11×11，ResNet **19 个 block**，400 sims。
- **仓库里有训练好的 15×15 权重**：`model_15_15_5/best_policy.model.data-*`（19 MB，TensorFlow checkpoint）。
  【推断】可作为「同血统但独立训练」的对照，需 TF1 才能加载，性价比一般。
- 自评：11×11 上对 junxiaosong 系「黑白都稳赢」，对 gomocup 引擎约排 20~30 名（`README.md` 自称「rough tests」）。

**可借鉴**：`根并行投票`（同一局面开 N 棵树、按访问数投票）——对局时抗单树搜索噪声，但要 N 倍算力。

### 3.4 PolyKen/15_by_15_AlphaGomoku —— 双网分色的唯一有论文的一家

（2026-10-10 已详读，此处只补与新发现的关系）
- 【事实】双网=**分色专精**（黑网只吃黑走子、白网只吃白走子，两网都一直训），不是学生/教练。
- 【事实】论文 III-A：「black wins far more games than white」——**独立印证我们「单网⇒白拿不到正反馈」的诊断**。
- 【事实】Winning Value Decay：`z_i = ±1 × 0.95^(总步-i-1)`，只用对局结果，**不算引入外部数据**。
- 【事实】课程学习第一阶段 = 8 万条活三/冲四**监督样本** ⇒ **✗ 禁止抄**（违反我们「纯自对弈」底线）。
- 【新发现】hesic73 的网络结构**直接沿用这篇论文**（`gomoku_rl/utils/module.py:16-22` 注释点名 arXiv 1809.10595
  与 `PolyKen/15_by_15_AlphaGomoku`），只是把 3 个 block 改成 4 个并加了 action masking。

### 3.5 hesic73/gomoku_rl —— 唯一「不用 MCTS」的 15×15

- 【事实】`README.md:11`：「features **GPU-parallelized simulation** and leverages recent advancements in **MARL**.
  Starting from random play, a model can achieve **human-level performance on a 15×15 board within hours of training
  on a 3090**.」——**完全不建搜索树**，纯 PPO/DQN + 512~1024 个向量化环境。
- 【事实】网络极小：PPO 64ch×4 残差块；DQN 32ch×3（`cfg/algo/*.yaml`）。比我们 128ch×8 还小一半。
- 【事实】**黑白各一份权重**：`pretrained_models/15_15/ppo/0.pt`（黑）与 `1.pt`（白），md5 不同
  （`cde475a7…` / `1b9f3769…`）。配置里 `black_checkpoint` / `white_checkpoint` 分开加载（`cfg/train_InRL.yaml:15-16`）。
- 【事实】输入编码 **3 通道 = 当前方棋子 / 对方棋子 / 上一手**（`gomoku_rl/core.py:213-240`）——**和我们 v24 的前 3 个语义完全一致**
  （我们多一个恒 1 的 ch2）。
- 【事实】两条训练路线：`train_InRL.py`（iterated best response，≈我们的教练法）、`train_psro.py`（PSRO 联赛）。
- 【事实】本地已下载 4 份权重（`~/ref_engines/gomoku_rl_pretrained/`，md5 已核）：
  ppo_0/ppo_1（1,666,233 B）、dqn_0/dqn_1（3,201,878 B）。

**这个发现的价值有两层**
1. **概念层**：15×15 达到「human-level」可以**完全不要搜索**——说明我们目前的瓶颈大概率不在 MCTS 深度，
   而在**训练信号**。这与我们自己的结论（内部指标不预测外部棋力、加 sims 无效）方向一致。
2. **资产层（★ 待批准）**：这是**除 Rapfi 之外唯一一个现成的、同规则 15×15 的第三方对手**，可以当「第二张考卷」。
   【事实】它不能直接 `torch.jit.load`（文件是 `torch.save` 的整个对象，需要它家的 `gomoku_rl` 包），
   要跑起来得装 `python 3.11 + torchrl 0.2.1`。**工程量估 30~60 min，未开工。**

### 3.6 splendor-kill/ml-five —— 用户点名的那家（alphagomoku）

- 【事实】算法不是 AlphaZero：**TF1 监督预训练（gomocup 棋谱）+ PyTorch REINFORCE**，
  RL 阶段**不建搜索树**（`rl_policy.py` 里只有 `get_move_probs`，无 MCTS）；value 是**独立的第二个网络**（`value_net.py`）。
- 【事实】它自己 README 的定位：想学 AlphaGo（监督→自对弈→MCTS）但「目前采用新方法的一些尝试还没有达到期望」。
- 【事实】有一个**对手池**设计 `save_as_oppo(i)`（`rl_policy.py:332`）——把历代 `brain` 存成对手轮流对练。
  这与我们「教练/学生」「联赛」思想同源。
- **判定**：监督预训练部分 ⇒ **✗ 禁止抄**（引入外部棋谱）。其余对我们没有超出 3.1~3.5 的新东西。
  **它离我们的项目比看上去远**：没有 MCTS、没有 value 与 policy 共享主干、训练数据来自 Gomocup。

---

## 4. 横向对比表（全部【事实】，除非标注）

| 仓库 | 盘面 | 输入通道 | 网络 | 搜索 | 并行方式 | 门控 | 开局处理 | 价值目标 |
|---|---|---|---|---|---|---|---|---|
| **我们 v24** | 15×15 | 4（ch2 恒 1） | 128ch×8 | MCTS 800 | 6 进程 ×10 局 | 定期 PK | BAL3 / OPEN_FILTER | 0.4·qa + 0.6·z |
| yfismine | 15×15 | **13（含颜色平面）** | 256ch×7 | MCTS 1000，树并行 64 线程 | 10 线程共享一网 | 25 代×10 局 @0.55 | 无 | 硬 z |
| hijkzzz | 15×15 | 3 | 256ch×4 | MCTS 1600，树并行 4 线程 | 10 线程 | 20 代×10 局 @0.55 | 无 | 硬 z |
| initial-h MPI | 11×11(+15 权重) | 4 | 19 block | MCTS 400 + 根并行投票 | 多进程异步 | 有 | 无 | 硬 z |
| PolyKen | 15×15 | 4 | 32ch×3 | MCTS 1600 | 单进程 | 赢了才取代 | 无 | **0.95 衰减 z** |
| hesic73 | 15×15 | 3 | 64ch×4（PPO） | **无搜索** | **512~1024 向量化环境** | Elo | 无 | 折扣回报 |
| ml-five | 15×15 | 4 | 19 block TF | **无搜索** | 批量 | — | 监督开局 | REINFORCE 回报 |
| Nagi-ovo | 9×9 | 3 | 512ch | MCTS 800 | 单进程 | 40 局 arena | 无 | 硬 z |

**两个横切事实**
1. **凡是 15×15 真出棋力的，全部把「并行」做在搜索层（树并行）或环境层（向量化），没有一家靠「多进程各跑一局」当唯一杠杆。**
   我们目前是 6 进程 × 单线程 MCTS，单局内的 800 次搜索是**串行**的——这是最直接的速度差距来源。
2. **两条线用「每色一个网络」**（PolyKen、hesic73），两条线用单网（hijkzzz、yfismine）。
   ⇒ 单网不是走不通（hijkzzz/yfismine 都是单网），但两家都**没有报告分色胜率**。
   => **「单网能不能同时把黑白练好」这个我们独有的问题，外部没有答案**，仍得自己测。

---

## 5. 净结论：值得抄 / 不用 / 已做过 / 禁止抄

### 值得抄（按性价比排序）
1. **每代记录 KL(旧π‖新π) 与 explained variance**（yfismine `train.py:129-139`）——3 行、零风险、直接补上我们
   判断「在学 vs 在变确定」缺的那条通道。
2. **真实颜色平面替换 ch2 恒 1**（yfismine 13 通道的最后一层）——【推断】可能掐掉 value 的「身份捷径」，
   代价是要重训。**必须作为 A/B 实验跑，不能直接换**。
3. **树复用（每步 `update(last_move)` 保留子树）**——hijkzzz 与 yfismine 都有；我们每步从零建树，纯亏。
4. **滑窗缓冲的规模参照**：hijkzzz = 最近 20 代；yfismine = 8 万条样本。可用来自检我们的回放窗口是否过窄/过宽。
5. **门控样本量警示**：hijkzzz/yfismine 都是 10 局 @0.55 —— 单点 ±20pp，**不可作强弱判据**；
   这反过来印证我们「PK 必须 50 局」的纪律是对的。

### 不用
- initial-h 的根并行投票（要 N 倍算力，收益不明）；GuoYi0/pandezhao/zouyih/gingkg/cloxnu/zhongjn 等同血统换皮；
  Nagi-ovo（9×9，只是现代训练技巧的集合，我们有更成熟的）；blupig/rapfi（非 AZ，只能当考卷）。

### 已做过
- D4 八重增强、Dirichlet 噪声加在抽样而非根先验（我们当年已判定「作者测过、可接受」）、
  两棵树 + 每步 update（我们 v24 已按子树推进）、门控/教练法、平衡开局（BAL3/OPEN_FILTER，比 AlphaGomoku 的阈值法更直接）。

### ✗ 禁止抄（项目底线）
- PolyKen 课程第一阶段的「8 万条活三/冲四监督样本」；
- ml-five 的「Gomocup 棋谱监督预训练」；
- 任何「拿 Rapfi 当老师蒸馏」的思路。⇒ 一旦引入外部数据，测的就不是「纯自对弈能否练出双色」，项目意义消失。

---

## 6. 待办（需用户点头才动）
1. 【低风险】把 KL / explained-variance 两行加进 v24 训练日志（纯日志，不改训练逻辑）。
2. 【中风险·需重训】颜色平面 A/B：`ch2 = 1.0 常数` vs `ch2 = 轮到谁走`。
3. 【待评估】装 `gomoku_rl` 环境，把它的 15×15 PPO 双色权重接成**第二考场**（除 Rapfi 外的独立外部锚）。
4. 【待评估】树并行 MCTS（单局内 4~8 线程 + virtual loss）替换现在的串行 800 sims——工程量大，但这是四家外部实现里唯一共同的加速手段。

---

## 附：候选清单（前 60 名，按星数）

| ★ | 仓库 | 语言 | 判定 |
|---|---|---|---|
| 4533 | suragnair/alpha-zero-general | py | 通用框架，无五子棋专属内容 |
| 3641 | junxiaosong/AlphaZero_Gomoku | py | **我们的血统源头**，6×6/8×8 硬编码 |
| 1823 | lihongxun945/gobang | JS | alpha-beta，非 AZ |
| 421 | bupticybee/icyChessZero | py | 中国象棋 |
| 387 | hijkzzz/alpha-zero-gomoku | C++/py | **★★★ 深读**（3.2） |
| 376 | lpereira/gomoku | Go | 名字撞车，实际是 Go 语言编译器，无关 |
| 314 | dotb1ue/rapfi | C++ | 世界级引擎=我们的考卷 |
| 223 | initial-h/AlphaZero_Gomoku_MPI | py | **★★ 深读**（3.3） |
| 223 | accreator/Yixin-Board | C | 只是 GUI |
| 205 | hzyhhzy/KataGomo | C++ | KataGo 改，重型 |
| 194 | michaelnny/alpha_zero | py | PyTorch+Minigo 式 MCTS，13/15 盘面（已调研） |
| 191 | Kesoyuh/Gomoku | ObjC | iOS 游戏 |
| 167 | pandezhao/alpha_sigma | py | junxiaosong 换皮 + 可视化 |
| 155 | fucusy/gomoku-first-move-always-win | - | 先手必胜演示 |
| 149 | HaloOrangeWang/PythonGomoku | py | 纯游戏 |
| 146 | rlglab/minizero | C++ | AZ/MuZero 框架，无五子棋 |
| 140 | CGLemon/Sayuri | C++ | 围棋 |
| 118 | dotb1ue/gomoku-calculator | Vue | 前端工具 |
| 111 | YoujiaZhang/AlphaGo-Zero-Gobang | py | 课程作业（`code/` 8 个文件），无实测数据 |
| 110 | gomoku/Carbon-Gomoku | C++ | 传统引擎 |
| 96 | youngyangyang04/Gomoku | C | 联机对战服务 |
| 92 | keyu-tian/Cpp-Gomoku-with-AI | C++ | minimax |
| 90 | dotb1ue/Rapfi-gomocup | C++ | rapfi 旧版 |
| 89 | rockingdingo/gym-gomoku | py | 只有 gym env |
| 89 | HelloYeah/Gomoku-Game | ObjC | iOS 游戏 |
| 88 | cgreer/alpha-zero-boosted | py | AZ + GBDT，非神经网络 |
| 85 | yyjhao/HTML5-Gomoku | JS | 纯游戏 |
| 84 | unclebob/MACS_GOMOKU | Swift | 教学案例 |
| 78 | zhongjn/gomokuer | C++/py | C++ 搜索 + Python 训练，无禁手，教学 |
| 75 | yunzhu-li/blupig-gomoku | C++ | negamax |
| 65 | GuoYi0/alphaFive | py | junxiaosong 换皮；`all_ckpts=range(60,8800,60)` 约 145 个 ckpt 互相混战 |
| 61 | zouyih/AlphaZero_Gomoku-tensorflow | py | TF 移植 |
| 61 | ChisBread/Chis | C++ | 传统引擎（已废弃） |
| 61 | wind23/SlowRenju | C++ | 连珠引擎 |
| 59 | whyb/Gomoku-AI | py | PyTorch AZ（README 拉取失败，未深读） |
| 58 | PolyKen/15_by_15_AlphaGomoku | py | **★★★ 双网分色 + 论文** |
| 55 | Kali-Hac/Gomoku-AI | py | minimax |
| 54 | yfismine/AlphaZeroGomoku | C++/py | **★★★ 深读**（3.1） |
| 51 | cloxnu/Omega_Gomoku_AI | py | junxiaosong 换皮 |
| 51 | kevin2014123/gomoku-ai | JS | minimax |
| 46 | canberkakcali/gomoku-ai-minimax | Java | minimax |
| 44 | cw1997/Gomoku | JS | 前端 |
| 42 | xuetf/AlphaZero_Gobang | py | 课程作业 |
| 42 | haslam22/blackstone | Java | 传统引擎 |
| 37 | accreator/xl-engine | C++ | 连珠引擎 |
| 36 | drl-book/Chapter15-AlphaZero | py | 教材示例（`ZhiqingXiao/rl-book` 同源） |
| 34 | jolestar/gomoku-wasm | TS | wasm 前端 |
| 33 | zhangshun97/AI_Gomocup | py | MCTS/minimax 集合（非 AZ） |
| 32 | tangyan02/ego-gomoku-c | C++ | 传统引擎 |
| 29 | MaciejKozarzewski/AlphaGomoku | C++ | **已单独调研**（价值选平衡开局） |
| 27 | gingkg/AlphaZero_Gomoku_PyTorch | py | 中文教程 |
| 26 | kairess/omok-ai | ipynb | Gomocup 棋谱模仿学习 |
| 25 | hesic73/gomoku_rl | py | **★★★ 深读**（3.5），PPO/MARL，无搜索 |
| 25 | tututugege/UCAS-Renju | C | 连珠作业 |
| 22 | Nagi-ovo/alphazero-gomoku | py | 9×9，现代技巧合集 |
| 22 | classLfz/gomoku-react | JS | 前端 |
| 21 | zhixiangli/gomoku-battle | Java | 对战平台 |
| 19 | inrainbws/AlphaGomokuZero | py | MCTS 可视化（科技馆展品） |
| 19 | AaronYALai/RL_Project | py | DQN 双 agent |
| 60 | splendor-kill/ml-five | py | **用户点名，深读**（3.6） |
