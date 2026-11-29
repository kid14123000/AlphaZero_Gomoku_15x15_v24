# 调研：AlphaGomoku 的「用 value 筛平衡开局」是怎么来的、为什么定成这样、效果如何

> 调研方式：全部通过 **GitHub API** 拉取（本地 `~/ref_engines/AlphaGomoku` 是 depth-1 浅克隆，
> 只有 1 个提交、拿不到历史）。外部赛事结果来自 gomocup.org。
> 日期 2026-11-29。仓库：`MaciejKozarzewski/AlphaGomoku`（GPL-3.0，29★，2019-04-21 建，
> 最后推送 2026-06-10，C++ 约 4.7 万行 234 个源文件）。
>
> **证据分级**：本文把「代码/提交里能读到的事实」与「我基于这些事实的推断」严格分开写。

---

## 0. 一句话结论

> 平衡开局这套东西**不是一个一次性设计，而是 3 个月内迭代 5 次、最后停在「阈值 + 候选池 +
> 失败计数自适应放宽」**；作者没有留下任何量化消融记录（仓库里没有训练日志/实验数据），
> 所以「效果」只能从两处间接证据看：**这套逻辑从 2024-03 之后 2 年多没再改过**，
> 以及**引擎在 Gomocup 上长期保持前三（caro 组两连冠）**。

---

## 1. 五个迭代版本（API `commits?path=src/selfplay/OpeningGenerator.cpp` 全量 12 条）

| 日期 | commit | 提交信息 | 平衡筛选逻辑 |
|---|---|---|---|
| 2023-01-26 | `e97076a` | Added opening generator | **完全没有 value 筛选**。只判断「走到 `desired_length` 就收」，过程中调用 solver 的 `mustDefend()` 等防守逻辑 |
| 2023-02-06 | `94f1f65` | Fixed evaluation games | 引入**硬阈值**：`fabs(V − 0.5) < 0.1f` 才收 |
| 2023-03-09 | `257c43d` | Minor fixes | 改成**只留整批里最均衡的那一个**（`most_balanced` / `best`），一批只出一个开局 |
| 2023-03-16 | `62b815c` | Changed how openings are generated | **推翻上一版**：改回阈值筛选，但阈值可自适应放宽 —— `balance < 0.05f + 0.01f * trials`，达标进池并 `trials=0`，不达标 `trials++`。同时把阈值 0.1 → **0.05 收紧一半** |
| 2023-04-22 | `e155fab` | Refactored dataset, sampling and training | 阈值 **0.05 → 0.1**（放宽一倍），定为最终值 |
| 2024-03-07 | `80a1ab5` | Finished changes in search | 只是被搜索重构顺带改动，**平衡逻辑未变**；此后至今（2 年 8 个月）未再动 |

### 1.1 值得注意的一点：「只留最优」只活了 7 天

`62b815c` 的 diff 明确删掉了这段：

```diff
-        float most_balanced = 1.0f;
-        std::vector<Move> best;
         ...
-                if (balance < most_balanced)
-                {
-                    most_balanced = balance;
-                    best = iter->moves;
-                }
+                if (balance < (0.05f + 0.01f * trials))
+                {
+                    completed_openings.push_back(iter->moves);
+                    trials = 0;
+                }
+                else
+                    trials++;
         ...
-        if (most_balanced != 1.0f)
-            completed_openings.push_back(best);
```

即：**「批内选优」→ 全部丢弃重抽**（2023-03-09 → 03-16 共 7 天）。这是全过程中唯一一次
「减少产出」的尝试，也是唯一一次被快速回滚的设计。

---

## 2. 最终方案的完整细节（当前代码，全部有行号可查）

### 2.1 调用方

`src/selfplay/GameGenerator.cpp:25` → `opening_generator(gameOptions, 8)`，即**目标平均 8 手**；
`:65-73` 池子空了就 `generate(max_batch_size, nn_evaluator, search.getSolver())` 补，否则 `pop()` 一个开局。

### 2.2 三个串联的过滤环节（`OpeningGenerator::generate`，93 行）

```cpp
// ① 随机长度（三角分布：两个 randInt(8) 相加）
workspace.back().desired_length = randInt(average_length) + randInt(average_length);
```

```cpp
// ② 随机生成 → 若局面已分胜负就重试（最多 100 次）
for (int i = 0; i < 100; i++) {
    iter->moves = prepareOpening(game_config, 1);
    ...
    solver.setNodeLimit(1000);
    solver.solve(iter->task);
    if (not iter->task.getScore().isProven()) {   // 证不出胜负才留下
        evaluator.addToQueue(iter->task);
        iter->is_scheduled_to_nn = true;
        break;                                     // 交给网络
    }
}
```

```cpp
// ③ 用 value 判均衡（阈值随连续失败次数放宽）
const float balance = std::fabs(iter->task.getValue().getExpectation() - 0.5f);
if (balance < (0.1f + 0.01f * trials)) {
    completed_openings.push_back(iter->moves);
    trials = 0;
} else trials++;
```

**关键点**：`0.1 + 0.01*trials` —— 连续失败 k 次后阈值放宽到 `0.1 + 0.01k`。这是**迟滞/退火**
机制：网络早期估值极端（全是 0.9+ 或 0.1−）时，纯 0.1 硬阈值会一直拒绝、生成器空转；
有了 `trials` 项就必然收敛，且一旦收到合格开局就复位。

### 2.3 开局本体（`src/utils/misc.cpp:108-170`）

```cpp
void generateOpeningMap(const matrix<Sign>& board, matrix<float>& dist) {
    if (Board::isEmpty(board)) {                     // 空盘：以天元为中心的指数衰减
        d = hypot(0.5+i - 0.5*rows, 0.5+j - 0.5*cols) - 1;
        dist.at(i,j) += pow(1.5f, -d);               // 底数 1.5
        return;
    }
    ... 已占点置 0，空点底 1e-6 ...
    float tmp = 2.0f + randFloat();                  // 每个子各自一个随机底数 [2,3)
    for (每个已有子 k) for (每个空点 i)
        dist[i] += pow(tmp, -hypot(i-k, j-l) + 1);   // 按距离衰减叠加
}

std::vector<Move> prepareOpening(const GameConfig& config, int minNumberOfMoves) {
    while (true) {
        int opening_moves = std::max(minNumberOfMoves, randInt(6)+randInt(6)+randInt(6)); // 0..15, 均值 7.5
        if (randInt(1000) == 0) opening_moves = 0;   // 1‰ 概率给 0 手开局（完全交给模型）
        ... 按 map_dist 采样落子 ...
        if (getOutcome(rules, board, result.back()) == UNKNOWN) return result;  // 已经分胜负则重抽
    }
}
```

两个设计味道：
- **空盘分布是围绕天元的 `1.5^(-d)`**，不是均匀，也不是 `|V|` 最小 —— 初期多样性靠随机而不是靠估值。
- **1‰ 给零手开局**：保证「完全由模型自己开局」的样本也存在，防止被随机开局完全覆盖。

---

## 3. 顺便挖到的其它研究方向（`src/networks`、`src/dataset`、`src/selfplay` 提交史）

这些是作者在别处做过的实验，对我们有直接参考价值的几条：

| 日期 | 提交 | 内容 | 对我们的意义 |
|---|---|---|---|
| 2023-03-13 → **03-16** | `19f13d1` → `c73c280` | 试了「更丰富的逐子目标」（每点存 `win_rate`/`draw_rate`/`score`/`policy_prior`/`visit_count`，新增文件 `SearchDataStorage_v2`），**3 天后全部回滚**成旧目标 | 与我们 qa 软标签同族实验：他也试过「更细的目标」，最后退回简单形式 |
| 2025-04-16 | — | Added knowledge distillation training | 蒸馏路线他也走过 |
| 2025-04-29 | — | SWA networks during training and evaluation | 权重平均 |
| 2026-02-01 | — | Added **experimental** moves left network | 剩余手数头（我们调研 §3.3 提到过），至今仍标 experimental |
| 2026-02-20 | — | Added mixture of experts network | 多专家 |
| 2026-03-26 | — | Added auxiliary targets | 辅助目标 |
| 2026-04-13 | — | Added **gating** | 和我们「门控晋升」同一思路 |
| 2026-04-24 | — | Improved **SPSA** for case when we compare two players | 超参自动调（SPSA），不是手调 |
| 2025-04-22 | — | Disabled policy nnue in alpha-beta search | 搜索侧换网络，实验后关掉 |
| 2026-01-23 / 05-27 | — | 禁手信息「传给双方」→「只传给黑方」 | 输入编码层面的实验 |

**当前训练目标（`src/dataset/Sampler.cpp:96`，`SamplerVisits`）**：

```cpp
result.value_target = convertOutcome(sample.game_outcome, sample.played_move.sign);  // 硬标签 z
result.visit_count = ...;            // policy 目标 = 访问次数
if (score.isProven()) { 胜着 policy=1e+6, 负着 policy=1e-6 }   // 已证明的着法强行拉满/清零
```

即：**默认是「访问分布 + 终局硬标签」，不是软标签**。仓库 `todo_list.md` 里自己写着
「investigate the impact of different samplers (especially the **Q-values based sampler**)」
—— 说明软标签那条路他**做了实现（`SamplerValues`）但没定论**。

---

## 4. 为什么最后定成「阈值 + 池 + 自适应放宽」（**推断**，不是文档记载）

仓库没有任何 statement of rationale，以下是基于代码与提交时序的推断，标注清楚：

1. **不要选优而要成池**：生成一个候选的代价包括 NN 前向 + 最多 1000 节点的求解器。
   「批内只留一个」意味着绝大部分算力白费，并且池子长期只有 1 个元素 ⇒ 数据吞吐塌方。
   7 天就回滚，说明实测感受是「产量不够」。
2. **阈值自适应是必须的**：初期网络 value 几乎全极端（我们自己也测到过 value 饱和在 −1.000
   的情况），纯硬阈值的接受率会趋近 0。`+0.01*trials` 让系统必然前进，收一个就复位 ⇒
   本质是「拒绝采样 + 迟滞」。
3. **先用求解器筛掉已分胜负的局面**，再问 value：value 头对战术局面本来不可靠
   （我们昨天的实例：一个白方有杀的局面，value 头给 −0.97，落一手立刻变 +0.65）。
   作者的顺序是「先证明，证不出来才信 value」，这个顺序比我们「只信 value」稳。
4. **阈值从 0.05 回到 0.1**：`|V−0.5| < 0.05` 对 15×15 无禁手实在太严（无禁手先手优势大，
   真正均衡的局面本就稀少），放宽到 0.1 才够用。

---

## 5. 「效果如何」——能拿到的证据与拿不到的

### 5.1 仓库内：**没有任何量化证据**

- 无训练日志、无消融、CHANGELOG 只记录引擎侧 bugfix（`swap2 openings`、`forbidden moves` 等），
  从没提过 self-play 开局生成
- `README.md` 只有一句话：「AlphaZero for the game of Gomoku.」
- `doc/user_manual/` 只讲协议与配置项，不涉及训练
- issues 共 **10 条**（get 到的是全部，不是分页截断），全是编译/协议兼容问题，没有实验讨论

### 5.2 外部赛事（gomocup.org 官方结果页）

| 届次 | caro | renju | standard | fastgame | freestyle 15×15 | freestyle 20×20 |
|---|---|---|---|---|---|---|
| **2025** | **1st** | 2nd | 2nd | 2nd | 3rd | 2nd |
| **2026** | **1st** | 3rd | 3rd | 3rd | 3rd（落后 KataGomo 9 Elo） | —（该届未列此项） |

即：**caro 组两连冠，其余项目稳在前三**，同场对手是 Rapfi（长期冠军）、KataGomo、JAX、EMBRYO。

⚠️ 但这只证明「整个引擎强」，**不能归因到平衡开局这一个特性**——它只是训练数据分布的一个环节。

### 5.3 可以从时序上说的

平衡开局逻辑自 2024-03 之后**再没被改动过**（其后 `src/networks`、`src/dataset` 一直在大改：
蒸馏、SWA、MoE、辅助头、gating、SPSA……），说明作者**没有把它当成瓶颈**：
在两年多的持续迭代中，动的是网络结构和训练目标，而不是开局分布。

---

## 6. 对我们（v24 线）的三条可执行结论

1. **v24c 的 `OPEN_FILTER` 方向是对的**（与作者最终形态同族），但缺了他最关键的第二道闸：
   **先用求解器/战术搜索把「已分胜负」的开局剔掉，再交 value 判断**。我们现在是纯 value 阈值，
   在战术局面会被 value 头的盲区带偏（实例见 `docs/诊断_白棋反杀点_value口径核对_20261129.md`）。
2. **BAL3 那种「不达标整局丢弃重开」比他的「不达标换一手重抽」代价高**：他是重抽*开局*，
   我们是丢弃*整局*（我们日志里 147 局被丢）。若跟进，应该改成「只重抽被约束的那一手」。
3. **他的自适应阈值（`0.1 + 0.01*trials`）值得照搬**：我们 BAL3 的超标容忍是固定 3 次尝试
   （`BAL3_TRIES=3`），网络早期估值极端时容易整代产出不足。改成随失败次数放宽会更稳。

---

## 7. 复现方式（全部 API，无需完整克隆）

```bash
# 该文件的完整提交历史
gh api 'repos/MaciejKozarzewski/AlphaGomoku/commits?path=src/selfplay/OpeningGenerator.cpp&per_page=50' \
  --jq '[.[]|{d:.commit.committer.date[0:10],m:(.commit.message|split("\n")[0]),s:.sha[0:7]}]'

# 某次提交的 diff
gh api 'repos/MaciejKozarzewski/AlphaGomoku/commits/62b815c' --jq '.files[]|{f:.filename,patch:.patch}'

# 当前文件内容
gh api 'repos/MaciejKozarzewski/AlphaGomoku/contents/src/selfplay/OpeningGenerator.cpp' \
  --jq .content | tr -d '\n' | base64 -d

# 各目录的提交史（看研究方向）
gh api 'repos/MaciejKozarzewski/AlphaGomoku/commits?path=src/networks&per_page=100' \
  --jq '[.[]|.commit.committer.date[0:10]+" "+(.commit.message|split("\n")[0])]|.[]'
```

本地那份浅克隆（`~/ref_engines/AlphaGomoku`，commit `1f81840`）**与 API 拉到的 master 是同一个提交**（已核对 sha），
但**只有 1 个提交**，历史必须靠 API。

---

## 附：本文引用的所有 commit

| commit | 日期 | 说明 |
|---|---|---|
| `e97076a` | 2023-01-26 | 初版开局生成器（无 value） |
| `94f1f65` | 2023-02-06 | 引入硬阈值 0.1 |
| `257c43d` | 2023-03-09 | 改成批内选优 |
| `62b815c` | 2023-03-16 | 回滚选优 → 阈值 0.05 + 自适应 |
| `e155fab` | 2023-04-22 | 阈值 0.05 → 0.1（最终） |
| `80a1ab5` | 2024-03-07 | 最后一次触碰（搜索重构） |
| `19f13d1` | 2023-03-13 | 试丰富目标（3 天后回滚） |
| `c73c280` | 2023-03-16 | 回滚训练目标 |

---

## 8. 补充（2026-11-29 追加）：issues / PR / 743 个提交的整体画像

### 8.1 PR：**0 个**

`GET /pulls?state=all` → 空。单人项目，**没有任何外部代码贡献**，所有讨论都走 issues。

### 8.2 issues：10 条，全部是工程问题，**没有一条是训练/算法讨论**

| # | 状态 | 标题 | 评论 | 性质 |
|---|---|---|---|---|
| 2 | open | Compatible with Yixin protocol | 20 | 协议兼容（最长的一条） |
| 3 | closed | New function（想加 `full_time_analyze` 只分析不落子） | 2 | 功能请求 |
| 6 | open | **Improve Swap2** | 8 | **开局平衡算法讨论（★ 见 8.3）** |
| 7 | closed | Illegal device 'gpu' | 3 | 构建 |
| 8 | open | Another Gomoku-Manager here | 1 | 生态 |
| 9 | closed | Flood in log in Piskvork GUI | 4 | 协议日志 |
| 10 | closed | C:/Users/mk/cpp-workspace/minml/ 不存在 | 1 | 构建 |
| 11 | closed | How to support freestyle 15x15 | 5 | **规则×尺寸支持（见 8.4）** |
| 12 | open | clBuildProgram couldn't be located | 15 | OpenCL 构建 |
| 13 | open | no `<minml/core/Device.hpp>` | 5 | 子模块缺失 |

即：**平衡开局那套逻辑，从没在任何 issue 里被讨论过**；唯一相关的是 #6，而 #6 讨论的是
比赛时的 swap2 平衡（对手侧），不是自对弈数据生成（训练侧）。

### 8.3 ★ 作者自己解释了「为什么用 value 而不是启发式规则」（issue #6，2022-04）

背景：社区成员 `nguyencongminh090` 提议一套「按几何关系造平衡开局」的启发式规则
（第一步白棋接在已有白子附近、距离黑子 5 格内；第二步黑棋再平衡），还给了三组测试用例。

作者 2022-04-06 的回复（原文引用）：

> "Algorithm currently used in AG is general - can be used to balance arbitrary position
> using any number of moves."

作者 2022-04-07：

> "Neural network calculates probability of winning for given position. During match the search
> looks for a move that has highest probability of winning. **During balancing I change the
> function to look for move that has probability of winning closest to 0.5. And that's it.**
> This is why I think my algorithm is better as it is **provably correct** and not based on a
> heuristic approach."

**这就是我们要找的「为什么」——作者本人的原话**：
① 通用（任意手数、任意局面）；② 可证明正确（在「NN 是可靠评估器」这个前提下）；
③ 拒绝针对开局形状写启发式。

### 8.4 平衡搜索的真实实现：不是 `|V−0.5|`，而是 `1 − |W − L|`，且排除已证胜负

作者说「换成找胜率最接近 0.5 的着法」，实现细节在 `src/search/monte_carlo/EdgeSelector.cpp:537`
的 `MaxBalance` 算子（`BalancedSelector` 在 `< balance_depth` 的层用它在 `find_best_edge` 里选边）：

```cpp
struct MaxBalance {
    float operator()(const Edge &edge, float) const noexcept {
        switch (edge.getProvenValue()) {
            case ProvenValue::LOSS:    return 0.0f;   // 已证明必输 → 绝不选
            case ProvenValue::DRAW:    return 1.0f * getVirtualLoss(edge);
            case ProvenValue::UNKNOWN: return (1.0f - std::fabs(edge.getWinRate() - edge.getLossRate()))
                                              * getVirtualLoss(edge);
            case ProvenValue::WIN:     return 0.0f;   // 已证明必胜 → 也不要（那就不"平衡"了）
        }
    }
};
```

三个关键设计，都比我们现在的 BAL3 细：

| 设计 | 他们的做法 | 我们的 BAL3 |
|---|---|---|
| 平衡度量 | `1 − \|W − L\|`（**胜率与败率分开**，天然含和棋信息） | `\|V\|`（value 头单标量，无和棋概念） |
| 已证胜负 | 求解器已证明胜/负的着法**权重直接置 0**，不参与平衡 | 没有求解器前置，纯靠 value |
| 探索 | 乘 `getVirtualLoss(edge)`，同一批里自动分散到不同候选 | TOPK=20 内取 \|V\| 最小，可能反复选中同一点 |

`balance_depth` 不是固定值，构造时传入；`BalancedSelector` 只在**深度小于 balance_depth 的层**
用平衡算子，更深的层退回基础选择器（正常求胜）——即**只在开局段强制平衡，进入中盘立刻恢复正常搜索**。

### 8.4b 顺带一个巧合：他们的 15×15 网络和我们同尺寸

`src/player/configuration.cpp:29`：`conv_networks["freestyle_15"] = "freestyle_conv_8x128_15x15.bin"`
—— 文件名里直接写了结构：**8 个残差块 × 128 通道**，跟我们 v24 的 `128ch × 8 res block`（2.51M 参数）
是同一量级。所以「网络容量不够」不能解释我们的棋力差距，差距更可能在训练数据分布与搜索预算上。

另：issue #11（2024-05）报的 `FREESTYLE rule is not supported on 15x15 board` 是当时的真实限制，
现在 `ProgramManager.cpp:537` 已改成 `board_size_equal_to(cfg, 20) or board_size_equal_to(cfg, 15)`，
即 **15×15 无禁手现已支持**，但需要单独一份 `freestyle_conv_8x128_15x15.bin` 权重。

### 8.5 743 个提交的主题分布（全部 API 拉取）

| 年份 | 提交数 |
|---|---|
| 2021 | 127 |
| 2022 | **251**（最活跃） |
| 2023 | 210 |
| 2024 | 42 |
| 2025 | 58 |
| 2026（到 6 月） | 55 |

按关键词归类（可重叠）：

| 主题 | 总命中 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|
| search 搜索 | 93 | 19 | **47** | 13 | 7 | 2 | 5 |
| network 网络 | 43 | 2 | 6 | 15 | 6 | 6 | 8 |
| training 训练目标 | 44 | 5 | 15 | 13 | 3 | 5 | 3 |
| gating/eval 门控评估 | 40 | 8 | 5 | 13 | 4 | 7 | 3 |
| rules/forbid 规则禁手 | 38 | 6 | **20** | 7 | 3 | 0 | 2 |
| protocol/GUI | 39 | 14 | 12 | 10 | 2 | 0 | 1 |
| perf/hw 性能 | 36 | 5 | 15 | 6 | 4 | 6 | 0 |
| dataset | 17 | 1 | 3 | 7 | 1 | 2 | 3 |
| **opening 开局** | **10** | 1 | 5 | 3 | 1 | 0 | 0 |

**读法**：开局平衡相关只有 10 个提交、且在 2024 年后就完全停摆；2025–2026 的精力集中在
**网络结构 + 训练目标**（transformer、MoE、辅助目标、蒸馏、SWA、SPSA、gating）。

### 8.6 该文件提交史之外，`src/networks` 的完整实验线（43 条里筛「Added」类）

```
2022-02-04  Added new neural network evaluator.
2022-11-19  Added experimental alpha-beta search with nnue.
2023-01-22  Added action values head to the network.       ← 给每个候选点单独的值头
2023-01-26  Added alternative bottleneck network architecture.
2023-03-16  Added network that doesn't use extra input features.   ← 输入特征消融
2023-04-09  Added bottleneck network.
2023-04-22  Added more network architectures.
2023-05-24  Added nnue-like evaluation.        → 2023-05-28 Removed nnue for now.
2024-02-18  Added new global pooling block.
2024-07-30  Added transformer network.          ← 2024 年开始换范式
2024-09-16  Added second transformer variant.
2025-04-08  Added new network architectures.
2025-04-16  Added knowledge distillation training.
2025-04-29  Added option for using SWA networks during training and evaluation.
2026-02-01  Added experimental moves left network.        ← 至今 experimental
2026-02-01  Added fast networks intended for a-b search.
2026-02-20  Added mixture of experts network.
2026-03-26  Added auxiliary targets.
2026-03-10  Added more blocks.
```

有意思的对照：`2023-01-22 Added action values head`（逐点值头）→ `2023-03-16 Reverted to using
old training target`（3 天后回滚）。**他试过「更细的值目标」，也试过「逐点 action values」，
最终都退回到「访问分布 policy + 终局硬标签 value」+ 一个额外的 `action_values_target` 但只作为
辅助输出。** 这和我们 qa 软标签走的路正好相反方向，值得记一笔。

### 8.7 结论补正

- 原文第 4 节我写「仓库没有 rationale」——**不准确**：rationale 存在于 **issue #6 的评论**里，
  作者明确给出了「通用 + 可证明正确 + 不用启发式」三条理由。
- 原文说「threshold 0.1 是最终值」——**需要再分一层**：自对弈**训练侧**的过滤是 `|V−0.5| < 0.1`
  （`OpeningGenerator`），而**比赛侧**的 swap2 平衡用的是上面 `MaxBalance` 的
  `1 − |W − L|` 且排除已证胜负。两处不是同一个实现，别混。
