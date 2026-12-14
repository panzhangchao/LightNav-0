# VLN 学习路线（面向 LightNav-0 与相关岗位面试）

这份文档把 LightNav-0 涉及的基础拆成可自学的小块，每块给出：**概念 → 公式/定义 → 在本仓库哪里体现 → 面试怎么问 → 自测题**。

读法建议：第 1–3 节是所有 VLN 岗位的共同基础，先吃透；第 4–8 节是 LightNav-0 的技术栈，按需深入；第 9 节是你已经在做的部署；第 10–12 节是计划与题库。

文中标注 **[代码]** 的事实来自本仓库源码，**[论文]** 来自 arXiv:2608.30935v2，**[通识]** 是领域常识、不在本仓库内。

---

## 目录

1. 任务定义：VLN 家族到底在做什么
2. 评测指标：SR / SPL / NE / nDTW 的公式与坑
3. 仿真器与数据格式：Habitat、episode、传感器
4. VLM 基础：Qwen3-VL 怎么把视频变成 token
5. 动作离散化：VQ、RVQ、SE(2) 轨迹表示
6. 模仿学习：行为克隆与 DAgger
7. 强化学习：从 REINFORCE 到 GRPO
8. 长上下文与历史压缩
9. 部署与工程：延迟、批处理、���制映射、安全
10. 推荐阅读顺序（按优先级）
11. 四周计划
12. 自测题库（附答案要点）

---

## 1. 任务定义：VLN 家族到底在做什么

### 1.1 三个任务家族

| 任务 | 输入 | 目标 | 成功判据 |
|---|---|---|---|
| **VLN / 指令跟随** | RGB(+深度/里程计，视设定)、自然语言指令 | 按指令走完一条路线 | 终点距目标点 < 成功半径（R2R 常为 3 m） |
| **ObjectNav / 开放词表目标导航** | RGB、类别名（"chair"、"sofa"） | 找到该类物体的一个实例并靠近 | 距最近实例 < 1 m 且该类可见 |
| **EVT / 具身视觉跟踪** | RGB、目标描述（"穿红衬衫的人"） | 持续跟随目标 | 目标保持在视野/距离范围内，且有碰撞率指标 |

LightNav-0 把三者放进**同一个模型**，靠指令区分任务，没有任务 ID token **[论文][代码]**。这是它相对"每个任务一个模型"的核心卖点。

### 1.2 VLN vs VLN-CE

- **VLN（原始 R2R）**：在离散的导航图上做，动作是"选下一个 viewpoint"，粒度由图的连通性决定。
- **VLN-CE（Continuous Environment）**：连续空间，动作用低频速度控制（forward / left / right / stop，每步 0.25 m 或 15°），需要策略自己处理"走到一半"的状态。

面试要点能说清：
- CE 的动作粒度变化导致**部分可观测更严重**（一步走 0.25 m，视野变化小，历史更重要）。
- CE 的失败模式多了"卡在障碍物前""原地打转""贴着墙走"，离散图里没有这些问题。
- 指标一样，但 CE 的 SPL 更容易被绕路惩罚。

### 1.3 一个 episode 的结构

```
episode_id
scene_id
trajectory[0..T]     # 真值位姿序列（评测用，策略不可见）
reference_path       # 最短路径（算 SPL 用）
instruction          # 自然语言
start_position/rotation
goals                # 目标点（指令跟随）或目标实例列表（ObjectNav）
```

策略每步只拿到：RGB（+可选深度/位姿）、上一步动作、指令。**真值位姿和 reference path 只在评测时使用**。

自测：为什么不能把 reference path 喂给模型？→ 那是评测泄漏；现实中没有参考路径。

### 1.4 动作空间的三层

1. **离散高层**：forward / left / right / stop（VLN-CE 基准）。
2. **连续低层**：速度 `(v, ω)` 或 `(vx, vy, ω)`，给底盘执行。
3. **中间表示（本工作的选择）**：10 步 SE(2) 航点 `(H,3)`，每步 `[forward_m, lateral_m, yaw_rad]` **[代码 `tracking.py`]**。

为什么用航点做中间层：
- 比单步速度更能表达"接下来的走向"，给下游控制器留出规划空间。
- 比直接出电机指令更**具身无关**：同一组航点可以喂给轮式、四足、无人机各自的底层控制器。
- 可以按需截断执行：只执行第一个航点，其余当 look-ahead（本仓库客户端就是这么做的）。

自测：航点带时间基准吗？→ 不带。它只有几何量，速度由客户端除以自己的控制周期得到 **[代码 `velocity.py`]**。这意味 `dt` 的选择会直接改变实际车速，是一个容易踩的坑。

---

## 2. 评测指标：SR / SPL / NE / nDTW 的公式与坑

设：`S ∈ {0,1}` 是否成功，`ℓ` 最短路径长度，`p` 实际路径长度，`d_T` 终点到目标的欧氏距离。

### 2.1 基础指标

```
NE    = d_T                                  # 导航误差，越小越好
SR    = mean(S)                              # 成功率
OSR   = mean(1[NE < 成功半径])                # oracle 成功率（有时用真值目标替代预测）
SPL   = mean( S · ℓ / max(p, ℓ) )            # 成功加权路径长度
TL    = mean(p)                              # 轨迹长度
```

`ℓ / max(p, ℓ)` 的含义：不绕路得 1，绕路按比例罚，**失败直接 0**。所以 SPL 同时惩罚"走不到"和"绕远"。

### 2.2 nDTW（归一化动态时间规整）

衡量预测路径与参考路径的**形状相似度**，允许时间上的伸缩：

```
DTW(P, R) = min over alignments Σ |p_i - r_j|
nDTW = exp( -DTW(P, R) / (|R| · d_th) )
```

`d_th` 是距离阈值（常取成功半径）。值与时间同步无关，只看路径形状。

### 2.3 常见坑（面试爱考）

1. **成功半径不同不可比**：R2R 常用 3 m，ObjectNav 常用 1 m，EVT 用"目标在视野 + 距离区间"。
2. **SPL 的分母**：`max(p, ℓ)` 而不是 `p`，否则走得比最短路径还短时 SPL > 1。
3. **起点是否计入路径长度**：不同实现不一致，对比论文数字前先确认。
4. **nDTW 的归一化**：`|R|·d_th` 还是 `p`，不同论文写法不同。
5. **oracle vs predicted**：oracle 用真值目标定位，只衡量规划；predicted 是端到端。混着比没有意义。
6. **EVT 的碰撞率**：本仓库 EVT-Bench 文档写的是"距人 < 0.5 m 记为 Collision" **[代码 `docs/EVAL_EVT_BENCH.md`]**。

### 2.4 本仓库相关数字（用于面试时引用）

- R2R val-unseen：SR 68.5 / SPL 62.8；RxR：SR 73.6 / SPL 64.5 **[论文/README]**
- ObjectNav：MP3D 53.3、HM3D v1 74.5、HM3D v2 77.2、OVON Seen/Syn/Unseen 55.3/54.6/47.0
- EVT-Bench：STT SR 91.7、DT SR 82.6
- INSIGHT-Bench：SR 43.7 / SPL 41.5 / NE 3.88 m

自测：为什么 INSIGHT-Bench 的 SR 远低于 R2R？→ 它更贴近部署（真实室内外场景、统一 120° 单目前视、300 步预算、包含跨场景零样本），不提供仿真里的便利条件。

---

## 3. 仿真器与数据格式：Habitat、episode、传感器

### 3.1 Habitat 是什么

Facebook AI 的 embodied AI 仿真器，特点：
- 光栅化渲染，实时（单卡数百到上千 FPS 取决于场景）。
- 场景数据：Matterport3D（需签协议）、HM3D、Gibson。
- 一个 episode 是一个"任务实例"，策略通过 `step(action)` 与环境交互。

### 3.2 交互循环

```python
env.reset()
obs = env.step("forward")     # 或 {"action": "velocity_control", "action_args": {...}}
# obs = {"rgb": (H,W,3) uint8, "depth": (H,W) float32, "gps": (x,y), "compass": angle}
```

本仓库的 `habitat_server/` 是一个**外部环境服务**（独立 Python 3.9 环境），推理端通过 ZMQ 和它通信，这样做是为了把 habitat 的重依赖和推理环境隔离 **[代码 `docs/HABITAT_SERVER.md`、`AGENTS.md`]**。这是一个值得讲的工程决策：habitat 锁 Python 3.9，vLLM 要 3.11，装在一起会互相破坏。

### 3.3 相机参数为什么重要

跨具身泛化的关键变量：
- **水平 FOV**：90°–130°（论文随机化范围）
- **安装高度**：0.5–1.5 m
- **俯仰**：−15°–+15°

本仓库可视化/预测的默认值：`cam_hfov_deg=90`、`cam_height=0.5`（文档明说是占位值，要按平台改）**[代码 `docs/VISUALIZATION.md`]**。

**这条直接解释实机现象**：你的相机装在 0.2 m 高，低于训练分布下限 0.5 m，所以对低矮目标（桌腿、垃圾桶底部）的观测与训练时不同，效果会打折。这是一个"用第一性原理解释实验现象"的好例子，面试里很有说服力。

### 3.4 数据集格式（R2R 为例）

```
R2R_train.json: {
  "episodes": [{
    "episode_id", "trajectory_id", "scene_id",
    "trajectory": [{"position":[x,y,z], "rotation":[x,y,z,w], "viewIndex"}],
    "instructions": ["...", ...],
    "instruction": {"instruction_text", "instruction_tokens"},
    ...
  }]
}
connectivity/*_connectivity.json: 每个 viewpoint 的图像/相邻点
```

自测：为什么 R2R 有 3 条指令？→ 众包标注，同一路径多人写，评测时常用第一条或全部取平均。

---

## 4. VLM 基础：Qwen3-VL 怎么把视频变成 token

### 4.1 视觉编码的基本流程

```
帧 (H,W,3) → 切 patch (16×16) → 线性投影 → ViT → 空间 merge (2×2) → 视觉 token
                                    ↑
                        temporal_patch_size=2：两帧一组
```

**token 数公式**（重要，能口算）：
```
每帧 token = (H/16/2) × (W/16/2) = (H/32) × (W/32)
一段视频 token = 帧数 × 每帧 token
```

例：`video_size=[256,448]` → 每帧 `8 × 14 = 112` token **[代码 `eval_config.json`]**。64 帧历史 = 7168 token，超过很多 8K 上下文，所以必须压缩（第 8 节）。

### 4.2 3D mrope 位置编码

Qwen3-VL 的位置编码是三维的：`(t, h, w)`，即时间 + 两个空间轴。
- 图片：`t=0`，只有 `(h,w)`。
- 视频：每帧一个 `t`，`(h,w)` 在帧内。
- 多段视频：每段独立算，或用累积时间戳。

面试常问：**为什么不能只用 1D 位置？** 因为 1D 会把"同一帧内的不同空间位置"和"不同帧的同一位置"混为一谈，破坏二维结构先验。

本仓库为此专门导出了 `get_rope_index` 的闭包 **[代码 `inference/model.py::_position_id_func_from_config`]**，说明这块在不同 transformers 版本间容易不一致。

### 4.3 多段视频输入

LightNav 的输入是多段 `<video>` 占位符，每段可以有不同的空间池化倍数：

```python
# 处理器里逐段展开
for frame in segment:
    text += f"<{t:.1f} seconds>" + vision_start + "<|placeholder|>"*n + vision_end
```

细节（面试加分点）：
- 时间戳是**每两个 temporal patch 取平均**得到的，不是每帧一个 **[代码 `processing.py::_calculate_timestamps`]**。
- 时间戳可以绝对（`idx/fps`）或相对（`(newest−idx)/fps`），由 checkpoint 记录的模式决定 **[代码]**。训练/推理模式不一致会掉点。
- 帧数必须是 `temporal_patch_size` 的整数倍，奇数要补。

### 4.4 词表扩展与 LM head

原模型输出词表是自然语言 token。LightNav 追加了三族特殊 token：
- `<apos_k>`（1300 项）、`<opos_k>`（1297 项）
- `<act_l0_k>`、`<act_l1_k>`、`<act_l2_k>`（各 256 项）
- 备选 posxy 编码：`<pos_0..999>` + 哨兵

技术要点：
- 新增 token 的 embedding 行是**随机初始化后训练**的，其余权重从预训练继承。
- 生成时可以用 `allowed_token_ids` 把 logits 约束在动作词表内（本仓库 `VLN_EVAL_TRAJ_TOP1`），防止模型"说话" **[代码 `inference/engine.py`]**。
- 每步生成预算是可算的：grounding 前缀 + 动作 token 数，多给一步只是多一次解码 **[代码 `serving/token_budget.py`]**。

自测：为什么"扩词表"比"加一个回归头"更省事？→ 回归头要单独设计 loss、单独调学习率、无法复用语言模型的推理能力；扩词表后整套训练/推理/RL 都走同一条路径。

---

## 5. 动作离散化：VQ、RVQ、SE(2) 轨迹表示

### 5.1 VQ-VAE 的最小版本

```
encoder: x → z_e(x)
codebook: e_1..e_K (K 个 d 维向量)
quantize: z_q = e_k, k = argmin ||z_e - e_k||
decoder: z_q → x̂
loss = ||x - x̂||² + ||sg[z_e] - e||² + β||z_e - sg[e]||²
        重建          码本损失(commitment)   统一损失(可选)
```

两个经典问题：
- **码本坍塌**：大部分码没人用。缓解：EMA 更新、重启死码、加熵正则、用多个码本。
- **量化误差**：K 有限时精度不够。缓解：增大 K、做残差（RVQ）。

### 5.2 RVQ：残差堆叠

```
第 0 级：z0 量化到 C0，残差 r1 = z − C0[k0]
第 1 级：r1 量化到 C1，残差 r2 = r1 − C1[k1]
第 2 级：r2 量化到 C2
重构 = C0[k0] + C1[k1] + C2[k2]
```

本仓库：三级各 256 项，10 步 × 3 维 = 30 维特征 **[代码 `traj_vocab.py`]**。
精度（论文）：**0.72 cm** ADE，对比单级 K=4096 词表的 **2.48 cm**。

为什么有效：
- 组合数 `256³ ≈ 1.67e7`，但每步只出 3 个 token。
- **前缀可执行**：只解 level 0 就有一条能跑的粗轨迹，适合延迟敏感场景。
- 粗层管大方向，细层管厘米级形状，分工明确。

### 5.3 SE(2) 轨迹表示

两种表示：
- **ego_abs**：每行是相对起始帧的绝对位姿 `(x, y, θ)`。
- **se2_diff**：每行是**相对上一步**的增量 `(dx, dy, dθ)`，在上一帧局部坐标系里。

本仓库用 `se2_diff`，解码时积分 **[代码 `traj_vocab.py::compose_to_abs`]**：

```python
x' = x + cos(θ)·dx − sin(θ)·dy
y' = y + sin(θ)·dx + cos(θ)·dy
θ' = wrap(θ + dθ)
```

为什么用增量：每一段只描述"局部怎么动"，与起始朝向无关，更容易学习；误差会累积，但 10 步内可接受。

面试追问："如果第 3 步的 dθ 有偏差，后 7 步会怎样？" → 误差沿弧长累积，方向偏差会被放大；这也是为什么训练时用**雅可比加权**的轨迹距离，让朝向误差和位移误差在损失里平衡。

### 5.4 轨迹距离

- **ADE**（Average Displacement Error）：所有步的平均位置误差。
- **FDE**（Final Displacement Error）：终点误差。
- **雅可比加权**：在积分后的轨迹空间里算距离，而不是在原始 30 维特征空间里算，避免"朝向维度和位移维度量纲���同"导致的训练偏斜 **[论文]**。

自测：为什么不在原始特征空间做 k-means？→ 30 维特征的欧氏距离不反映实际轨迹相似度；要先积分再算 ADE + 朝向差。

---

## 6. 模仿学习：行为克隆与 DAgger

### 6.1 行为克隆（BC）

```
L = −Σ log π_θ(a*_t | o_≤t, instruction)
```

就是监督学习。问题：**暴露偏差（covariate shift）**——训练数据是专家轨迹，推理时模型一旦偏离，就进入训练时没见过的状态分布，误差雪崩。

### 6.2 DAgger

1. 用当前策略跑，收集它**实际访问的状态**。
2. 让专家在这些状态上标注正确动作。
3. 加入训练集，重训。

本仓库 SFT 阶段明确注入了 DAgger 样本 **[论文]**。这直接对应你实机上看到的"转过头就回不来"——训练分布外的状态，模型没有学到恢复动作。

### 6.3 数据工程细节（面试常问）

- **标签掩码**：只有 assistant 段算 loss，prompt 部分 `-100`；推理时用第一个非掩码位置作为答案边界，把 prompt 截断 **[代码 `data_processor.py`]**。
- **样本打包**：多序列拼进一个 8192 上下文，约 8.6 个样本/序列 **[论文]**。
- **数据配比**：SFT 里 77.6% 有动作监督，22.4% 是 ER 复训，防止空间推理能力遗忘 **[论文]**。
- **停止样本控制**：只标最后一帧且目标可见，占比 <2%，防止模型学会"早停" **[论文]**。

自测：为什么停止样本要限比例？→ 类别极度不平衡时，模型倾向预测 stop，成功率虚高但任务失败。

---

## 7. 强化学习：从 REINFORCE 到 GRPO

### 7.1 把 VLN 写成 MDP

- 状态：历史观测 + 指令（部分可观测，所以是 POMDP）。
- 动作：速度 / 航点 / token。
- 奖励：通常**稀疏**（成功 +1），或加塑形项。
- 折扣：常取 0.99 或 1.0（episode 有限）。

### 7.2 策略梯度

```
∇J = E[ Σ_t ∇log π(a_t|s_t) · (R_t − b) ]
```
`b` 是 baseline，降低方差。

### 7.3 PPO

- 重要性采样比 `r_t = π_new/π_old`，clip 到 `[1−ε, 1+ε]`，防止一步更新过猛。
- 需要 critic 估计 `V(s)`，也就是多一个网络。
- 加 KL 惩罚锚到参考策略，防止跑偏。

### 7.4 GRPO

- **不需要 critic**：同一个 prompt 采 G 条轨迹，用组内均值当 baseline。
- 优势 `A_i = (R_i − mean(R)) / (std(R) + ε)`。
- 代价是每个 prompt 要多采几次（G=8），算力换架构简单。

本仓库：G=8、B=32 → 每次更新 256 episode，clip 0.2，KL β=0.01，lr 1e-6，单节点 8×H100 **[论文]**。

### 7.5 奖励设计（重点）

**跟踪**：
```
R = 1[success] − 0.5·1[collision] + (1/T_norm)·Σ(0.7·q_t + 0.3·m_t)
q_t = v_t · c(α_t) · b(δ_t)          # 方位项 × 距离区间项
```
- `c(α)`：平顶方位项，`α0=0.14 rad`、`σ=0.35`，小偏差不罚，大偏差重罚。
- `b(δ)`：距离带 [1.5, 3.0] m 内奖励最高，太近太远都罚。
- `m_t`：与特权 oracle 计划的一致性。

**VLN**：
```
R = (1 + nDTW)·1[success] + exp(−max(d_T,2)²/σ_d²) − 0.25·1[timeout]
```

**为什么 `T_norm = max(T, 300)`**：防止策略靠"早点失败"缩短分母、抬高平均质量。这把优化目标从"平均质量"掰向"坚持到底"。面试里这是一个很好的细节。

### 7.6 训练集构造

按 K 次 rollout 把候选分成三桶：总是成功 / 混合 / 从不成功，**主要用混合桶**，少量保留两端 **[论文]**。这是 curriculum learning 的一种。

自测：稀疏奖励下为什么 RL 比 SFT 有用？→ SFT 只模仿专家，不知道"偏离后怎么救"；RL 直接优化成功指标，能学到恢复行为。

---

## 8. 长上下文与历史压缩

### 8.1 为什么必须压

导航需要长历史（回想起点、记住走过的路），但 token 数线性增长：64 帧 × 112 token = 7168，再长就爆上下文。

### 8.2 三种压缩手段

1. **时间上稀疏采样**：越老的帧采样越稀。
2. **空间上池化**：越老的帧分辨率越低。
3. **固定像素预算**：总 token 数封顶（256K / 576K / 1M）。

### 8.3 LightNav 的具体方案

论文：Ebbinghaus 遗忘曲线。
```
采样率 f_s(ΔT) = f_max · exp(−ΔT / τ_s)
池化步长 s(ΔT) = max(1, ⌊exp(ΔT / τ_p)⌋)
```

代码里的分层表 **[代码 `slowfast.py`]**：

| tier | 帧龄 | 方式 | 池化 |
|---|---|---|---|
| current | 0–1 | 每帧 | 1 |
| fast | 2–17 | 每帧 | 2 |
| mid | 18–89 | 每 6 帧取一对 | 2 |
| long | 90–255 | 每 12 帧取一对 | 4 |

为什么取**相邻帧对**：Qwen3-VL 的 `temporal_patch_size=2`，一对帧进一个时间 patch，所以段内帧数必须偶数。

为什么有 **anchor 层**：永远保留第 0、1 帧，否则 episode 一长，起点就滑出窗口，模型失去"我从哪来"的参照。

### 8.4 pre-ViT vs post-ViT 池化

- **pre-ViT**：池化像素，ViT 看到的图更小 → 省算力，但丢细节。
- **post-ViT**：ViT 看原图，池化 embedding → 保留感受野，只压 token 数。

本仓库 checkpoint 用 post-ViT、`pool_spatial=2` **[代码 `eval_config.json`]**。

自测：池化的是相邻 token 的平均，会破坏位置信息吗？→ 会轻微破坏，所以配时间戳 + 分段而非全局压缩，且当前帧永远不池化。

---

## 9. 部署与工程：延迟、批处理、控制映射、安全

### 9.1 延迟预算怎么拆

```
采集 → JPEG 编码 → 网络 → 预处理 → ViT → LLM decode → 回传 → 执行
```

你日志里的两个数就能拆开：
- `lat`：服务端推理耗时（ViT + decode + 排队）。
- `rtt`：客户端发出的总往返。

`rtt − lat` 就是编码 + 网络 + 解析。

### 9.2 微批（micro-batching）

- 每个 WebSocket 连接一个 session，独立帧缓冲和 ViT 缓存。
- 调度器在 `max_wait_ms` 窗口内攒批，最多 `max_batch_size` 个。
- ViT 逐会话跑（缓存不同），LLM decode 合成一次批 —— 因为 decode 是显存带宽瓶颈，批量几乎免费。

权衡：攒批提高吞吐，但增加**队头延迟**。机器人场景 4Hz，窗口通常设几十毫秒。

### 9.3 ViT tubelet 缓存

- key 是 `(frame_id, frame_id+1, h, w)`，即一个时间 patch。
- 只对未命中的 tubelet 做 patchify 和前向，命中部分复用 embedding。
- **只影响速度，不影响输出** **[代码注释明确写了]**。

为什么安全：embedding 是确定性函数，复用等于把同一结果缓存。为什么有效：相邻决策步共享大部分历史帧。

注意：缓存会占显存；长会话要设上限（本仓库默认按 `num_history_frames×2`，SlowFast 提到 512）。

### 9.4 控制映射

```
v = forward_m / dt
ω = yaw_rad / dt
```
然后按平台上限裁剪 **[代码 `velocity.py`]**。

坑：
- `dt` 必须与训练时的步长/自车能力匹配；用错会让车"忽快忽慢"。
- 只执行第一个航点、其余当 look-ahead，是标准做法。
- 侧向分量 `lateral_m` 在单轨（differential drive）上要丢弃，在麦轮/全向底盘上可以用。

### 9.5 安全层（必须有，但模型没有）

LightNav 不避障 **[代码/文档核实]**。所以必须外挂：
1. **速度上限**（`--max-v` / `--max-w`）。
2. **看门狗**：指令超过 X 秒不更新就发零速。
3. **距离/时间上限**：走满 N 米或 N 秒强制停。
4. **局部感知反应层**：激光/超声/深度，近障减速或停。
5. **操作员急停**。

面试里能讲"模型只负责语义，安全是另一层"，是加分项。

---

## 10. 推荐阅读顺序（按优先级）

### 第一优先：跑通 + 读懂本仓库

1. `README.md` 的 Method 与 Prompt Guide。
2. `src/lightnav/prompts.py`：理解"字节级契约"。
3. `src/lightnav/traj_vocab.py`：RVQ 解码全流程。
4. `src/lightnav/slowfast.py`：历史分层。
5. `src/lightnav/serving/protocol.py`：token → 像素/停止。
6. 跑一次 `lightnav-predict` 和 `lightnav-serve`，改一个参数看结果。

### 第二优先：VLN 基础

- Anderson et al., **Vision-and-Language Navigation**（2018）：任务定义。
- Krantz et al., **VLN-CE**（2020）：连续环境与指标。
- Anderson et al., **Sim-to-Real Transfer for Vision-and-Language Navigation**（2020）：SPL 与评测细节。
- Habitat 2.0 / Habitat-Lab 文档：仿真器与 episode 格式。

### 第三优先：模型与表征

- van den Oord et al., **VQ-VAE**（2017）：码本与 commitment loss。
- Zeghidour et al., **SoundStream**（2021）：RVQ 的原始出处（音频，但结构一样）。
- Qwen3-VL 技术报告：mrope 与视频 token 布局。
- 本仓库对照：`processing.py`、`data_processor.py`。

### 第四优先：策略学习

- Ross et al., **DAgger**（2011）：暴露偏差。
- Schulman et al., **PPO**（2017）。
- Shao et al., **GRPO / DeepSeekMath**（2024）：组内 baseline。
- 对照本仓库论文的奖励设计。

### 第五优先：相关工作（面试会问区别）

- NaVILA、StreamVLN、DualVLN、CorrectNav、Qwen-RobotNav（VLN-CE 对比）
- VLFM、SG-Nav、CogNav、Uni-NaVid、MTU3D（ObjectNav）
- TrackVLA、VLingNav、ReferTrack（EVT）

读法：每篇只记三件事——**输入是什么、输出是什么、训了什么数据**。对比表格自己画一遍。

---

## 11. 四周计划

| 周 | 目标 | 产出 |
|---|---|---|
| 1 | 跑通推理、读懂数据流 | 能口头画出"帧 → token → 航点"的完整链路；改一个参数并解释结果 |
| 2 | VLN 基础 + 指标 | 手写 SR/SPL/nDTW 计算函数并在玩具数据上验证 |
| 3 | VQ/RVQ + 模仿学习 | 实现一个 1D 的 VQ 玩具模型，观察码本坍塌；实现 DAgger 的最小例子 |
| 4 | RL + 部署 | 在 CartPole 上跑通 GRPO 或 PPO；把本仓库的部署链路画成延迟预算图 |

每天 1–2 小时即可，重点是**动手**而不是读完全部论文。

---

## 12. 自测题库（附答案要点）

**L1 基础**

1. VLN-CE 和 VLN 的动作空间差别？为什么 CE 更难？
   → 连续速度 vs 图节点跳转；CE 部分可观测更严重、失败模式更多。
2. SR 和 SPL 的区别？SPL 能识别什么 SR 识别不了的问题？
   → SPL 加权路径效率；识别"到了但绕了很远"。
3. 成功半径为什么会影响不同基准的可比性？
   → 半径大更容易判成功，R2R 3 m vs ObjectNav 1 m 不可直接比。

**L2 表征**

4. 为什么用航点而不是速度作为中间表示？
   → 可表达未来走向、具身无关、可截断执行。
5. VQ 的码本坍塌是什么？三种缓解方法？
   → 大部分码不用；EMA、死码重启、熵正则/多码本。
6. RVQ 为什么能提升精度？前缀可执行是什么意思？
   → 残差逐级细化；前 L 级求和即可解出粗轨迹。
7. SE(2) 增量表示 vs 绝对表示，各自的误差特性？
   → 增量局部无关但累积；绝对无累积但依赖起始帧。

**L3 训练**

8. 行为克隆的暴露偏差是什么？DAgger 怎么解决？
   → 偏离后进入未见状态；用当前策略采状态、专家标注、加入训练。
9. 为什么 stop 样本要限制比例？
   → 类别不平衡会让模型倾向早停。
10. GRPO 相比 PPO 省了什么？代价是什么？
    → 省 critic；代价是每 prompt 多采样本。

**L4 工程**

11. 你的端到端延迟由哪几段组成？怎么分别测？
    → 采集/编码/网络/预处理/ViT/decode；`lat` 与 `rtt` 分离。
12. ViT 缓存为什么不改变输出？
    → 确定性函数的记忆化。
13. 模型不避障，上线前必须加哪几层保护？
    → 限速、看门狗、里程/时间上限、感知反应层、急停。

**L5 批判**

14. 这套方法最大的三个弱点？
    → 单目无深度/尺度、无避障、4Hz 延迟与误差累积；另外相机高度等分布外因素敏感。
15. 如果让你改进，先动哪里？为什么？
    → 开放题。合理方向：加低层安全层（成本最低、收益最大）、加深度/里程计轻量融合、推理端加不确定性触发保守动作。

---

## 13. 本仓库代码对照表

| 概念 | 文件 |
|---|---|
| prompt 契约 | `src/lightnav/prompts.py` |
| 处理器扩展（池化/时间戳/选择性 patchify） | `src/lightnav/processing.py` |
| 历史分层 | `src/lightnav/slowfast.py` |
| 样本构建 | `src/lightnav/inference/samples.py` |
| 数据 → 模型输入 | `src/lightnav/data_processor.py` |
| RVQ 码本与 SE(2) 积分 | `src/lightnav/traj_vocab.py` |
| 推理引擎（hf / vllm_local） | `src/lightnav/inference/engine.py` |
| token → 像素/停止/可见 | `src/lightnav/serving/protocol.py` |
| 每步 token 预算 | `src/lightnav/serving/token_budget.py` |
| 微批调度 | `src/lightnav/serving/batcher.py` |
| 会话与解码 | `src/lightnav/tracking.py` |
| 航点 → 速度 | `src/lightnav/velocity.py` |
| 可视化投影 | `src/lightnav/viz/projection.py` |

---

## 附：不确定项与提醒

- 论文数字来自 arXiv HTML 抓取，个别超参可能在附录；引用时以 PDF 为准。
- `48×27` 网格是代码事实（`vln_utils.py`），论文正文没给数字，面试时可以说"代码里是 48×27"。
- 本仓库 checkpoint 的 `slowfast_tiers` 我只核对了 `eval_config.json` 中 `vlnce` 段，其他任务未逐一核对。
- 你实机的相机高度（约 0.2 m）低于训练随机化下限（0.5 m），这是已确认的分布外因素，但我没有量化它对成功率的影响。
