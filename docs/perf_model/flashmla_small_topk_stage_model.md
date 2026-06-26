# FlashMLA `fwd_for_small_topk` 稀疏 MLA prefill kernel — Stage 性能建模分析

> 目标：把 `csrc/sm100/prefill/sparse/fwd_for_small_topk/head128` 这个 kernel 按流水线角色划分为
> stage，分别测各 stage 在不同 workload 下的性能，再整合成完整 kernel 的性能模型。
>
> 本文档记录到目前为止的分析：kernel 结构、stage 划分、依赖图、流水线图、整合模型（II），
> 以及关于"这个 kernel 到底落在哪种流水线 regime（图A vs 图B）"的判定方法与现状。
>
> 关联文件：[`flashmla_pipeline.drawio`](flashmla_pipeline.drawio)（图A/图B 的 draw.io 源）。

---

## 0. 一句话结论（当前进度）

- Kernel 是 **SM100 (Blackwell) 上的 persistent + warp-specialized 稀疏 MLA attention**，4 个 warpgroup 各扮一个流水线角色，靠 barrier + ring buffer 并发互喂。
- 整合模型**不能**用"各 pipe 取最大值"（那只是 `ResMII`），必须叠加**跨 block 的依赖环**（`RecMII`）：
  `II = max(ResMII, RecMII)`，`T_tile ≈ T_fill + (N_blk−1)·II + T_drain`。
- 用同族 `fwd` kernel 的真实 profiler 数据做代理判定：**`measured_II / ResMII ≈ 2.0`** → 实测每 block
  有约一半时间是 max-of-stages 解释不了的气泡 → **偏图 B（recurrence 耦合显著），不是纯资源界**。
- 对目标 kernel `fwd_for_small_topk` 真正打戳判 A/B 目前**被基础设施卡住**（见 §7）：本机是 Jetson Thor
  无 B200；该 kernel 无任何插桩；且只在 d_qk=512 & topk≤1280 才被 dispatch（现有 benchmark 全是 d_qk=576）。

---

## 1. Kernel 结构：warp-specialized 流水线

文件：[`fwd_for_small_topk/head128/phase1.cuh`](../baselines/imported/kernel_benchmark/source/thirdparty/FlashMLA/csrc/sm100/prefill/sparse/fwd_for_small_topk/head128/phase1.cuh)
配置：[`config.h`](../baselines/imported/kernel_benchmark/source/thirdparty/FlashMLA/csrc/sm100/prefill/sparse/fwd_for_small_topk/head128/config.h)

- Grid = `[2*s_q, 1, 1]`（prefill），Cluster = `[2,1,1]`（2 CTA），512 线程 = 4 warpgroup(WG) = 16 warp。
- 关键常量：`H_Q=128`，`B_TOPK=64`，`D_QK=D_K=512`，`D_V=512`，`NUM_K_BUFS=4`，`NUM_INDEX_BUFS=4`。
- **persistent**：prefill 经 CLC（Cluster Launch Control）把不同 s_q tile 分配给常驻 cluster。

**不是**传统 "load→compute→store" 串行 kernel：4 个 WG 同时跑，各扮一个角色，用 `transac_bar_t` 屏障 + ring buffer 互喂数据。这决定了整合模型形式（§5）。

| WG | warp | 角色 | 关键代码 |
|----|------|------|----------|
| WG0 | 0–3 | **Q load + O 写回（epilogue）** | L192–396：TMA load Q→smem；UTCCP smem→tmem；`perform_o_copy_out` 读 tmem O、乘 output_scale、转 bf16、TMA store |
| WG1 | 4–7 | **KV 稀疏 gather (TMA)** | L406–450：按 indices `tma_gather4` 把 K/V tile `[64×512]` bf16 拉进 smem |
| WG2 | 8 | **MMA 引擎（tensor core）** | L550–615：`issue_P` = P=Q·Kᵀ（dual gemm）；`issue_O` = O+=S·V |
| WG2 | 9 | **index→mask 生成** | L645–667：`load_indices_and_generate_mask` |
| WG2 | 10 | **CLC 调度 producer** | L743–752 |
| WG3 | 12–15 | **Softmax（scale & exp）** | L795–920：取 P、masking、rowmax、online-softmax、exp2→S、rescale O、reduce li、算 output_scale/LSE |

数据流（内循环每个 K-block = `B_TOPK=64` token）：
```
index/mask(W9) → KV gather(WG1) → QK MMA(W8) → softmax(WG3) → PV MMA(W8) → [外层每 tile 一次] O 写回(WG0)
```

---

## 2. Stage 划分（建模粒度）

切成 6 个 stage，每个对应一种独立硬件资源：

| Stage | 名称 | 资源类型 | 每次工作量 |
|-------|------|----------|-----------|
| S0 | Prologue（Q load + UTCCP smem→tmem） | 延迟型 | 每 tile 一次，H_Q×D_Q×2B |
| S1 | KV-gather（sparse TMA gather） | HBM 带宽 / TMA gather | 每 block 64×512×2B = 64KB |
| S2 | QK-MMA（P = Q·Kᵀ） | tensor core | `[128×128×512]` tcgen05 |
| S3 | Softmax（exp2/max/rescale） | CUDA core + tmem ld/st | 64×64/thread |
| S4 | PV-MMA（O += S·V） | tensor core | `[128×512×64]` |
| S5 | Epilogue（tmem→smem→TMA store O） | 延迟型 | 每 tile 一次 |

> **关键**：S2、S4 都跑在 warp8 的**同一个** tensor core 上，整合时不能当成两条独立流水线，
> 该资源的 busy = `T_QK + T_PV`。

---

## 3. 依赖图（节点 = 每 block 的操作，边 = barrier + 缓冲距离）

每个 K-block 的 5 个操作：`G_k`(gather) · `MK_k`(mask) · `QK_k` · `SM_k`(softmax+rescale) · `PV_k`。

| 边 | 含义 | barrier | 缓冲深度 = 跨 block 距离 |
|----|------|---------|------|
| `G_k → QK_k` | K 就绪才能算 P | `bar_KV_full` | — |
| `QK_k → SM_k` | P 就绪才能 softmax | `bar_QK_done` (init 1) | 1 |
| **`SM_k → QK_{k+1}`** | softmax 取走 P，tmem 才能被下个 QK 覆写 | `bar_P_empty` (init 256) | **1** |
| `MK_k → SM_k` | mask 用于 softmax | `bar_valid_coord_scales_full` | — |
| `SM_k → PV_k` | S 就绪 + O 就绪 | `bar_S_O_full` (init 256) | 1 |
| **`PV_{k-1} → SM_k`** | rescale_O 必须等上一次 SV 完成 | `bar_SV_done` (init 1) | **1** |
| `PV_k → G_{k+4}` | V 用完才能复用 KV 缓冲 | `bar_KV_empty` | **4** (`NUM_K_BUFS`) |
| `QK_{k+1} ; PV_k` | 同一 TC，程序序串行 | 资源约束 | — |

**Tensor core 程序序**（W8 循环 `issue_P(k)` 再 `issue_O(k-1)`，L597–612）：
```
… PV_{k-1}, QK_{k+1}, PV_k, QK_{k+2}, PV_{k+1} …
```

Softmax 内部两段（用于不同的环）：
- `SMa` = retrieve P 段，结束 arrive `bar_P_empty`（L824）→ 解锁 `QK_{k+1}`。
- `SMlate` = 等 `bar_SV_done`(PV_{k-1}) → 写 S → `rescale_O` → arrive `bar_S_O_full`（L858–872）→ 解锁 `PV_k`。

---

## 4. 流水线图（稳态）

> draw.io 源见 [`flashmla_pipeline.drawio`](flashmla_pipeline.drawio)（两页：Fig A / Fig B）。

### 图 A：资源界主导（TC 跑满，II = T_QK + T_PV）

```
                │◄──────── II (1 block) ────────►│
WG1 (TMA) [   G_{k+1}   ][   G_{k+2}   ][  G_{k+3}  ]      4-deep，跑在前面
W9  (mask)[MK][MK][MK][MK]
W8  (TC)  [QK_k][PV_{k-1}][QK_{k+1}][PV_k][QK_{k+2}][PV_{k+1}]   ← 无气泡
              │QKdone   ▲SV_done  ▲P_empty  ▲S_O_full
WG3 (SM)        [SMa_k][SMlate_k]  [SMa_{k+1}][SMlate_{k+1}]
```
读法：TC 上 QK/PV 交替无气泡 → `II = T_QK + T_PV`。softmax 必须塞进两个窗口：`SMa_k` 在 `QK_{k+1}`
发射前结束（P_empty），`SMlate_k` 在 `PV_k` 发射前结束（S_O_full）。

### 图 B：依赖环主导（softmax 变慢 → TC 出现气泡，II = T_QK + T_SMa）

```
W8 (TC) [QK_k][PV_{k-1}]╳╳╳气泡╳╳╳[QK_{k+1}][PV_k]╳╳╳气泡╳╳╳[QK_{k+2}]
            │QKdone        ▲P_empty(binding!)
WG3(SM)       [──── SMa_k (取P 变长) ────][SMlate_k]  [── SMa_{k+1} ──]
```
读法：`QK_{k+1}` 必须等 `SMa_k` 取走 P（P-tmem 单缓冲，距离 1）→ TC 在气泡处空转。此时
`II = T_QK + T_SMa > T_QK + T_PV`，**TC 没占满也卡住**——这就是 naive max 看不出来的。
同理 `SMlate` 拖长 → 环3 `T_PV + T_SMlate` 成为瓶颈，气泡出现在 PV 之前。

---

## 5. 整合模型：II = max(ResMII, RecMII)

```
II = max(  T_QK + T_PV          ← 图A：TC 资源界 (ResMII)
         , T_QK + T_SMa          ← 环1：P-tmem 单缓冲 (dist 1)
         , T_PV + T_SMlate       ← 环3：O 累加器 rescale 链 (dist 1)
         , 环4：T_PV + T_SMb      ← S 缓冲复用 (dist 1)
         , (T_G+T_QK+T_PV)/4 )   ← 环2：KV 4 缓冲，被距离压住，一般不 binding

T_tile  ≈ T_fill + (N_blk − 1)·II + T_drain ,   N_blk = ceil(topk / 64)
T_kernel ≈ ceil(s_q / N_cluster_concurrent) · T_tile
```

**RecMII（依赖环界）= 各环 (环长 ÷ 跨 block 距离) 的最大值：**

| 环 | 路径 | 环长 | 距离 | 界 |
|----|------|------|------|----|
| 环1 P-tmem | QK_k → SM_k.a → QK_{k+1} | `T_QK + T_SMa` | 1 | `T_QK+T_SMa` |
| 环3 O-rescale | PV_{k-1} → SM_k.late → PV_k | `T_PV + T_SMlate` | 1 | `T_PV+T_SMlate` |
| 环4 S 缓冲 | SM_k → PV_k → SV_done → SM_{k+1} 写S | `T_PV + T_SMb` | 1 | 同量级 |
| 环2 KV 缓冲 | G_k → QK_k → PV_k → G_{k+4} | `T_G+T_QK+T_PV+ε` | 4 | 一般 slack |

设计意图是让图 A 成立（TC 占满）；建模要做的是**用实测段时间判断到底落在图 A 还是图 B**——哪条边最长，哪张图就是真相。

### 为什么要配一个 trace 模拟器
两点让闭式 II 不准：
1. `should_scale_o` 是**数据相关分支**（L837），`rescale_O` 不是每个 block 都触发 → 环3 有效环长随 workload 变。
2. 小 topk 时 fill/drain 占比大，稳态假设不成立。

→ 最终模型 = **资源约束的循环调度模拟**（max-plus 递推）：把上面的边 + 缓冲深度建图，逐 block 推
`ready = max(前驱完成, 缓冲距离对应的释放)`，直接出 `T_tile`，自然涵盖 fill/drain 与分支概率。
闭式 `max(ResMII,RecMII)` 用来交叉验证稳态段。

---

## 6. 需要测什么来喂模型（clock64 / %globaltimer 打戳）

不要只测 "stage busy time"，要拆到 **barrier 段** 粒度，在 W8 / WG3 关键点打戳：

| 段 | 起点 → 终点 | 用途 |
|----|------------|------|
| `T_QK` | `issue_P` 发射 MMA → QK 完成 | ResMII、环1 |
| `T_PV` | `issue_O` 发射 MMA → SV 完成 | ResMII、环3 |
| `T_SMa` | softmax 起点 → arrive `bar_P_empty`(L824) | 环1 |
| `T_SMlate` | wait `bar_SV_done`(L858) → arrive `bar_S_O_full`(L872)，含 `rescale_O` | 环3 |
| `T_SMb` | rowmax+exp+写S 段 | 环4 |
| `T_G` | gather 发射 → `bar_KV_full` | ResMII（随 indices 分布/L2 命中变化） |
| `T_MK` | mask 段 | ResMII |

**判定 A/B**：
- 一阶（只需 busy 时长）：算 `ResMII` 与实测 `II = (T_tile − PE)/N_blk`，比值 ≈1 → 图A，≫1 → 图B。
- 定位是哪条环（需绝对时间轴）：重构 timeline，看 TC 上 QK→QK / PV→PV 之间的气泡对齐 `P_empty` 还是 `S_O_full`。

---

## 7. 现状与卡点（关于"用 clock64 打戳看是哪种"）

### 7.1 代理判定（已完成，用 `fwd` 真实数据）

> ⚠️ 这是**同族 sibling kernel `sparse/fwd`**（B_TOPK=128, d_qk=576）的 B200 真实 profiler 数据，
> **不是**目标 `fwd_for_small_topk`。仅作方法验证 + regime 倾向参考。

bs=1, s_kv=8192, k_tiles=8：
```
busy/firing(ns): QK=264 PV=112 | Kgather=388 Vgather=346 | p_load=111 rowmax=347 exp=639 valid≈1328
ResMII = max(QK+PV=376, Kg=388, Vg=346, softmax≈1097, valid≈1328) ≈ 1.2 us/block
measured II (实测 latency / k_tiles)              ≈ 2.5 us/block
→ measured_II / ResMII ≈ 2.0
```

**结论**：实测每 block 时间 ≈ naive-max(ResMII) 的 **2 倍** → 约一半时间是 max-of-stages 解释不了的气泡
→ **偏图 B（recurrence 耦合显著），不是纯资源界**。这印证了"取各 pipe 最大值不准"的判断。

代理的局限：① 不是目标 kernel；② 现有 profiler 数据只存了 busy **时长**、没存**绝对时间轴**，
所以能判"有气泡"，但不能定位是环1（P-tmem）还是环3（O-rescale）。

现有 v2 模型 [`dsa_stage_model_v2.py`](../baselines/imported/kernel_benchmark/source/experiments/main/dsa_stage_model_v2.py) L42–52
正是只取 `max(loop stages)`（即只有 ResMII，没有 RecMII），靠 wave/overhead 拟合吸收了这个 2× 缺口。

### 7.2 对 `fwd_for_small_topk` 真正打戳的三个硬约束

1. **本机是 Jetson Thor（aarch64），无 B200**；B200 在远程容器 `ds003-flashmla` / `/workspace/code/FlashMLA`，
   不在本地文件系统 → 无法从这里编译/运行。
2. `fwd_for_small_topk/head128/phase1.cuh` **无任何 profiler/clock64 插桩**（grep 为空）；现有插桩只在 `fwd` 上。
3. 它只在 **d_qk=512 且 topk≤1280** 时才被 dispatch（[`sparse_fwd.h`](../baselines/imported/kernel_benchmark/source/thirdparty/FlashMLA/csrc/api/sparse_fwd.h) L221–234；
   small_topk 要求 `HEAD_DIM_512` 特性，d_qk=576 不满足 → 回落到 `fwd`）。现有 benchmark 全是 d_qk=576，从没跑过它。

→ "打戳看 A/B"需：给 small_topk 加 clock64 插桩 → 按 d_qk=512 编译 → 在 B200 上跑带绝对时间轴的 decode。
前两步可离线写好，第三步需 B200。

### 7.3 下一步（待定执行路径）

- [ ] 写 `fwd_for_small_topk/phase1.cuh` 的 clock64 插桩补丁（戳点对齐 §6 表 / 图中每个箭头）。
- [ ] 写带绝对时间轴的 decode + 分析脚本（输出 ResMII / RecMII / A-B 判定 / 气泡定位）。
- [ ] 在 B200（容器 `ds003-flashmla`，d_qk=512、topk≤1280）编译运行。
- [ ] （可选）重抓 `fwd` 的绝对时间轴 profiler，把代理判定从"有气泡"坐实到具体环。

---

## 附：关键事实速查

- 目标 kernel：`csrc/sm100/prefill/sparse/fwd_for_small_topk/head128`，`B_TOPK=64`，`D_QK=512`。
- dispatch 条件：`d_qk==512 && topk<=1280`（否则用 `sparse/fwd`，`d_qk` 支持 512/576）。
- 缓冲深度：`NUM_K_BUFS=4`，`NUM_INDEX_BUFS=4`，P-tmem / O-tmem 单缓冲（距离 1，是主要 recurrence 来源）。
- 整合模型：`II = max(ResMII, RecMII)`，**不是** `max(stages)`。
- 代理 regime 判定（fwd）：`measured_II / ResMII ≈ 2.0` → 偏图 B。
