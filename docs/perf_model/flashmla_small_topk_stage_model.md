# FlashMLA `fwd_for_small_topk` 稀疏 MLA prefill kernel — Stage 性能建模分析

> 目标：把 `csrc/sm100/prefill/sparse/fwd_for_small_topk/head128` 这个 kernel 按流水线角色划分为
> stage，分别测各 stage 在不同 workload 下的性能，再整合成完整 kernel 的性能模型。
>
> 本文档记录到目前为止的分析：kernel 结构、stage 划分、依赖图、流水线图、整合模型（II），
> 以及关于"这个 kernel 到底落在哪种流水线 regime（**图A TC 界 / 图B recurrence 界 / 图C 内存带宽界**）"的判定方法。
> regime 已在 **B200 与 Thor 两平台用同一套 clock64 插桩实测**（见 §0 引用的两份结果文档）。
>
> 关联文件：[`flashmla_pipeline.drawio`](flashmla_pipeline.drawio)（draw.io 源，三页：图A / 图B / 图C）。

---

## 0. 一句话结论（当前进度）

- Kernel 是 **SM100 (Blackwell) 上的 persistent + warp-specialized 稀疏 MLA attention**，4 个 warpgroup 各扮一个流水线角色，靠 barrier + ring buffer 并发互喂。
- 整合模型 `II = max(ResMII, RecMII)`，`T_tile ≈ T_fill + (N_blk−1)·II + T_drain`。**四个定义要钉死**：
  - `ResMII` **不是单一 TC 资源**，而是 **TC ∥ 内存带宽 ∥ WG3 softmax ∥ index/mask producer** 并列取 max：
    `ResMII = max(T_TC_step, T_mem_step, T_WG3_step, T_index_mask)`（§5）。
  - `T_TC_step` 是 W8 的实际 QK/PV 发射步长（含 tcgen/fence/barrier/dual-gemm reduce 等固定气泡），**不是**
    `QK+PV` 的纯理论 MMA 时间；B200 上理论 MMA 约 1084 cyc，而实测 TC-bound II 约 1810 cyc。
  - `T_mem_step` 要区分 **per-cluster fair-share 带宽** 与 **整卡 aggregate 带宽**：
    `T_mem_step = B_mem_block / BW_eff_per_cluster = C_active·B_mem_block / BW_eff_aggregate`。`NUM_K_BUFS=4`
    预取只藏 gather 的延迟，藏不住带宽吞吐。
  - `RecMII` = 跨 block 依赖环（P-tmem / O-rescale / S-buffer / KV-buffer latency），naive max-of-stages 看不见（§4 图 B）。
- **已在两平台用同一套 clock64 插桩实测验证（不再是代理判定）**：
  - **B200**：`T_gather ≪ T_TC_step`（HBM3e ~8 TB/s）→ **TC 资源界（图 A）**，II 对 s_kv 不变；
    rescale 高频触发时滑向 **env3 RecMII（图 B，+27%）**。见 [`flashmla_small_topk_clock64_results.md`](flashmla_small_topk_clock64_results.md)。
  - **Thor (sm_110a)**：LPDDR5X 带宽低 25–30× → `T_gather` 随 s_kv 暴涨、越过 TC 界 → **内存带宽界（图 C / env2）**，
    `s_kv≳4–8K` 时**每 block 85–97% 的 II 是 W8 等 KV-gather**（`T_KV` 戳直测）。见
    [`flashmla_small_topk_thor_vs_b200.md`](flashmla_small_topk_thor_vs_b200.md)。
- **结论**：到底落图 A/B/C **由 workload + 平台共同决定**——`ResMII` 内部先比 TC vs 带宽 vs index/mask
  （平台带宽 × active cluster 数 × s_kv/index locality），再与 softmax recurrence 比。下文 §5 是更新后的闭式模型。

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
| S0 | Prologue（Q load + UTCCP smem→tmem） | 延迟型 / 摊销带宽 | 每 tile 一次，H_Q×D_Q×2B = 128KB/cluster |
| S1 | KV-gather（sparse TMA gather） | **HBM/DRAM 带宽**（资源界，可 binding） | 每 block 64×512×2B = 64KB/cluster（=2 CTA×32KB；MLA 中 V 复用同一 K buffer） |
| S2 | QK-MMA（P = Q·Kᵀ） | tensor core | `[H_Q×B_TOPK×D_K]=128×64×512` = **4.19M MAC** |
| S3 | Softmax（exp2/max/rescale） | CUDA core + tmem ld/st | 64×64/thread；另有 W9 index→mask producer |
| S4 | PV-MMA（O += S·V） | tensor core | `[H_Q×D_V×B_TOPK]=128×512×64` = **4.19M MAC**（= QK） |
| S5 | Epilogue（tmem→smem→TMA store O） | 延迟型 / 摊销带宽 | 每 tile 一次，O≈H_Q×D_V×2B = 128KB/cluster，LSE/max_logits 另有少量标量写 |

> **关键 1**：S2、S4 都跑在 warp8 的**同一个** tensor core 上，整合时不能当成两条独立流水线，
> 该资源的稳态步长是 `T_TC_step = T_QK_step + T_PV_step`。这里的 `step` 是 W8 实际发射时间线上的步长，
> 含 tcgen/fence/barrier/双 GEMM reduce 等固定气泡，**不是**只按峰值 FLOP 算出的纯 MMA 时间。**QK 与 PV 的 FLOP 相等**
> （各 4.19M；标准 attention `d_k=d_v` 必相等），
> 实测 MMA 耗时也相等（`obs_QK≈obs_PV`，比值 0.91）。注意 QK 的 MMA 在 tmem 占 N=B_TOPK×2=128 列，
> 那是 **dual-gemm split-K 布局**（64 token × 2 个 K-partial，`retrieve_mask_and_reduce_p` 相加还原成 64），**不是 128 个 token**；
> 实测 `qk_occ ≈ 2× pv_occ` 是**发射窗口**假象（W8 发 PV 前等 `bar_S_O_full` 落进 qk_occ），与 FLOP 无关（详见 results 文档 §7）。
> **关键 2**：S1（KV-gather）是**独立的内存带宽资源**，与 TC 并列。它的 busy 时间必须写清带宽口径：
> `T_gather = 64KB / BW_eff_per_cluster = C_active·64KB / BW_eff_aggregate`。它**不随预取深度变小**
>（预取只把它的*延迟*藏到 TC 后面，藏不住*吞吐*）。当 `T_gather > T_TC_step` 时，
> 即使 TC 没占满，II 也被 S1 钉在 `T_gather` 上 → 这是 B200 上看不到、Thor 上主导的 regime（§4 图 C、§5）。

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

> draw.io 源见 [`flashmla_pipeline.drawio`](flashmla_pipeline.drawio)（三页：Fig A / Fig B / Fig C）。下方为文本版同图。

### 图 A：资源界主导（TC 跑满，II = T_TC_step）

```
                │◄──────── II (1 block) ────────►│
WG1 (TMA) [   G_{k+1}   ][   G_{k+2}   ][  G_{k+3}  ]      4-deep，跑在前面
W9  (mask)[MK][MK][MK][MK]
W8  (TC)  [QK_k][PV_{k-1}][QK_{k+1}][PV_k][QK_{k+2}][PV_{k+1}]   ← 无气泡
              │QKdone   ▲SV_done  ▲P_empty  ▲S_O_full
WG3 (SM)        [SMa_k][SMlate_k]  [SMa_{k+1}][SMlate_{k+1}]
```
读法：TC 上 QK/PV 交替无 binding 气泡 → `II = T_TC_step`。这里的 `T_TC_step` 是 W8 发射节奏，不是纯 MMA 理论时间。
softmax 必须塞进两个窗口：`SMa_k` 在 `QK_{k+1}`
发射前结束（P_empty），`SMlate_k` 在 `PV_k` 发射前结束（S_O_full）。

### 图 B：依赖环主导（softmax/WG3 变慢 → TC 出现气泡）

```
W8 (TC) [QK_k][PV_{k-1}]╳╳ wait P_empty_k ╳╳[QK_{k+1}]╳╳ wait S_O_full_k ╳╳[PV_k][QK_{k+2}]
            │QKdone_k        ▲P_empty_k            ▲S_O_full_k
WG3(SM)       [──── SMa_k ────][SMtail_k][──── SMlate_k / rescale_O ────][SMa_{k+1}]
                                                       │                         ▲P_empty_{k+1}
```
读法：`QK_{k+1}` 必须等 `SMa_k` 取走 P（P-tmem 单缓冲，距离 1）→ TC 在气泡处空转。此时
`II = T_QK_path + T_SMa > T_TC_step`，**TC 没占满也卡住**——这就是 naive max 看不出来的。
同理 `SMlate` 拖长 → 环3 `T_PV_path + T_SMlate` 成为瓶颈，气泡出现在 PV 之前。

**关键细节：WG3 是一条串行程序序，不是 `SMa` 和 `SMlate` 两条独立 pipe。**代码顺序是
`SMa_k → P_empty_k → rowmax/exp/li → wait SV_done_{k-1} → SMlate_k(rescale_O) → S_O_full_k → SMa_{k+1}`。
因此慢的 `SMlate_k / rescale_O` 有两种影响：
- 直接影响环3：`S_O_full_k` 晚到，W8 发 `PV_k` 前等待。
- 通过 WG3 串行背压影响下一次取 P：`SMa_{k+1}` 晚启动，`P_empty_{k+1}` 晚到，进而可能卡 `QK_{k+2}`。

它**不会**通过 `P_empty_k` 卡 `QK_{k+1}`，因为 `P_empty_k` 在 `SMa_k` 内部、`rescale_O` 之前已经 arrive。
所以图 B 的闭式 `T_QK_path+T_SMa` / `T_PV_path+T_SMlate` 只是两条局部 recurrence 的一阶写法；rescale 高频或块间
`did_rescale[k]` 分布不均时，应使用 §5 的 trace/max-plus 模拟器，把 WG3 串行顺序显式建进去。

### 图 C：内存带宽界主导（gather 喂不上 → TC 空等 KV，II = T_gather）

```
WG1 (TMA) [────────  G_{k+1} (带宽受限，一个 block 就吃满 II)  ────────][──── G_{k+2} ────]
W8  (TC)  [QK_k][PV_{k-1}]╳╳╳╳╳ 气泡：W8 等 bar_KV_full ╳╳╳╳╳[QK_{k+1}][PV_k]╳╳╳ 等 KV ╳╳╳
              ▲KV_full(k) 迟到                              ▲KV_full(k+1) 迟到
WG3 (SM)  [SMa][SMlate]      （softmax 早就空闲，slk1/slk3 ≈ II）
```
读法：DRAM 带宽不足 → 每个 block 的 gather 自身就 ≥ `T_TC_step`，4-deep 预取也填不满 → TC 在每个 QK 发射前
干等 `bar_KV_full`。此时 `II ≈ T_gather`，气泡对齐 **`bar_KV_full`**（不是 softmax 的 P_empty/S_O_full）。
判据：`T_KV`（W8 等 KV 的纯时间）≈ II 且 softmax 裕量 `slk1,slk3` ≈ II。**Thor 大 s_kv 实测即此图**（§0）。

---

## 5. 整合模型：闭式 max 只做筛查，完整模型必须是 max-plus trace

**先给闭式筛查式**（稳态下界 / regime classifier）：
```
II = max(
  # ── ResMII：并列硬件资源，取 max（每条都是“资源 busy 时间”，与缓冲深度无关）──
    T_TC_step                ← 图A：TC 资源界（S2+S4 同一 W8/TC pipeline）
    T_mem_step               ← 图C：内存带宽界（S1 为主；短 topk 时加上 Q/O/indices 摊销）
    T_WG3_step               ← WG3 串行 softmax service time：SMa + SMtail + SMlate（通常有裕量，但 rescale 高频时要保留）
    T_index_mask             ← W9 index→valid-mask producer，通常远小于 TC/KV，但要作为独立 producer 保留
  # ── RecMII：跨 block 依赖环（环长 ÷ 距离）──
    T_QK_path + T_SMa        ← 环1：P-tmem 单缓冲 (dist 1) → 图B
    T_PV_path + T_SMlate     ← 环3：O 累加器 rescale 链 (dist 1) → 图B
    T_PV_path + T_SMb        ← 环4：S 缓冲复用 (dist 1)
    (T_G_latency + T_QK_path + T_PV_path)/4
                              ← 环2：KV 缓冲*延迟*环 (dist 4)；被 4-deep 距离压住，几乎从不 binding
)

T_tile  ≈ T_fill + (N_blk − 1)·II + T_drain ,   N_blk = ceil(topk / 64)
T_kernel ≈ Σ_wave T_tile(C_active_wave)
```

这个 `max(...)` **不是完整调度模型**。它能回答“哪类资源/哪条环可能最长”，但不能完全表达
`QK ↔ SMa ↔ SMlate/rescale ↔ PV` 的相互卡顿，因为这些项共享同一批事件：
- W8 是一条串行程序序：每轮 `issue_P(k)` 之后才 `issue_O(k-1)`；`PV_k` 又必须等下一轮 `QK_{k+1}` 之后才有机会发射。
- WG3 也是一条串行程序序：`SMa_k → SMtail_k → SMlate_k → SMa_{k+1}`；慢 `rescale_O(k)` 会把下一轮
  `P_empty(k+1)` 一起往后推。
- barrier wait 会改变后续相位；局部项如 `T_QK_path+T_SMa`、`T_PV_path+T_SMlate` 不是彼此独立的“可取 max”对象。

因此最终整合模型应是**事件级 max-plus recurrence**。一个足够表达互卡关系的状态图可以写成：

```
# producer resources
KV_full[k]   = schedule_mem_gather(k, after=KV_empty[k-4], bytes=64KB, BW_eff(C_active, locality))
MK_full[k]   = schedule_W9(k, after=mask_empty[k-4], cost=T_index_mask)

# W8 iteration k: program order is QK_k, then PV_{k-1}
QK_issue[k]  = max(W8_ready, P_empty[k-1], KV_full[k])
QK_done[k]   = QK_issue[k] + L_QK_path
W8_ready     = QK_issue[k] + D_QK_issue          # W8 can only enter issue_O after this local work

PV_issue[k-1]= max(W8_ready, S_O_full[k-1], O_empty_if_first)
SV_done[k-1] = PV_issue[k-1] + L_PV_path
KV_empty[k-1]= SV_done[k-1]                      # PV completion releases the KV ring slot
W8_ready     = PV_issue[k-1] + D_PV_issue

# WG3 block k: one serial warpgroup, not independent SMa/SMlate pipes
SMa_start[k] = max(WG3_ready, MK_full[k], QK_done[k])
P_empty[k]   = SMa_start[k] + T_SMa              # arrives before rescale_O(k)
SMmid_done[k]= P_empty[k] + T_SMtail             # retrieve tail + rowmax + exp/li
SMlate_start[k] = max(SMmid_done[k], SV_done[k-1])
S_O_full[k]  = SMlate_start[k] + T_SMlate[k]     # T_SMlate = base + did_rescale[k] * Δ
mask_empty[k]= S_O_full[k]
WG3_ready    = S_O_full[k]

II[k]        = QK_issue[k+1] - QK_issue[k]
T_tile       = max(last O/LSE ready, W8 drain, WG0 epilogue) - tile_start
```

这组递推才能自然出现几种互卡：
- `rescale_O(k)` 慢：先让 `S_O_full(k)` 晚到，卡 `PV_k`；随后 `WG3_ready` 晚，卡 `SMa(k+1)` 和
  `P_empty(k+1)`，再卡 `QK(k+2)`。
- `QK(k+1)` 因 KV 晚到：`PV_k` 即使已有 `S_O_full(k)`，也要等 W8 程序序先走完 `QK(k+1)`。
- `PV(k-1)` 晚：WG3 的 `SMlate(k)` 会停在 `SV_done(k-1)`，进而推迟 `S_O_full(k)` 和下一轮 WG3。

**TC 资源项：**
```
T_TC_step = T_QK_step + T_PV_step
          = T_QK_pure + T_PV_pure + T_w8_issue/fence/barrier/reduce
```
这里的 `T_QK_step/T_PV_step` 是 W8 发射时间线上的稳态步长分量，不能用纯 FLOP 峰值直接替代。
B200 上 QK+PV 的理论 MMA 约 1084 cyc/block，但无 rescale、非 KV-bound 的实测 II 中位数约 1810 cyc；
差额就是发射、barrier、`tcgen05` fence、dual-gemm P reduce/握手等固定气泡。闭式模型里应把这部分吸收到
`T_TC_step`，否则会把 TC-bound Fig A 误判成“缺了一个 recurrence”。

> **关键修正（Thor 实测驱动）：KV-gather 的 binding 项不是环2（延迟环），而是 `T_gather`（带宽资源）。**
> 二者是 S1 的两个不同侧面，务必区分：
> - **环2 `(T_G_latency+T_QK_path+T_PV_path)/4`** 刻画 gather 的**延迟**能否被 `NUM_K_BUFS=4` 预取藏住
>   → 距离 4 给了 4× slack，几乎总成立。
> - **`T_gather`** 刻画 gather 的**吞吐/带宽**：DRAM 每 II 必须给每个 active cluster 吐出一个 block 的 64KB，
>   **预取深度对它无效**（再深的队列也填不快一条带宽受限的管道）。当 `T_gather > T_TC_step`，II 被钉在 `T_gather`。
> 原模型只写了环2、把 S1 判成“一般不 binding”——那只在高带宽平台（B200）成立。低带宽平台（Thor）`T_gather` 主导。

**内存资源项（平台 × workload × active cluster 相关）：**
```
B_mem_block = B_KV + B_indices + (B_Q + B_O + B_lse_aux) / N_blk
            ≈ 64KB + 512B + (128KB + 128KB + small) / N_blk

T_mem_step = B_mem_block / BW_eff_per_cluster(platform, C_active, locality)
           = C_active · B_mem_block / BW_eff_aggregate(platform, C_active, locality)

T_gather   = 64KB / BW_eff_per_cluster
           = C_active · 64KB / BW_eff_aggregate
```
- `B_KV=64KB/cluster` 是两 CTA 合计：每 CTA 只持有半个 `D_K`（32KB），cluster 合起来是 `64×512×2B`。
- `B_indices≈512B/cluster`：prefill 下两个 CTA 各自 load 同一批 64 个 int32 indices 生成本 CTA 的 valid mask。
- `B_Q/B_O` 是每 tile 一次，topk 大时可放进 `T_fill/T_drain`；topk 小时应按 `/N_blk` 摊到每 block。
- `BW_eff` 不只由平台和 `s_kv` 决定，还受 active cluster 数、indices locality/reuse、排序、L2 cache state 影响。
- **B200**：BW_peak ~8 TB/s（HBM3e）→ `T_gather` 即便 η 很低也 ≪ `T_TC_step` → 永不 binding，II 对 s_kv 平。
- **Thor**：BW_peak ~0.27 TB/s（LPDDR5X）。带宽 binding 时稳态**每 II 交付一个 block 的 64KB**，故
  `per-cluster BW_eff = 64KB / II`，`aggregate = C_active·64KB/II`（约 10 个 active cluster）。实测随 s_kv
  在 **~70–160 GB/s（26–59% 峰值）**，随 L2/locality 非单调（如 s_kv=32768 最差 ~71GB/s，s_kv=8192 ~160GB/s）。
  此时 `T_gather ≈ II`（gather 是瓶颈、就是交付周期）。
  > **别用 `T_KV` 算带宽。** `T_KV`（W8 卡在 `bar_KV_full.wait` 的时长）是 gather 延迟里**预取没藏住、漏进 TC 时间线**
  > 的那部分 stall，恒 `< II`（`T_KV = II − W8 不等 KV 的那段`）。它是判 env2 binding 的证据（`T_KV/II≈85–97%`），
  > **不是** gather 执行时间、也不是交付周期；带宽口径必须用 II。用 `64KB/T_KV` 会偏高（旧版误算出 ~106GB/s）。

**RecMII（依赖环界）= 各环 (环长 ÷ 跨 block 距离) 的最大值：**

| 环 | 路径 | 环长 | 距离 | 界 | 实测是否 binding |
|----|------|------|------|----|----|
| 环1 P-tmem | QK_k → SM_k.a → QK_{k+1} | `T_QK_path + T_SMa` | 1 | `T_QK_path+T_SMa` | 否（有裕量，两平台同） |
| 环3 O-rescale | PV_{k-1} → SM_k.late → PV_k | `T_PV_path + T_SMlate` | 1 | `T_PV_path+T_SMlate` | rescale 高频触发时是（B200/Thor 均 +~27–29%） |
| WG3 串行背压 | SMlate_k → SMa_{k+1} → QK_{k+2} | `T_SMlate + T_SMa + ...` | 1 | 需 trace 模拟 | rescale 高频/块间不均时可能显性 |
| 环4 S 缓冲 | SM_k → PV_k → SV_done → SM_{k+1} 写S | `T_PV_path + T_SMb` | 1 | 同量级 | 否 |
| 环2 KV *延迟* | G_k → QK_k → PV_k → G_{k+4} | `T_G_latency+T_QK_path+T_PV_path+ε` | 4 | 一般 slack | 否（延迟被预取藏住；binding 的是带宽 `T_gather`，见上） |

> **为什么环2 是 `(T_G_latency+T_QK_path+T_PV_path)/4`？** 这是循环调度里 recurrence 的通用式
> **`MII(环) = 环路延迟 ÷ 环路迭代距离`**。环2 是 KV 物理缓冲「占用→释放→复用」的回路：
> `G_k → QK_k → PV_k →`（PV_k 用完 V → `bar_KV_empty` 释放该槽）`→ G_{k+4}`。
> - **环路延迟** = 绕一圈链长 = `T_G_latency + T_QK_path + T_PV_path`（前向三条边都同一个 k）。
> - **迭代距离 = 4** = `NUM_K_BUFS`：只有「释放给 `G_{k+4}`」这条回边跨 block，且因为缓冲是 4 深 ring、
>   block k 的槽要 4 个 block 后才轮到 `G_{k+4}` 复用 → 这条回边的迭代距离 = 4（前向边距离 0）。
>
> 约束即 `start(G_{k+4}) ≥ end(PV_k)` → 每 4 个 block，PV 完成时间至少前进一个链长 → 摊到每 block = `链长/4`。
> **物理直觉**：4 个 KV 缓冲让连续 4 个 block 的 `gather→QK→PV` 链同时在飞（流水重叠），链长被摊到 4 个 block 上。
> 若只有 1 缓冲（距离 1）则零重叠、`II = T_G+T_QK+T_PV`；4 缓冲 → `/4`，压得很小，所以这条环**几乎从不 binding**。
>
> ⚠️ **`/4` 只对*延迟*有效，对*带宽*无效。** 这条环刻画 gather 的*往返延迟*能否被 4-deep 预取藏住（藏得住）；
> 但再多缓冲也不会让 DRAM 吐字节更快。真正在 Thor 上 binding 的是**带宽吞吐项** `T_gather = 64KB/BW_eff_per_cluster`
> （每 II 必须交付 64KB，预取藏不住吞吐），不是这条延迟环——所以二者在模型里分开列（§上方 ResMII 的 `T_mem_step`）。
> 同理环1/环3/环4 距离=1（P-tmem / O-tmem / S 单缓冲），分母是 1，所以它们才是常 binding 的那几条。

设计意图是让图 A 成立（TC 占满）；建模要做的是**用实测段时间判断落在图 A / 图 B / 图 C**——
先在闭式筛查里比较 `T_TC_step`、`T_mem_step`、`T_WG3_step`、`T_index_mask` 和各 recurrence 候选，
再用 max-plus trace 复核具体相位和互卡路径。

### 环3（rescale_O）建模：触发模式 × 单次成本 —— 两个正交因子，跨平台分别处理

环3 的环长是 `T_PV_path + T_SMlate`，而 `T_SMlate` 是否含 `rescale_O` 由**数据相关分支** `should_scale_o` 决定
（`cur_pi_max − mi > 6.0`，`cur_pi_max = rowmax(Q·Kᵀ)·sm_scale_div_log2`）。把它拆成两个**正交**因子：

```
T_SMlate(platform, k) = T_SMlate_base(platform)  +  did_rescale[k] · ΔT_rescale(platform)
                        └─ 硬件相关：每平台测一次 ─┘     └─ 数据相关：平台无关，采一次复用 ─┘
聚合：E[T_SMlate] = T_SMlate_base + f_rsc · ΔT_rescale  ,   f_rsc = mean_k did_rescale[k]
环3 RecMII = T_PV_path + E[T_SMlate]
```

- **`did_rescale[k]` / `f_rsc`：数据决定、平台无关 → 在任一平台（B200 或 Thor）采一次，复用到其它平台。**
  因为 `P=Q·Kᵀ` 走同一条 tcgen05 2-SM UMMA ISA（fp32 累加），同输入两平台结果一致 → 分支判定一致。
  实测佐证（同一 ramped-K，固定 seed）：B200 vs Thor 的 `rsc%` 逐档吻合（0/8/25/—/100/100/100），
  仅 ramp=4 处 67% vs 75% ——恰好卡在 `>6.0` 阈值附近的 block 因 bf16/fp32 低位差异翻转（**约 ±1 个边界 block**），
  远离阈值的强/弱触发区完全一致。
- **`T_SMlate_base` / `ΔT_rescale`：硬件相关 → 每平台各测一次。** 实测 B200 `base≈190`、`base+Δ≈870`（Δ≈680 cyc）；
  Thor `base≈190–198`、`base+Δ≈920`（Δ≈720 cyc）。两者 cycle 接近（都是 O 累加器 `[64×512]` 的 tmem
  read-scale-write、per-SM 吞吐相近），但换算 ns 会因时钟（1.26 vs 1.85 GHz）不同。

> **关键 caveat：`f_rsc` 的 key 是「数据分布」，不是「(s_q, s_kv, topk) 形状」。** ramp 探针已证明同形状、
> 不同 K 幅度分布 → `f_rsc` 从 0 到 100%。所以采集 `f_rsc` 要用**代表性推理数据**，不能用张量形状索引。
> 现有 sweep 的合成 testcase 被 /10 缩放 → `f_rsc=0`，真实推理数据需另采。

**工具支持**：`tools/eval/measure_stages.py` 会额外用 instrumented FlashMLA profiler 只采
`DID_RESCALE` slot，把逐 block `did_rescale[k]` 位图写到 stage JSON 的
`workload_signals.rescale_patterns`。该位图是 workload/data-dependent 信号，不是 stage timing；
full-kernel profiler 里的其它 timing 字段仍禁止进入预测。`prof_rescale_probe.py` 可在 rescale 高频区给出
`base+Δ`。于是建模时：**`did_rescale[k]` 从 stage JSON 的 workload signal 读，`base`/`Δ` 各平台自测**，
组合出该平台的环3界。
采集前会把 Python/NumPy/torch/CUDA RNG 重置为 `--rescale-seed`（默认 0），并把同一 seed 传给
`lib.TestParam`，所以位图不会随 sweep 顺序漂移。

### 5.x stage-ukernel 驱动的模型评估（实现）

模型的每个 stage 耗时**必须来自隔离 stage ukernel 实测**（`stages/flashmla/prefill/small_topk/`），
不再用硬编码 preset：

```
# 1) 在锁频 GPU 上跑 stage ukernel，收集 clock64 段时间；
#    同时采集 workload 的 DID_RESCALE 位图 -> stages json
.venv/bin/python tools/eval/measure_stages.py            # -> tools/eval/result/stages_b200_1200Mhz.json
# 2) 用实测 stage 喂模型，出 II / kernel 预测，与 tools/baseline 实跑对照
.venv/bin/python tools/eval/small_topk_stage_model.py --stages tools/eval/result/stages_b200_1200Mhz.json --platform b200
```

stage ukernel → 模型量 的映射（§5/§6）：

| 模型量 | 来源 stage ukernel（`--json`） | 备注 |
|--------|------------------------------|------|
| `T_TC_step` | 默认 `tc_issue.tc_issue_step_env_cont`（finite source-role background；fallback 到 `env` / `solo` / `cont`） | ResMII 的 TC 项；`tc_step` 禁止作为预测输入 |
| `D_QK_issue` / `D_PV_issue` | 默认 `tc_issue.qk_issue_window_env_cont` / `pv_issue_window_env_cont`（同上 fallback） | trace 里 W8 程序序；`SOLO` 给 W8 本地 issue floor，`env_cont` 是 W8/WG3 feedback + 源角色 WG1/W9 pressure |
| W8 ready fixed bubbles | `tc_barrier` 的 `p_empty_ready_cont` / `s_o_full_ready_cont` / `kv_expect_ready_cont` / `kv_empty_arrive_cont` | trace 中显式加到 `issue_P`/`issue_O` 事件，不只用于 screening |
| `T_QK_path` / `T_PV_path` | `qk_mma` / `pv_mma` 的 completion path：优先使用 `obs_src_env`，再回退到 `obs_wg3_env` / `obs_env` / isolated/historical 字段 | 环1 / 环3；`obs_src_env` = full WG3 consumer path + finite WG1/W9 source-role background |
| `T_SMa` / `T_SMtail` / `T_SMlate(base\|rsc)` | `softmax` 的 barrier 子段（`t_sma`/`t_smtail_base`/`t_smlate_base`/`t_smlate_rsc`） | 环1 / 环3；rescale 拆 base+Δ |
| `did_rescale[k]` | `workload_signals.rescale_patterns` 的 `DID_RESCALE` 位图 | workload/data-dependent；不是 timing；`--rescale-frac` 仅做显式 scenario override |
| `T_WG3_step` | `softmax` 的 `t_sma + t_smtail + t_smlate` | WG3 串行 service time / 背压项 |
| `T_gather` / `T_G_latency` | `kv_gather.gather` | ResMII 内存项 / 环2 |
| `T_KVwait_min` | `kv_gather.w8_kv_wait` | W8 跨 WG 等 `bar_KV_full` 的可见 tail/wakeup；作为 trace 中正 KV wait 的下界，不读 profile `T_KVwait` |
| `T_index_mask` | `index_mask` | W9 index→valid-mask producer |
| `T_fill` / `T_drain` | `qload_utccp` / `epilogue` | prologue / epilogue 摊销 |
| primitive diagnostics | `tc_barrier` / `tc_fence` | 用于 sanity check 和组合 `T_TC_step`，不直接替代 trace |

> **profile 输入约束**：`docs/perf_model/flashmla_small_topk_clock64_results*.json` 只能作为 evaluation workload：
> 使用 `s_q/s_kv/topk` 和 `agg_cycles.II` 算误差。里面的 `obs_QK/obs_PV/T_SMa/T_SMlate/T_KVwait/rescale_frac/did_rescale`
> 都是分析辅助字段，禁止作为预测输入；缺少的预测量必须来自 stage ukernel、stage JSON 的 workload signal、
> 或显式 CLI scenario override。

> **强约束**：`tc_step` 是 integration probe，已经过于接近源 kernel；它可以保留做诊断，但禁止作为
> prediction input。模型需要的 W8 本地窗口由 `tc_issue` 提供，ready/wait primitive 由 `tc_barrier`
> 提供，QK/PV completion path 仍由 `qk_mma` / `pv_mma` 提供；新版 QK/PV stage 额外输出
> `obs_wg3_env`。QK 语义是两 CTA 的完整 WG3 等待 `QK_done`、取走 P、并释放 `P_empty`；
> PV 语义是两 CTA 的完整 WG3 等待 `SV_done` 并释放 `S_O_full`，后续 SMlate 由 `softmax`
> stage 单独建模，避免双算。
> 模型优先使用该源语义字段；`obs_cont` 仅作为历史 JSON 兼容 fallback，不再由新 stage kernel 采集。

> **当前精度与已知缺口（B200@1200MHz）**：stage 集合现在已经补上 WG3 `SMtail` 拆分、W9 `index_mask`
> producer、W8 `tc_issue` primitive，以及 W8 ready fixed bubbles。默认预测改为 max-plus trace；闭式
> `max(ResMII, RecMII)` 只保留为 regime screening。`tc_issue` 保留 `SOLO`、`env`、`env_cont`
> 等模式：`SOLO` 是 W8 本地 issue floor，`env` 捕获 W8/WG3 feedback；
> 默认 `env_cont` 使用有限 source-role background（WG1/W9/CLC-like），不再使用 free-running smem hammer。
> 当前默认合成 sweep（seed=0）现场采到的
> `did_rescale[k]` 全为 0，因此这组 B200 residual 不是由真实 rescale 触发解释的。

### 为什么要配一个 trace 模拟器
五点让闭式 II 不准：
0. W8 与 WG3 都有串行程序序，`QK/SMa/SMlate/PV` 共享事件；`max(环1, 环3, 资源项)` 会丢掉相位耦合。
1. `should_scale_o` 是**数据相关分支**（L837），`rescale_O` 不是每个 block 都触发 → 环3 有效环长随 workload 变。
   → 用上面拆出的逐 block `did_rescale[k]` 位图（跨平台复用）直接喂模拟器，比闭式的 `f_rsc` 聚合更准（保留块间分布）。
2. 小 topk 时 fill/drain 占比大，稳态假设不成立。
3. `T_mem_step` 依赖 `C_active` 的 bandwidth fair-share；Thor 这类 memory-bound 平台上，不同 wave/occupancy 会改变每个 cluster
   的有效 gather 等待时间。
4. `T_index_mask` 和 Q/O/LSE 的摊销项通常小，但在短 topk 或低带宽平台上会从“fill/drain 常数”变成可见的 per-block 项。

→ 最终模型 = **资源约束的循环调度模拟**（max-plus 递推）：把上面的边 + 缓冲深度建图，逐 block 推
`ready = max(前驱完成, 缓冲距离对应的释放)`，`T_SMlate[k] = base + did_rescale[k]·Δ`（位图借平台、base/Δ 本平台），
`T_mem_step[k]` 按当前 wave 的 `C_active` 和 index locality 取值，直接出 `T_tile`。闭式 `max(ResMII,RecMII)`
用来交叉验证稳态段。

---

## 6. 需要测什么来喂模型（clock64 / %globaltimer 打戳）

不要只测 "stage busy time"，要拆到 **barrier 段** 粒度，在 W8 / WG3 关键点打戳：

| 段 | 起点 → 终点 | 用途 |
|----|------------|------|
| `T_TC_step` | 默认 `tc_issue_step_env_cont`，fallback 到 `tc_issue_step_env/solo/cont`；可用 `--tc-issue-mode env` 显式切换 | ResMII 的 TC 项；由 primitive stage 组合，禁止用 `tc_step` |
| `D_QK_issue` / `D_PV_issue` | `tc_issue` 内 `ISSUE_P(k)→ISSUE_O(k-1)` / `ISSUE_O(k-1)→ISSUE_P(k+1)`，默认用 `env_cont` | trace 里 W8 程序序；`SOLO` 测 local floor，`env_cont` 测 WG3 feedback + source-role pressure |
| `T_QK_path` | `issue_P` 发射 MMA → QK 完成 / 或 simulator 中 QK 路径延迟 | 环1 |
| `T_PV_path` | `issue_O` 发射 MMA → SV 完成 / 或 simulator 中 PV 路径延迟 | 环3、环4 |
| `T_QK_pure/T_PV_pure` | W8 发射 MMA → 等自己发的 MMA retire（可选串行化探针） | 只做 FLOP/TC 吞吐 sanity check，不直接替代 `T_TC_step` |
| `T_SMa` | softmax 起点 → arrive `bar_P_empty`(L824) | 环1 |
| `T_SMlate` | wait `bar_SV_done`(L858) → arrive `bar_S_O_full`(L872)，含 `rescale_O` | 环3 |
| `T_SMb` | rowmax+exp+写S 段 | 环4 |
| `T_G_latency` | gather 发射 → `bar_KV_full` | 环2延迟项（受 `NUM_K_BUFS=4` 压低） |
| **`T_KV`** | **`KV_WAIT`(过 `bar_P_empty`后) → `ISSUE_P`(过 `bar_KV_full.wait`后)** | **图C：W8 卡在 `bar_KV_full` 的 stall**（=预取没藏住的 gather 延迟，env2 binding 证据 `T_KV/II`；**≠ gather 执行时间，≠ 交付周期 II**；带宽用 64KB/II）。profile 里的 `T_KVwait` 只做验证；预测用 stage `kv_gather.w8_kv_wait` 作为正等待下界 |
| `T_index_mask` | W9 load indices + generate valid mask → `bar_valid_coord_scales_full` | ResMII 的 index/mask producer 项 |
| `B_mem_block, C_active, BW_eff` | 由 workload / wave / `T_KV` 反推 | `T_mem_step = C_active·B_mem_block/BW_eff_aggregate` |

**判定 A/B/C**（已落地为 [`tools/prof_small_topk.py`](../../tools/prof_small_topk.py) + `compare_thor_b200.py`）：
- 一阶：算 `ResMII=max(T_TC_step, T_mem_step, T_WG3_step, T_index_mask)` 与实测 `II`，比值 ≈1 → 资源界（图A/C 或 WG3 service bound）；
  ≫1 且 softmax 边卡 → 图B。
- **区分图 A vs 图 C**：看 `T_KV/II`。`<20%` → 图A（TC 界）；`≥45%` → 图C（带宽界，gather 占满 II）。
  另：II 随 s_kv 上升 ⇒ 带宽界；II 对 s_kv 平 ⇒ TC 界。
- 区分图 B 是哪条环（需绝对时间轴）：看 TC 上 QK→QK / PV→PV 气泡对齐 `P_empty`（环1）还是 `S_O_full`（环3）。

---

## 7. 现状与卡点（关于"用 clock64 打戳看是哪种"）

> **⚠️ 本节为历史记录，已被实测取代。** §7.2 的三个硬约束全部失效：本机现为 **Thor（sm_110a）+ 远端 B200** 均可编译运行；
> small_topk 已加 clock64 插桩并在 **两平台实测**。结论见 §0 引用的
> [`flashmla_small_topk_clock64_results.md`](flashmla_small_topk_clock64_results.md)（B200）与
> [`flashmla_small_topk_thor_vs_b200.md`](flashmla_small_topk_thor_vs_b200.md)（Thor + 逐 stage 对比 + `T_gather`/`T_KV` 实测）。
> 下面保留是为了记录方法演进（代理判定 → 直测）。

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
- 整合模型：`II = max(ResMII, RecMII)`，且 **`ResMII = max(T_TC_step, T_mem_step, T_WG3_step, T_index_mask)`**
  （TC ∥ 内存带宽 ∥ WG3 softmax ∥ index/mask 四条资源），**不是** `max(stages)`；WG3 内部
  `SMa/SMlate` 是串行程序序，rescale 慢会背压下一轮 `P_empty`。
- `T_gather = 64KB/BW_eff_per_cluster = C_active·64KB/BW_eff_aggregate`，**预取藏延迟不藏带宽** → 低带宽平台会让 S1 binding（图 C）。
- **跨平台实测**（同一插桩）：B200 → 图 A（TC 界，II 对 s_kv 平；rescale 高频→图 B env3 +27%）；
  Thor → s_kv 小时图 A、s_kv≳4–8K 时**图 C（带宽界，`T_KV` 占 II 85–97%；有效带宽 `64KB·C_active/II`≈70–160 GB/s≈26–59% 峰值）**。
  注：`T_KV` 是 W8 等 KV 的 stall（env2 binding 证据），带宽口径用稳态周期 II（`64KB/II`），别用 `T_KV`。
- 代理判定（fwd，B200，`measured_II/ResMII≈2.0`）**已不用于目标 kernel**——small_topk 在常规数据下是图 A，不是图 B。
