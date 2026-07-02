# FlashMLA `fwd_for_small_topk` prefill warp-role timing diagrams

> 目的：把 `fwd_for_small_topk/head128/phase1.cuh` 中不同 warp / warpgroup 的职责，按时间线展开到一份独立文档里。
> 这份文档不替代 [`flashmla_small_topk_stage_model.md`](flashmla_small_topk_stage_model.md) 的 II/RecMII 模型；它只回答：
> 每类 warp 在一个 tile 内何时工作、等哪个 barrier、释放哪个 barrier，以及这些边如何组成稳态流水线。

代码锚点：[`phase1.cuh`](../../3rdparty/FlashMLA/csrc/sm100/prefill/sparse/fwd_for_small_topk/head128/phase1.cuh)

draw.io 源图：[`flashmla_small_topk_warp_timeline.drawio`](flashmla_small_topk_warp_timeline.drawio)

---

## 1. 角色表

Prefill 下每个 cluster = 2 CTA，512 threads = 16 warp = 4 warpgroup。核心 steady-state 内循环以
`B_TOPK=64` 个 topk token 为一个 block，下面用 `k` 表示第 k 个 topk block。

| 角色 | warp | 代码区域 | 主要工作 | 关键 barrier |
|---|---:|---|---|---|
| WG0 | W0-W3 | L193-L397 | tile 级 Q load、UTCCP Q→tmem；上一 tile 的 O/LSE 写回 | `bar_sQ_full`, `bar_tQ_empty/full`, `bar_tOut_empty/full`, `bar_li_full/empty` |
| WG1 | W4-W7 | L398-L451 | prefill KV sparse TMA gather，4-deep `K[]` ring | `bar_KV_empty/full[i]` |
| WG2.MMA | W8, CTA0 | L538-L657 | tensor core 发射者：`issue_P(k)` QK，再 `issue_O(k-1)` PV | `bar_P_empty`, `bar_KV_full`, `bar_QK_done`, `bar_S_O_full`, `bar_SV_done`, `bar_KV_empty` |
| WG2.mask | W9 | L685-L709 | index valid-mask producer，4-deep mask ring | `bar_valid_coord_scales_empty/full[i]` |
| WG2.CLC | W10 | L783-L794 | persistent CLC query producer | `bar_clc_empty/full` |
| WG3 | W12-W15 | L829-L980 | softmax：读 P、mask/reduce、rowmax/exp、写 S、可选 rescale O、reduce li/LSE | `bar_QK_done`, `bar_P_empty`, `bar_SV_done`, `bar_S_O_full`, `bar_valid_coord_scales_*`, `bar_li_*` |

> W11 在 prefill 热路径里没有独立 producer 角色；W10 只做 tile 调度，不参与每个 K-block 的数值流水线。

---

## 2. 读图约定

```
time ---->
[work]       本 warp 正在做实质工作
(wait X)     等待 barrier X；若该 wait 变长，就是该边在 W8 时间线上显性冒泡
--> X        arrive / commit X，使下游可继续
G_k          KV gather for block k
MK_k         valid-mask for block k
QK_k         P_k = Q K_k^T
SMa_k        softmax 前半段：等 QK_done，取 P，arrive P_empty
SMlate_k     softmax 后半段：等 SV_done，写 S，可选 rescale O，arrive S_O_full
PV_k         O += S_k V_k
```

W8 的程序序是最重要的主轴：

```
... QK_k ; PV_{k-1} ; QK_{k+1} ; PV_k ; QK_{k+2} ; PV_{k+1} ...
```

也就是说，一个 W8 循环迭代 `k` 先发 `QK_k`，再发上一个 block 的 `PV_{k-1}`。QK/PV 共用同一条 TC 发射链，
因此模型里的 TC 资源项是 `T_TC_step = QK + PV + W8 固定开销/等待`。

---

## 3. Tile 级外层时间线

WG0 是 tile 级角色，不是每个 K-block 都重复同样工作。它把当前 tile 的 Q 送进 tmem，同时把上一 tile 的 O 写回。

```
time ------------------------------------------------------------------------->

WG0/W0-W3       [TMA load Q_t -> smem.Q]
                (wait bar_sQ_full)
                (wait bar_tQ_empty)
                [UTCCP smem.Q -> tmem.Q] --> bar_tQ_full(t)
                [if exists previous tile: wait li/tOut, tmem.O -> smem.Q -> TMA store O_{t-1}]

WG1/W4-W7                         [G_0][G_1][G_2][G_3] ...      [G_{N-1}]
W9                                [MK_0][MK_1][MK_2] ...        [MK_{N-1}]
W8/CTA0                    (wait bar_tQ_full)
                                  [QK_0][QK_1][PV_0][QK_2][PV_1] ... [QK_{N-1}][PV_{N-2}][PV_{N-1}]
                                                                                       --> bar_tOut_full(t)
WG3/W12-W15                       [SM_0][SM_1][SM_2] ...      [SM_{N-1}]
                                  [reduce li / output_scale / LSE] --> bar_li_full(t)

WG0 drain                                                              (wait bar_tOut_full, bar_li_full)
                                                                        [O_t copy-out + TMA store]
```

Tile 边界上的关键点：

- `bar_tQ_full`：WG0 完成 Q 的 UTCCP 后释放，W8 才能开始本 tile 的 QK。
- `bar_tOut_empty`：WG0 从 tmem O 读完上一轮/本轮输出后释放，W8 第一条 PV 才能初始化/覆盖 O accumulator。
- `bar_tOut_full`：W8 内层所有 PV 完成后释放，WG0 才能做 O copy-out。
- `bar_li_full`：WG3 完成 `li` reduce 和 output scale 后释放，WG0 写 O 时需要它。

---

## 4. Steady-state per-block 总图

下面是内层 block 的稳态图，突出所有角色之间的交接。实际实现里 WG1/W9 通常跑在 W8 前面；图中把它们与 W8/WG3 对齐，
方便看依赖边。

```
time ----------------------------------------------------------------------------------------->

WG1 W4-W7   (wait KV_empty[k+4]) [load indices + TMA gather G_{k+4}] --> KV_full[k+4]
            (4-deep ring: G producer can run several blocks ahead of W8)

W9          (wait mask_empty[k+1]) [MK_{k+1}: load indices, make valid mask] --> mask_full[k+1]

W8 CTA0                         (wait P_empty[k-1])
                                (wait KV_full[k])
                                [ISSUE QK_k] ------------------------------> QK_done[k]
                                                                     (wait S_O_full[k-1])
                                                                     [ISSUE PV_{k-1}]
                                                                     --> SV_done[k-1]
                                                                     --> KV_empty[k-1]

WG3 W12-W15                                     (wait mask_full[k])
                                                (wait QK_done[k])
                                                [SMa_k: tmem P load, mask, P reduce]
                                                --> P_empty[k]
                                                [rowmax + exp + li update]
                                                (wait SV_done[k-1])
                                                [SMlate_k: store S_k, optional rescale O]
                                                --> S_O_full[k]
                                                --> mask_empty[k]

W8 next                                                                      (wait P_empty[k])
                                                                             (wait KV_full[k+1])
                                                                             [ISSUE QK_{k+1}]
```

同一张图也能读出三条最重要的显性 W8 等待：

- `bar_KV_full[k]` 迟到：W8 在 `QK_k` 前等 KV；Thor 大 `s_kv` 时这一段膨胀。
- `bar_P_empty[k-1]` 迟到：WG3 没及时取走上一 block 的 P，`QK_k` 不能覆写 P tmem。
- `bar_S_O_full[k-1]` 迟到：WG3 没及时写好 S / rescale O，`PV_{k-1}` 不能发射。

---

## 5. W8 细化时间线：TC 发射者

代码顺序：`issue_P(k, 0)` 在 L563-L600，`issue_O(k-1, -1)` 在 L602-L633，循环在 L635-L651。

```
time -------------------------------------------------------------------->

iteration k:

W8  (wait bar_P_empty phase for P tmem reuse)
    (wait bar_KV_full[k_buf])          <-- env2 / KV gather stall if this grows
    [tcgen05_after_thread_sync]
    [ISSUE_P(k): utcmma_ts QK] --------> bar_QK_done

    (if k == last-1) --> bar_tQ_empty

    (wait bar_S_O_full phase)          <-- env3 / O-rescale-chain stall if this grows
    (if first PV: wait bar_tOut_empty)
    [tcgen05_after_thread_sync]
    [ISSUE_O(k-1): utcmma_ss PV] ------> bar_SV_done
                                      --> bar_KV_empty[(k-1) % NUM_K_BUFS]

    rs.update()
```

W8 的两个发射点定义了 profiler 里的主时间轴：

```
II[k] = ISSUE_P[k+1] - ISSUE_P[k]
qk_occ window = ISSUE_O[k-1] - ISSUE_P[k]
pv_occ window = ISSUE_P[k+1] - ISSUE_O[k-1]
```

注意：`qk_occ` / `pv_occ` 是 W8 发射窗口，不是纯 MMA 执行时间。比如 `bar_S_O_full` 等待会落进
`ISSUE_P(k) -> ISSUE_O(k-1)` 这个窗口，使 `qk_occ` 看起来比 `pv_occ` 大。

---

## 6. WG3 细化时间线：softmax warpgroup

代码顺序：L846-L936 是每个 block 的 softmax 主体；L946-L970 是 tile 末的 `li/LSE` 收尾。

```
time ---------------------------------------------------------------------------------->

WG3 per block k:

    (wait bar_valid_coord_scales_full[k])     <-- W9 mask
    (wait bar_QK_done phase)                  <-- W8 QK completion
    [SMa_k begins]
        [retrieve_mask_and_reduce_p: tmem P -> registers, mask, cross-warp reduce]
        --> bar_P_empty[k]                    <-- W8 may now reuse P tmem for QK_{k+1}
    [SMa tail]
        [rowwise max across paired warps]
        [should_scale_o decision]
        [get_s_from_p: exp2, S, li update]

    (wait bar_SV_done phase)                  <-- W8 PV_{k-1} completion; O is ready to rescale
    [SMlate_k begins]
        [store S_k to smem.S]
        [optional rescale_O(tmem.O)]          <-- data-dependent, can make env3 binding
        [fence shared]
        --> bar_S_O_full[k]                   <-- W8 may now issue PV_k
        --> bar_valid_coord_scales_empty[k]

tile end:
    (wait bar_li_empty)
    [reduce li across paired CTA rows]
    [compute output_scale, max_logits, lse]
    --> bar_li_full
```

两个 softmax 子段对应两个不同依赖环：

```
QK_k done -> SMa_k -> P_empty[k] -> QK_{k+1}
PV_{k-1} done -> SMlate_k -> S_O_full[k] -> PV_k
```

`SMa` 慢会卡 `bar_P_empty`，气泡出现在下一次 QK 前；`SMlate` 慢会卡 `bar_S_O_full`，气泡出现在 PV 前。
rescale_O 高频触发时，变长的是 `SMlate`，所以最先压中的是 O-rescale 链。

---

## 7. WG1 与 W9：两个 producer ring

WG1 和 W9 都是 producer，只是资源和 ring 不同。它们不走 TC 主链，但任何一个 producer 迟到都可能让 W8/WG3 等待。

### 7.1 WG1 KV gather ring

代码顺序：L413-L450。

```
time ---------------------------------------------------------------------------------->

WG1 block k:
    [load 64 topk indices from global indices]
    (wait bar_KV_empty[k % 4])
    [tma_gather4_cta_group_2 for K/V payload, 64KB per cluster]
    --> bar_KV_full[k % 4]
    rs.update()

ring slots:
    slot 0: k,     k+4,  k+8,  ...
    slot 1: k+1,   k+5,  k+9,  ...
    slot 2: k+2,   k+6,  k+10, ...
    slot 3: k+3,   k+7,  k+11, ...
```

释放回边来自 W8 的 PV：

```
G_k fills K[k%4] -> QK_k reads K -> PV_k reads V -> W8 arrives KV_empty[k%4] -> G_{k+4} may reuse slot
```

所以 `NUM_K_BUFS=4` 藏的是 gather latency；如果平台内存带宽不足，稳态仍然必须每个 `II` 交付一个 64KB block，
这就是 `T_mem_step` / `T_gather` 资源项。

### 7.2 W9 valid-mask ring

代码顺序：L685-L709。

```
time -------------------------------------------------------------------->

W9 block k:
    [load indices, compare against s_kv/topk_length, make validness mask]
    (wait bar_valid_coord_scales_empty[k % 4])
    [store smem.is_k_valid[k % 4]]
    --> bar_valid_coord_scales_full[k % 4]
    rs.update()

WG3 block k:
    (wait bar_valid_coord_scales_full[k % 4])
    [consume mask during retrieve_mask_and_reduce_p]
    ...
    --> bar_valid_coord_scales_empty[k % 4]
```

Prefill 模式下 W9 只生成 valid mask；decode 路径还会生成 TMA coordinates 和 scales，但那不是本文目标。

---

## 8. W10 CLC：tile 调度 producer

W10 在 prefill 下只负责 persistent worker 的下一 tile 查询；它不在每个 K-block 的数值依赖环上。

```
time ------------------------------------------------------------->

W10 per outer tile:
    (wait bar_clc_empty for previous response storage)
    [issue_clc_query_multicast_cluster_all]
    --> bar_clc_full

all run_outer_loop users:
    after finishing current tile:
        (wait bar_clc_full)
        [read clc_response_obj]
        --> bar_clc_empty
```

如果模型只讨论 inner block 的 II，W10 可以视为 tile 边界开销；如果讨论极小 topk 或短 `s_q`，CLC 与 fill/drain 才会更显眼。

---

## 9. 三种瓶颈在 warp 时间线上的形态

这三张小图对应主模型里的 Fig A/B/C，但按 warp 角色重画。

### 9.1 TC / W8 固定步长主导

```
time ---------------------------------------------------------------->
WG1     [G_{k+2}]        [G_{k+3}]        [G_{k+4}]        (ahead)
W9      [MK_k][MK_{k+1}][MK_{k+2}]
W8             [QK_k][PV_{k-1}][QK_{k+1}][PV_k][QK_{k+2}]
WG3               [SMa_k][SMlate_k] [SMa_{k+1}][SMlate_{k+1}]
```

特征：`KV_full`、`P_empty`、`S_O_full` 都在 W8 需要前到达。`II` 基本等于 W8 自己的 TC 发射步长。

### 9.2 softmax recurrence 主导

```
time -------------------------------------------------------------------->
W8      [QK_k][PV_{k-1}] .... wait P_empty/S_O_full .... [QK_{k+1}][PV_k]
WG3        [------ SMa_k or SMlate_k grows ------] --> required barrier late
```

特征：W8 的显性等待是 `bar_P_empty` 或 `bar_S_O_full`。rescale_O 高频触发时，通常是 `bar_S_O_full` 迟到，
气泡落在 PV 发射前。

### 9.3 KV gather / memory 主导

```
time ------------------------------------------------------------------------>
WG1     [------------- G_k is bandwidth-limited -------------][----- G_{k+1}]
W8                  .... wait KV_full[k] .... [QK_k][PV_{k-1}]
WG3                                      [SMa_k][SMlate_k]     (often has large slack)
```

特征：W8 的显性等待是 `bar_KV_full`；WG3 往往很早完成，`P_empty/S_O_full` 有大裕量。Thor 大 `s_kv` 实测就是这个形态。

---

## 10. Barrier 边速查

| Producer | Consumer | 边 | 图上含义 |
|---|---|---|---|
| WG0 | W8 | `bar_tQ_full` | Q 已经从 smem 送到 tmem，W8 可开始 QK |
| WG1 | W8 | `bar_KV_full[k%4]` | K/V block k 已经 gather 到 smem |
| W8 | WG3 | `bar_QK_done` | P_k 已由 QK MMA 写入 tmem |
| WG3 | W8 | `bar_P_empty` | P tmem 已被 softmax 取走，可给下个 QK 覆写 |
| W8 | WG3 | `bar_SV_done` | PV_{k-1} 已更新 O，WG3 可按需 rescale O |
| WG3 | W8 | `bar_S_O_full` | S_k 写好且 O 已 rescale，可发 PV_k |
| W8 | WG1 | `bar_KV_empty[k%4]` | PV_k 用完 V，KV ring slot 可被 G_{k+4} 复用 |
| W9 | WG3 | `bar_valid_coord_scales_full[k%4]` | mask 已生成，可用于 softmax retrieve |
| WG3 | W9 | `bar_valid_coord_scales_empty[k%4]` | mask ring slot 可复用 |
| W8 | WG0 | `bar_tOut_full` | tile 内所有 PV 完成，O accumulator 可写回 |
| WG3 | WG0 | `bar_li_full` | output scale / LSE 已生成 |

这个表可以直接映射到 profiler 戳点：`ISSUE_P/ISSUE_O` 在 W8，`QK_DONE/P_EMPTY/SV_DONE/S_O_FULL` 在 WG3，
`KV_WAIT` 在 W8 等 `bar_KV_full` 前，用来隔离 KV-gather stall。
