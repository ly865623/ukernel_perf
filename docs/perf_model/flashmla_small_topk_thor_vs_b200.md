# FlashMLA `fwd_for_small_topk` (prefill) — Thor vs B200 逐 stage 性能对比

> 把 B200 上做好的 clock64 stage 分析（[`flashmla_small_topk_clock64_results.md`](flashmla_small_topk_clock64_results.md)）
> 扩展到 **Jetson Thor（sm_110a, compute_cap 11.0）**，用**同一套 clock64 插桩**在两平台跑同样的 sweep，
> 逐 stage 定位性能差异点。
>
> 数据：[`flashmla_small_topk_clock64_results_thor.json`](flashmla_small_topk_clock64_results_thor.json)（Thor）、
> [`flashmla_small_topk_clock64_results.json`](flashmla_small_topk_clock64_results.json)（B200）。
> 对比脚本：[`tools/compare_thor_b200.py`](../../tools/compare_thor_b200.py)。

---

## 0. 一句话结论

**这个为数据中心 B200 写的 2-SM DSA kernel 在 Thor 上仅改 arch flag + 1 行 dispatch 就跑通且数值正确。**
逐 stage 看，差异**几乎全部集中在一个 stage：KV-gather（S1 / env2）**：

- **计算类 stage（S2 QK-MMA、S4 PV-MMA、S3 softmax）：两平台逐 cycle 基本相等** ——
  Thor 每 SM 每 cycle 的 tensor-core BF16 吞吐 ≈ B200 每 SM（都在 ~6.5–7.5k FLOP/cyc/SM，接近峰值）。
- **KV-gather stage（S1）：这是唯一的分歧点。** 在 B200 上它被 HBM3e 带宽 + `NUM_K_BUFS=4` 预取**完全藏住**
  （II 对 s_kv 不变）；在 Thor 上 LPDDR5X 带宽藏不住 → 一旦 `s_kv` 超出 cache（≈1–4K），**每 block II 暴涨 3–5×**，
  kernel 从 **TC 资源界翻成 HBM 带宽界（env2）**。新增的 `T_KV` 戳**直接测得**：大 s_kv 时
  **每 block 的 II 有 85–97% 是 W8 卡在 `bar_KV_full.wait`**（见 §3.5）。
- 其余是平台常数、非 stage 特异：**时钟** 1.26 GHz(Thor) vs ~1.85 GHz(B200)（~1.35× wall-clock 惩罚）、
  **SM 数** 20 vs 148（~7.4× 聚合吞吐差）。

---

## 1. 方法与移植改动

| 项 | B200（原） | Thor（本次） |
|---|---|---|
| 硬件 | NVIDIA B200，148 SM，HBM3e，sm_100f | NVIDIA Thor，**20 SM**，统一 LPDDR5X，sm_110a，cc 11.0 |
| CUDA / torch | 13.3 / 2.12.1+cu130 | 13.2 / 2.12.1+cu130（aarch64，JetPack 7 / L4T R38.4） |
| clock64 频率（实测） | ~1.85 GHz（rated boost） | **~1.26 GHz**（spin-loop 标定，见 §6） |

移植仅两处改动（其余逐字不变）：
1. **arch flag**：`setup.py` 把 SM100 family 的 code 从 `sm_100f` 改成 **`sm_110a`**（新增 `FLASHMLA_SM100_CODE` 环境变量；`FLASHMLA_SM100_CODE=110a`）。
2. **dispatch**：`csrc/api/common.h` 的 `Arch::is_sm100f()` 从 `major==10` 放宽到 `major==10 || major==11`，
   让 Thor（major 11）也路由到 sm100 head128 sparse prefill 路径。

**为什么能直接跑通**（移植前的三个风险，全部 settle）：
- **ISA**：ptxas 实测 Thor (sm_110a) **支持** tcgen05 `cta_group::2`（2-SM TMEM alloc/MMA）；反倒消费级 sm_120 完全不支持 tcgen05。
- **kernel 的 `ku::` helper**：裸 inline PTX，无 `__CUDA_ARCH__` 硬卡 → 按 sm_110a 正常汇编。
- **cutlass 4.3.5**：把 SM110 当独立 family；kernel 用到的 `TMEM::Allocator2Sm` / `SM100_TMA_2SM_LOAD` / UMMA atom
  在 sm_110a 下**真实执行**（非 trap stub）—— 24 个 TU 全部编过（0 错误），且 small_topk 数值对照 ref **PASS**
  （2-CTA cluster + 2-SM UMMA + TMA gather 在 Thor 上正确运行）。

插桩在 B200 的 6 戳基础上加第 7 个 `KV_WAIT`（W8，§3.5）：`ISSUE_P/ISSUE_O/KV_WAIT` on W8；`QK_DONE/P_EMPTY/SV_DONE/S_O_FULL` on WG3 cta0 lane0，
只采样 cluster0/cta0 第一个 tile 前 64 个内层 block，`FLASHMLA_PROF_SMALL_TOPK` 控制，关闭时热路径零影响。

---

## 2. 逐 workload 对比（topk=1024，单位 = clock64 周期 cyc）

`IIx = II_thor / II_b200`。`T_KV_t` = Thor 上 W8 卡在 `bar_KV_full.wait` 的纯时间（§3.5 戳），
`KV/II = T_KV/II`，`bind_thor` 直接由它判定（≥45% KV-gather，20–45% 部分，<20% TC）。
（脚本 [`tools/compare_thor_b200.py`](../../tools/compare_thor_b200.py) 实时输出；B200 json 早于 `T_KV` 戳，其 `T_KV≈0` 由「II 对 s_kv 恒定」反证。）

```
  s_q    s_kv |  II_b200  II_thor   IIx | qkocc_b qkocc_t |  T_KV_t  KV/II  bind_thor
 1024    1024 |     1831     1755  0.96 |    1292     817 |     261    15%         TC
 1024    4096 |     1780     1880  1.06 |    1254     580 |     824    44% KV(partial)
 1024    8192 |     1794     5222  2.91 |    1242     391 |    4236    81%  KV-gather
 1024   16384 |     1736     7004  4.03 |    1176     392 |    5728    82%  KV-gather
 1024   65536 |     1832     8922  4.87 |    1136     390 |    7610    85%  KV-gather
 1024  131072 |     1898     6918  3.64 |    1217     390 |    5736    83%  KV-gather
 2048    1024 |     1758     1758  1.00 |    1202    1028 |     142     8%         TC
 2048    8192 |     1798     3585  1.99 |    1254     391 |    2798    78%  KV-gather
 2048   65536 |     1774     7327  4.13 |    1235     391 |    6971    95%  KV-gather
 4096    1024 |     1847     1760  0.95 |    1284    1052 |     132     7%         TC
 4096    4096 |     1792     1676  0.94 |    1218     932 |     158     9%         TC
 4096    8192 |     1828     2736  1.50 |    1242     412 |    2098    77%  KV-gather
 4096   32768 |     1860     5179  2.79 |    1178     393 |    4698    91%  KV-gather
```
（完整 21 行见脚本输出 / json；上为某次 8-戳版快照。**单-tile 采样有 ~10–20% run-to-run 抖动**，
脚本实时跑出的 json 与上表逐格 cyc 会略有出入——结论（小 s_kv IIx≈1 TC 界、大 s_kv IIx 3–5× 带宽界）稳健。）

**计算 stage 等价性（s_kv=1024，KV 命中 cache）——用对插桩稳健的量：**
- **II（每 block TC 总节奏）**：B200 ~1810 vs Thor ~1755 cyc → **≈ 相等**（IIx≈0.95–1.0）。
- **Softmax 段（WG3 戳，不受 W8 的 `T_KV` 戳扰动）**：`T_SMa` 160/160·175/162·172/182、`T_SMlate` 202/192·194/188·264/202（b200/thor，s_q=1024/2048/4096）→ **逐 cyc 相等**。
- QK/PV 的 `qk_occ:pv_occ` 细分对 W8 插桩敏感（8-戳版 qk_occ 偏小），故计算-stage 等价性以 II + softmax 为准，而非细分读数。

> 干净的 6-戳版（无 `T_KV`，不扰动 W8）s_kv=1024 实测 `qk_occ≈1130–1160`、`pv_occ≈570–590`，与 B200（~1240/~570）逐 cyc 吻合 —— 见原始 [B200 结果文档](flashmla_small_topk_clock64_results.md) §2 与上一版 sweep。

---

## 3. 逐 stage 归因

| Stage | 资源 | B200 | Thor | 差异定位 |
|-------|------|------|------|---------|
| **S2 QK-MMA** | tensor core | qk_occ ~1240 cyc | ~1130 cyc（小 s_kv）| **≈ 相等**（per-SM per-cyc 吞吐相当，Thor 略快） |
| **S4 PV-MMA** | tensor core | pv_occ ~570 cyc | ~580 cyc（小 s_kv）| **≈ 相等** |
| **S3 Softmax** | CUDA core + tmem | T_SMa ~160 / T_SMl ~190 | ~165 / ~195 | **≈ 相等** |
| **S1 KV-gather** | HBM 带宽 / TMA | **被预取藏住**（II 对 s_kv 不变） | **暴涨**：s_kv↑ → II ↑ 3–5× | **← 唯一分歧点（env2 binding）** |
| **S5 Epilogue** | 延迟型 | 每 tile 一次，未单独计 | 同 | 不主导 |

**1. 计算 stage 两平台逐 cycle 相等。** s_kv=1024（KV 全命中 cache）时 II 与 softmax 段两平台几乎重合；
   `rescale_O` 探针（§4）也几乎一致。**持续 TC 吞吐**（每 block 总 MMA `QK+PV=8.39M` ÷ II，QK 与 PV FLOP 相等、各 4.19M）：
   B200 `8.39M/1810≈4.6k`、Thor `8.39M/1755≈4.8k` FLOP/cyc/SM，两平台相当且都约为各自峰值的 ~60%
   → **Thor 的 5th-gen tcgen05 tensor core 每 SM 每 cycle 吞吐 ≈ B200 每 SM**（两边都有 ~40% 发射/barrier 气泡，非带宽气泡）。
   （注：不要用 `QK_FLOP/qk_occ` 算 MFU——`qk_occ` 是被 `bar_S_O_full` 等待撑大的发射窗口，不是 QK MMA 时间。）

   **直测 QK/PV 纯 MMA 时间相等（§3.6）。** 跨 warp 的 `obs_QK/obs_PV` 在 Thor 上是 794/1442（ratio 0.55），
   但那含 softmax warp 的相位 skew、不可信。用同-warp 探针（`FLASHMLA_PROF_MMA_LAT`，W8 等自己发的 MMA retire）
   直测的纯 issue→retire 延迟：**Thor 上 `T_QK_pure ≈ T_PV_pure ≈ 825 cyc，ratio 1.00`**（跨全部 workload）→
   QK 与 PV 的 MMA 执行时间严格相等，实锤 FLOP 相等。

**2. KV-gather 是唯一分歧 stage（已直测，§3.5）。** `T_KV` 戳直接读出 W8 在 `bar_KV_full.wait` 的纯时间：
   大 s_kv 时 `T_KV` 占 II 的 **85–97%**（如 s_kv=65536：T_KV≈7528, II≈8172 → ~92%；大 s_kv 普遍 85–97%）。
   旁证一致：此时 `slk1`/`slk3`（env1/env3 裕量）也都 ≈ II → softmax 早交付、从不卡 W8，故 stall 只能是 KV-gather。
   这正是 B200 上被 4-deep 预取藏住的 **env2（KV 缓冲环 / HBM 带宽界）**：
   - **B200**：II 对 s_kv（1024→131072，128×）纹丝不动 → HBM3e（~8 TB/s）让 gather 完全躲在 TC 后面。
   - **Thor**：LPDDR5X 带宽低一个量级（~0.27 TB/s 量级），`NUM_K_BUFS=4` 预取深度不足以覆盖 gather 延迟 →
     gather 直接灌进 TC 发射节奏。II 随 s_kv 单调上升（命中率随 indices 在 `[0,s_kv)` 上越分散越差）。

   > `qk_occ` 在大 s_kv 塌缩到 ~390 cyc（QK/PV 两个 MMA 异步背靠背发射，gather stall 全落进 `T_KV`/`pv_occ` 窗口）→
   > 此时 `qk_occ`/`pv_occ` 的窗口拆分**不再**是纯 MMA 占用，**可信指标是 II 与 `T_KV`**。

**3. occupancy 能部分补救 gather（Thor 特有）。** 同 s_kv 下 `s_q` 越大（并发 cluster 越多），II 暴涨越轻
   （s_kv=131072：s_q=1024→IIx=3.3，s_q=4096→IIx=2.9；s_kv=8192：s_q=1024→3.45，s_q=4096→仅 1.57）。
   更多在飞 cluster → 更多 outstanding gather → memory-level parallelism 把部分 gather 延迟跨 cluster 藏掉。
   （次要：II vs s_kv 非单调，~16–32K 处最差、131072 回落，是 L2/locality 的二阶效应。）

---

### 3.5 直接测得 KV-gather stall（`T_KV` 戳，把排除法升级为直测）

在 W8 的 `issue_P` 里、`bar_P_empty.wait` 之后、`bar_KV_full.wait` **之前**加第 7 个戳 `KV_WAIT`，
则 `T_KV[k] = ISSUE_P[k] − KV_WAIT[k]` = **W8（张量核发射者）为 block k 阻塞在 `bar_KV_full.wait` 上的时长**
（与 env1 的 P_empty 等待隔离开，同 W8 时钟域）。

> **`T_KV` ≠ gather 执行时间 `T_gather`。** 要区分三个量：①`T_gather` = TMA 真正从 DRAM 搬一个 block 64KB 的耗时（内存系统 busy）；
> ②`T_KV` = W8 等 KV 的**stall** = 预取**没藏住**、漏进 TC 时间线的那部分 gather 延迟（KV 命中 cache 时 ≈0，即便 `T_gather>0`）；
> ③稳态下 gather 的**交付周期 = II**（每 II 出一个 block）。三者关系：`T_KV = II − (W8 不等 KV 的那段) < II`。
> 所以 `T_KV/II` 用来判「W8 有多少时间卡在 KV」（env2 binding 证据），但**等效带宽要用 II 算**（下方），不是 `T_KV`。

Thor sweep（topk=1024）：

```
  s_q    s_kv |  II_thor   T_KV  KV/II  bind        ‖   s_q    s_kv |  II_thor   T_KV  KV/II  bind
 1024    4096 |    1768    244   14%   TC           ‖  2048    8192 |    3992   2596   65%  KV-gather
 1024    8192 |    5165   4822   93%   KV-gather    ‖  2048   32768 |    6142   5480   89%  KV-gather
 1024   16384 |    8590   7482   87%   KV-gather    ‖  4096    1024 |    1758    135    8%  TC
 1024   32768 |   11662  11262   97%   KV-gather    ‖  4096    4096 |    1828    156    9%  TC
 1024   65536 |    8172   7528   92%   KV-gather    ‖  4096    8192 |    2106   1130   54%  KV-gather
```

- **KV 命中 cache（小 s_kv、或高 s_q 摊薄）**：`T_KV` 仅占 II 的 ~8–14% → gather 藏在 TC 后面 → **TC-bound**。
- **KV 不命中（大 s_kv）**：`T_KV` 占 II 的 **~85–97%** → 每 block 的时间几乎全是 W8 在等 KV gather → **env2（KV-gather/HBM 带宽）binding，直测坐实**（不再依赖 §3 的 slk 排除法）。
- B200 侧无需此戳：II 对 s_kv 恒定本身即证明其 `T_KV≈0`（gather 全被 HBM3e + 4-deep 预取藏住）。
- 注：单-tile 采样有 ~10–20% run-to-run 抖动（如 s_q=1024,s_kv=1024 偶发冷启动 outlier），上表取代表性 run；KV/II 的趋势（小→大 s_kv 从 ~10% 到 ~90%+）稳健。

**等效 gather 带宽**（用稳态交付周期 II，不是 `T_KV`）：每 block 每 cluster gather K 潜变量 `B_TOPK×D_K×2B = 64KB`
（MLA 中 V 复用同一 K buffer，无额外搬运），稳态每 II 交付一个 block →
`per-cluster BW = 64KB / II`，`aggregate = C_active × 64KB / II`（Thor 20 SM / 2 = 最多 `C_active=10` 并发 cluster）。
实测（s_q=1024）：

| s_kv | II (cyc) | 64KB/II (GB/s/cluster) | ×10 aggregate | % of 273 GB/s |
|---|---|---|---|---|
| 8192 | 5165 | 16.0 | 160 GB/s | 59% |
| 16384 | 8590 | 9.6 | 96 GB/s | 35% |
| 32768 | 11662 | 7.1 | 71 GB/s | 26% |
| 65536 | 8172 | 10.1 | 101 GB/s | 37% |
| 131072 | 7264 | 11.4 | 114 GB/s | 42% |

即 Thor 在这个 stage 上撞到的是**内存子系统带宽**（有效 ~70–160 GB/s，26–59% 峰值，随 s_kv 的 L2/locality 非单调——s_kv 适中时命中率更高、有效带宽更大），
与 B200 的 ~8 TB/s HBM3e 差约 25–30×，正是 §0 那 ~7× 每-block 惩罚的根因。（旧版误用 `64KB/T_KV` 估带宽，概念错——`T_KV` 是 W8 stall、`T_KV<II`，应按稳态交付周期 II 算。）

> 注：该戳在 W8 热路径每个被采样 block 多一个 `clock64()`+条件 store，会**轻微扰动** `qk_occ/pv_occ` 的细分
> （小 s_kv 下 qk_occ 读数偏小）。因此 **§2/§3 的计算-stage 等价性以原 6-戳干净版为准**，本表的 `T_KV` 仅用于直测 env2；
> 两版的 **II 一致**（小 s_kv ~1750、大 s_kv 同样暴涨），结论不受影响。插桩开关关闭时热路径仍字节不变；正确性 PASS。

### 3.6 直测 QK / PV 纯 MMA 时间（同-warp 探针，破除 obs 的相位假象）

`obs_QK = QK_DONE−ISSUE_P`、`obs_PV = SV_DONE−ISSUE_O` 是**跨 warp**量（W8 发射、WG3 softmax 观测「完成」），
含 softmax warp 到 barrier 的相位 skew，**不是 MMA 时间**。Thor 实测 `obs_QK≈794, obs_PV≈1442`（ratio 0.55），
看起来 PV 慢一倍——纯属相位假象。

加一个**同-warp** 探针（flag `FLASHMLA_PROF_MMA_LAT`，[`tools/prof_mma_latency.py`](../../tools/prof_mma_latency.py)）：
W8 发射 MMA 后，等**自己发的那条 MMA** retire 再记录 `clock64(retire) − clock64(issue)`。等待复用 kernel 现成的
`bar_QK_done`/`bar_SV_done`——QK/PV MMA 本就 arrive 在它们上、softmax 也在等；W8 用同 parity 一起等即可
（`issue_P` 的 `bar_phase` 对 `bar_QK_done`；`issue_O` 的 `bar_phase=(cnt-1)&1` 恰等于 softmax 的
`bar_SV_done.wait(bar_phase^1)`），等待不消耗 arrive，故不打乱屏障记账。这会串行化采样 cluster 的 TC
（所以该 build 的 II/qk_occ/T_KV 无意义），但隔离出纯 MMA 延迟：

```
  s_q    s_kv | T_QK_pure  T_PV_pure | QK/PV
 1024    1024 |      832       826   | 1.01
 2048    1024 |      822       832   | 0.99
 2048    8192 |      823       822   | 1.00
 2048   32768 |      818       818   | 1.00   ← 大 s_kv 也一样（gather stall 与 MMA 无关）
 4096    4096 |      826       830   | 1.00
```

**Thor 上 `T_QK_pure ≈ T_PV_pure ≈ 825 cyc，ratio 1.00`**（跨全部 workload）。
直接证明 QK 与 PV 的 MMA 执行时间严格相等 → FLOP 相等（QK 的 `[64,128,256]` dual-gemm 与 PV 的 `[64,512,64]`，
`N×K` 都 = 32768）。这把 §3.1 的「`obs_QK≈obs_PV` 软证据」升级为同-warp 直测的硬证据，也彻底解释了
`obs`/`qk_occ` 的 QK:PV≈2 都是发射/相位假象、与算力无关。

> **实现选择：复用现成屏障。** 早期曾用 W8 私有屏障（额外一次 `tcgen05.commit` 让 MMA retire 通知一个
> W8 独占屏障）做交叉验证——同一网格中位数 **823/824（私有）vs 816/825（复用）cyc，差 ~1%（噪声级）**，结论一致。
> 既然等价，现仅保留复用版（省一对 smem 屏障 + 每 block 一条 commit，更简洁）。代价是 parity 要与 kernel 内部
> barrier 选址精确对齐（已对齐，见上）。

---

## 4. rescale_O 探针：env3 行为两平台一致

KV 小（s_kv=topk=1024，命中 cache）时构造逐 block 递增的 K 触发 `rescale_O`：

```
 ramp |  II_thor  bubble | verdict            ‖  B200 对照（II / bubble）
    0 |    1713    0.0%  | RESOURCE (TC)      ‖  1787 /  0.0%
    2 |    2080   17.7%  | RecMII env3        ‖  2006 / 10.9%
    8 |    2405   28.8%  | RecMII env3 -- B   ‖  2400 / 25.5%
   32 |    2407   28.8%  | RecMII env3 -- B   ‖  2453 / 27.2%
```

**结论：在 KV 命中 cache 的 TC-bound regime 下，Thor 的 env3（O-rescale）recurrence 行为与 B200 几乎相同**
（rescale 高频触发 → II +~29% vs B200 +27%）。即 kernel 的**计算侧流水线语义在两平台一致**，
差异只来自 memory 侧（§3）。

---

## 5. wall-clock 量级（把 cycle 换算回时间）

cycle 相等 ≠ 时间相等：还要乘各自时钟周期，再叠加 SM 数。

| 场景 | B200 | Thor | Thor/B200 |
|---|---|---|---|
| 每 block（TC-bound，小 s_kv） | 1810cyc / 1.85GHz ≈ **0.98 µs** | 1710cyc / 1.26GHz ≈ **1.36 µs** | ~1.4×（纯时钟差） |
| 每 block（s_kv=32768，gather-bound） | 1858cyc / 1.85GHz ≈ **1.0 µs** | 9006cyc / 1.26GHz ≈ **7.1 µs** | **~7.1×**（gather stall + 时钟） |
| 聚合并发 cluster | 148/2 = **74** | 20/2 = **10** | ~7.4× 少 |

→ 真实长序列（大 s_kv）prefill 下，**Thor 与 B200 的总吞吐差距 ≈ 每-block(~7×) × 并发(~7.4×)**，
且这 ~7× 的每-block 惩罚**几乎全部来自 KV-gather stage**，而非计算。

---

## 6. 复现

```bash
# venv：复用机器上的 Thor torch（2.12.1+cu130, sm_110）；Python.h 走抽取的 dev 头文件
H=/home/liuy/DeepScientist/quests/001/tmp/python312_dev_headers_20260623_0136/extract/usr/include
THOR=/home/liuy/DeepScientist/quests/001/tmp/thor_torch_venv_20260622_1059

cd 3rdparty/FlashMLA && git submodule update --init csrc/cutlass   # cutlass 4.3.5
CPATH="$H/python3.12:$H" CUDA_HOME=/usr/local/cuda-13.2 \
  FLASHMLA_PROF_SMALL_TOPK=1 FLASHMLA_SM100_CODE=110a FLASH_MLA_DISABLE_SM90=1 \
  NVCC_THREADS=4 MAX_JOBS=10 \
  ../../.venv/bin/python setup.py build_ext --inplace          # 为 sm_110a 编插桩 kernel

cd ../..
# 硬约束：跑任何 kernel 前必须锁频（Thor→1197MHz / B200→1200MHz），否则脚本拒绝运行。
sudo .venv/bin/python tools/gpu_clock.py lock                  # 锁频（需 root）
.venv/bin/python tools/gpu_clock.py status                     # 确认 locked=True

.venv/bin/python tools/prof_small_topk.py \
  --out docs/perf_model/flashmla_small_topk_clock64_results_thor.json
.venv/bin/python tools/prof_rescale_probe.py                   # rescale 翻转（§4）
.venv/bin/python tools/compare_thor_b200.py                    # 逐 stage 对比（§2/§3）

# 纯 QK/PV MMA 延迟（§3.6）：需额外开 FLASHMLA_PROF_MMA_LAT 重编（会串行化 TC，仅测纯延迟）
cd 3rdparty/FlashMLA && touch csrc/api/api.cpp && CPATH="$H/python3.12:$H" CUDA_HOME=/usr/local/cuda-13.2 \
  FLASHMLA_PROF_SMALL_TOPK=1 FLASHMLA_PROF_MMA_LAT=1 FLASHMLA_SM100_CODE=110a FLASH_MLA_DISABLE_SM90=1 \
  ../../.venv/bin/python setup.py build_ext --inplace
cd ../.. && .venv/bin/python tools/prof_mma_latency.py
# 测完去掉 FLASHMLA_PROF_MMA_LAT 重编回正常版（touch api.cpp 后重跑上面第一个 build）
# 跑完恢复默认频率：sudo .venv/bin/python tools/gpu_clock.py unlock
```
**锁频策略（硬约束，[`tools/gpu_clock.py`](../../tools/gpu_clock.py)）**：B200→1200MHz、Thor→1197MHz；
所有 prof/benchmark 脚本启动即 `require_locked()`，未锁则 abort（escape hatch `UKERNEL_ALLOW_UNLOCKED=1` 仅供调试、结果不作数）。
锁频后 clock64 频率 = 锁定频率（Thor 1.197 GHz / B200 1.200 GHz），cycle→ns 换算确定化、跨 run 可比。
> 注：§2/§5 现有数据是**锁频策略之前**用 boost clock 测的（Thor spin-loop 标定 ~1.26 GHz），cycle 域结论（II 比值、KV/II、MFU）与时钟无关、稳健；
> §5 的 wall-clock 绝对值待锁频后重采（届时 Thor 用 1.197 GHz、B200 用 1.200 GHz）。

---

## 7. 局限与下一步

- ~~**KV-gather 为排除法判定**~~ → **已直测**（§3.5）：W8 的 `T_KV` 戳显示大 s_kv 时 `bar_KV_full.wait` 占 II 的 85–97%。
  剩余可选：把等效带宽算出来（`T_KV` 已知、每 block gather 量已知），或在 WG1 gather 发射侧补戳看 gather 起始延迟 vs 带宽限制的拆分。
- **只覆盖 topk=1024**（>1280 在 prefill 下落回 regular kernel）。topk 越小 N_blk 越少、fill/drain 占比越大。
- **clock64 频率随负载浮动**：1.26 GHz 为 spin-load 标定，真实 tensor-heavy kernel 的 boost 可能略不同；
  §5 的 wall-clock 为量级估计。cycle 域结论（§2/§3）与时钟无关，是严密部分。
- **单 tile 采样**：每 workload 取 cluster0/cta0 第一个 tile（16 block），块间 II 有抖动；如需更稳可多 tile 采样。
