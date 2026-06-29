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
  （II 对 s_kv 不变）；在 Thor 上 LPDDR5X 带宽藏不住 → 一旦 `s_kv` 超出 cache（≈4–8K），**每 block II 暴涨 2.4–5×**，
  kernel 从 **TC 资源界翻成 HBM 带宽界（env2）**。`T_KV` 戳**直接测得**（锁频 1197MHz）：大 s_kv 时
  **每 block 的 II 有 ~80–98% 是 W8 卡在 `bar_KV_full.wait`**（见 §3.5）。
- 其余是平台常数、非 stage 特异：**时钟** 1.197 GHz(Thor,锁频) vs ~1.85 GHz(B200,boost；待锁 1.200)（锁同频后 ~1.0×、当前因 B200 boost 高 ~1.5×）、
  **SM 数** 20 vs 148（~7.4× 聚合吞吐差）。

---

## 1. 方法与移植改动

| 项 | B200（原） | Thor（本次） |
|---|---|---|
| 硬件 | NVIDIA B200，148 SM，HBM3e，sm_100f | NVIDIA Thor，**20 SM**，统一 LPDDR5X，sm_110a，cc 11.0 |
| CUDA / torch | 13.3 / 2.12.1+cu130 | 13.2 / 2.12.1+cu130（aarch64，JetPack 7 / L4T R38.4） |
| clock64 频率 | ~1.85 GHz（boost，未锁，待按策略锁 1.200） | **1.197 GHz（已锁频，`gpu_clock.py`）** — clock64 实测 1.1970 GHz |

> **锁频（硬约束）**：本文档 Thor 数据在 **GPU 核心锁频 1197 MHz**（`gpu_clock.py`，governor=performance、min=max=1197MHz）下采集，
> clock64 频率即 1.197 GHz、cycle→ns 换算确定。B200 数据仍是锁频策略**之前**的 boost-clock（待重采时锁 1200 MHz）；
> cycle 域对比（IIx、T_KV/II、MFU）与时钟无关、稳健。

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

`IIx = II_thor / II_b200`。`T_KV_b`/`T_KV_t` = B200/Thor 上 W8 卡在 `bar_KV_full.wait` 的纯时间（§3.5 戳，7-戳直测），
`KVb/II`、`KVt/II` = 各自占 II 的比例；`bind_thor` 由 `KVt/II` 判定（≥45% KV-gather，20–45% 部分，<20% TC）。
**关键对比**：`T_KV_b` 直测 ~104–130 cyc、**对 s_kv（128×）不变、恒占 II 的 5–7%** → B200 gather 全被 HBM3e+4-deep 预取藏住；
而 Thor 的 `KVt/II` 在大 s_kv 飙到 **77–103%** → 同一 stage 在 LPDDR5X 上藏不住。（脚本 [`tools/compare_thor_b200.py`](../../tools/compare_thor_b200.py) 实时输出，全 21 行。）

```
  s_q    s_kv |  II_b200  II_thor   IIx | qkocc_b qkocc_t |  T_KV_t  KV/II  bind_thor   (Thor 锁频 1197MHz)
 1024    1024 |     1831     1834  1.00 |    1292     988 |     148     8%         TC
 1024    4096 |     1780     2006  1.13 |    1254     411 |    1294    65%  KV-gather
 1024    8192 |     1794     4620  2.57 |    1242     391 |    4540    98%  KV-gather
 1024   16384 |     1736     8672  5.00 |    1176     391 |    7751    89%  KV-gather
 1024   65536 |     1832     8073  4.41 |    1136     390 |    7440    92%  KV-gather
 1024  131072 |     1898     6898  3.63 |    1217     390 |    5742    83%  KV-gather
 2048    1024 |     1758     1776  1.01 |    1202    1140 |     131     7%         TC
 2048    8192 |     1798     4246  2.36 |    1254     392 |    3556    84%  KV-gather
 2048   65536 |     1774     6823  3.85 |    1235     392 |    5954    87%  KV-gather
 4096    1024 |     1847     1844  1.00 |    1284     956 |     112     6%         TC
 4096    4096 |     1792     1774  0.99 |    1218    1118 |     108     6%         TC
 4096    8192 |     1828     2024  1.11 |    1242     480 |    1340    66%  KV-gather
 4096   32768 |     1860     4253  2.29 |    1178     392 |    3596    85%  KV-gather
```
（完整 21 行见脚本输出 / json。Thor 已锁频 1197MHz，run-to-run 抖动显著降低；结论：小 s_kv `IIx≈1.0`（TC 持平），
大 s_kv `IIx` 2.4–5×（带宽界）。B200 列仍为 boost-era 数据。）

**计算 stage 等价性（s_kv=1024，KV 命中 cache）——用对插桩稳健的量（b200/thor，s_q=1024/2048/4096）：**
- **II（每 block TC 总节奏）**：1831/**1834**、1758/**1776**、1847/**1844** → **≈ 相等**（IIx≈1.00）。
- **Softmax 段（WG3 戳，不受 W8 的 `T_KV` 戳扰动）**：`T_SMa` 160/169·175/173·172/170、`T_SMlate` 202/196·194/194·264/208 → **逐 cyc 相等**。
- QK/PV 的 `qk_occ:pv_occ` 细分对 W8 插桩敏感（含 `T_KV` 戳的 build 下 qk_occ 偏小），故计算-stage 等价性以 II + softmax 为准，而非细分读数。

> 插桩版本说明：B200 现已用同一 **7-戳（8-slot）版**重跑（[B200 结果文档](flashmla_small_topk_clock64_results.md) §2），`qk_occ≈1170`、`pv_occ≈645`；
> 历史 **6-戳干净版**（无 `T_KV`，不扰动 W8）B200 为 `qk_occ≈1240`、`pv_occ≈570`，Thor 同口径为 `1130–1160 / 570–590`。
> 两口径下 B200 与 Thor 的 qk_occ/pv_occ 都逐 cyc 同量级；但因该细分对 W8 插桩敏感，**计算-stage 等价性仍以 II + softmax 为准**。

---

## 3. 逐 stage 归因

| Stage | 资源 | B200 | Thor | 差异定位 |
|-------|------|------|------|---------|
| **S2 QK-MMA** | tensor core | qk_occ ~1240 cyc | ~1130 cyc（小 s_kv）| **≈ 相等**（per-SM per-cyc 吞吐相当，Thor 略快） |
| **S4 PV-MMA** | tensor core | pv_occ ~570 cyc | ~580 cyc（小 s_kv）| **≈ 相等** |
| **S3 Softmax** | CUDA core + tmem | T_SMa ~160 / T_SMl ~190 | ~165 / ~195 | **≈ 相等** |
| **S1 KV-gather** | HBM 带宽 / TMA | **被预取藏住**（II 对 s_kv 不变） | **暴涨**：s_kv↑ → II ↑ 2.4–5× | **← 唯一分歧点（env2 binding）** |
| **S5 Epilogue** | 延迟型 | 每 tile 一次，未单独计 | 同 | 不主导 |

**1. 计算 stage 两平台逐 cycle 相等。** s_kv=1024（KV 全命中 cache）时 II 与 softmax 段两平台几乎重合；
   `rescale_O` 探针（§4）也几乎一致。**持续 TC 吞吐**（每 block 总 MMA `QK+PV=8.39M` ÷ II，QK 与 PV FLOP 相等、各 4.19M）：
   B200 `8.39M/1810≈4.6k`、Thor `8.39M/1800≈4.7k` FLOP/cyc/SM，两平台相当且都约为各自峰值的 ~60%
   → **Thor 的 5th-gen tcgen05 tensor core 每 SM 每 cycle 吞吐 ≈ B200 每 SM**（两边都有 ~40% 发射/barrier 气泡，非带宽气泡）。
   （注：不要用 `QK_FLOP/qk_occ` 算 MFU——`qk_occ` 是被 `bar_S_O_full` 等待撑大的发射窗口，不是 QK MMA 时间。）

   **直测 QK/PV 纯 MMA 时间相等（§3.6）。** 跨 warp 的 `obs_QK/obs_PV` 在 Thor 上是 794/1442（ratio 0.55），
   但那含 softmax warp 的相位 skew、不可信。用同-warp 探针（`FLASHMLA_PROF_MMA_LAT`，W8 等自己发的 MMA retire）
   直测的纯 issue→retire 延迟：**Thor 上 `T_QK_pure ≈ T_PV_pure ≈ 825 cyc，ratio 1.00`**（跨全部 workload）→
   QK 与 PV 的 MMA 执行时间严格相等，实锤 FLOP 相等。

**2. KV-gather 是唯一分歧 stage（已直测，§3.5）。** `T_KV` 戳直接读出 W8 卡在 `bar_KV_full.wait` 的纯时间：
   大 s_kv 时 `T_KV` 占 II 的 **~80–98%**（锁频实测，如 s_kv=65536：T_KV≈7440, II≈8073 → ~92%）。
   旁证一致：此时 `slk1`/`slk3`（env1/env3 裕量）也都 ≈ II → softmax 早交付、从不卡 W8，故 stall 只能是 KV-gather。
   这正是 B200 上被 4-deep 预取藏住的 **env2（KV 缓冲环 / HBM 带宽界）**：
   - **B200**：II 对 s_kv（1024→131072，128×）纹丝不动 → HBM3e（~8 TB/s）让 gather 完全躲在 TC 后面。
   - **Thor**：LPDDR5X 带宽低一个量级（~0.27 TB/s 量级），`NUM_K_BUFS=4` 预取深度不足以覆盖 gather 延迟 →
     gather 直接灌进 TC 发射节奏。II 随 s_kv 单调上升（命中率随 indices 在 `[0,s_kv)` 上越分散越差）。

   > `qk_occ` 在大 s_kv 塌缩到 ~390 cyc（QK/PV 两个 MMA 异步背靠背发射，gather stall 全落进 `T_KV`/`pv_occ` 窗口）→
   > 此时 `qk_occ`/`pv_occ` 的窗口拆分**不再**是纯 MMA 占用，**可信指标是 II 与 `T_KV`**。

**3. occupancy 能部分补救 gather（Thor 特有）。** 同 s_kv 下 `s_q` 越大（并发 cluster 越多），II 暴涨越轻
   （锁频实测 s_kv=8192：s_q=1024→IIx=2.57，s_q=4096→仅 1.11；s_kv=131072：s_q=1024→3.63，s_q=4096→3.36）。
   更多在飞 cluster → 更多 outstanding gather → memory-level parallelism 把部分 gather 延迟跨 cluster 藏掉。
   （次要：II vs s_kv 非单调，~8–32K 处最重、131072 略回落，是 L2/locality 的二阶效应。）

---

### 3.5 直接测得 KV-gather stall（`T_KV` 戳，把排除法升级为直测）

在 W8 的 `issue_P` 里、`bar_P_empty.wait` 之后、`bar_KV_full.wait` **之前**加第 7 个戳 `KV_WAIT`，
则 `T_KV[k] = ISSUE_P[k] − KV_WAIT[k]` = **W8（张量核发射者）为 block k 阻塞在 `bar_KV_full.wait` 上的时长**
（与 env1 的 P_empty 等待隔离开，同 W8 时钟域）。

> **`T_KV` ≠ gather 执行时间 `T_gather`。** 要区分三个量：①`T_gather` = TMA 真正从 DRAM 搬一个 block 64KB 的耗时（内存系统 busy）；
> ②`T_KV` = W8 等 KV 的**stall** = 预取**没藏住**、漏进 TC 时间线的那部分 gather 延迟（KV 命中 cache 时 ≈0，即便 `T_gather>0`）；
> ③稳态下 gather 的**交付周期 = II**（每 II 出一个 block）。三者关系：`T_KV = II − (W8 不等 KV 的那段) < II`。
> 所以 `T_KV/II` 用来判「W8 有多少时间卡在 KV」（env2 binding 证据），但**等效带宽要用 II 算**（下方），不是 `T_KV`。

Thor sweep（topk=1024，**锁频 1197MHz**）：

```
  s_q    s_kv |  II_thor   T_KV  KV/II  bind        ‖   s_q    s_kv |  II_thor   T_KV  KV/II  bind
 1024    1024 |    1834    148    8%   TC           ‖  4096    1024 |    1844    112    6%  TC
 1024    4096 |    2006   1294   65%   KV-gather    ‖  4096    4096 |    1774    108    6%  TC
 1024    8192 |    4620   4540   98%   KV-gather    ‖  4096    8192 |    2024   1340   66%  KV-gather
 1024   16384 |    8672   7751   89%   KV-gather    ‖  2048    8192 |    4246   3556   84%  KV-gather
 1024   65536 |    8073   7440   92%   KV-gather    ‖  2048   65536 |    6823   5954   87%  KV-gather
```
（`KV/II` 偶尔略超 100% 是 T_KV 与 II 取各自 block 中位数的口径噪声——含义为"几乎整个 II 都是 KV-gather 等待"。）

- **KV 命中 cache（小 s_kv、或高 s_q 摊薄）**：`T_KV` 仅占 II 的 ~6–8% → gather 藏在 TC 后面 → **TC-bound**。
- **KV 不命中（大 s_kv）**：`T_KV` 占 II 的 **~80–98%** → 每 block 的时间几乎全是 W8 在等 KV gather → **env2（KV-gather/HBM 带宽）binding，直测坐实**（不再依赖 §3 的 slk 排除法）。
- B200 侧无需此戳：II 对 s_kv 恒定本身即证明其 `T_KV≈0`（gather 全被 HBM3e + 4-deep 预取藏住）。

**等效 gather 带宽**（用稳态交付周期 II，不是 `T_KV`）：每 block 每 cluster gather K 潜变量 `B_TOPK×D_K×2B = 64KB`
（MLA 中 V 复用同一 K buffer，无额外搬运），稳态每 II 交付一个 block →
`per-cluster BW = 64KB / II`，`aggregate = C_active × 64KB / II`（Thor 20 SM / 2 = 最多 `C_active=10` 并发 cluster）。
锁频 1197MHz 实测（s_q=1024，gather 饱和区）：

| s_kv | II (cyc) | 64KB/II (GB/s/cluster) | ×10 aggregate | % of 273 GB/s |
|---|---|---|---|---|
| 16384 | 8672 | 9.0 | 90 GB/s | 33% |
| 32768 | 8776 | 8.9 | 89 GB/s | 33% |
| 65536 | 8073 | 9.7 | 97 GB/s | 36% |
| 131072 | 6898 | 11.4 | 114 GB/s | 42% |

即 Thor 在这个 stage 上撞到的是**内存子系统带宽**（gather 饱和区有效 ~89–114 GB/s，33–42% 峰值；s_kv 适中时 L2 命中更高、有效带宽更大），
与 B200 的 ~8 TB/s HBM3e 差约 25–30×，正是 §0 那 ~7× 每-block 惩罚的根因。
（注：`s_kv≤8192` 是 TC→gather 过渡区，II 含可观 compute，`64KB/II` 会高估带宽，故只取 ≥16384 的饱和区。旧版误用 `64KB/T_KV`——`T_KV<II` 也偏高——已改用 II。）

> 注：含 `T_KV` 戳的 build 在 W8 热路径每个被采样 block 多一个 `clock64()`+条件 store，会**轻微扰动** `qk_occ/pv_occ` 的细分
> （小 s_kv 下 qk_occ 读数偏小）。故计算-stage 等价性以 II + softmax 段为准（§2）；`T_KV` 仅用于直测 env2。插桩关闭时热路径字节不变；正确性 PASS。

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
  s_q    s_kv | T_QK_pure  T_PV_pure | QK/PV   (Thor 锁频 1197MHz)
 1024    1024 |      812       824   | 0.99
 1024    8192 |      818       829   | 0.99
 1024   32768 |      816       824   | 0.99   ← 大 s_kv 也一样（gather stall 与 MMA 无关）
 2048    1024 |      822       821   | 1.00
 4096    8192 |      818       824   | 0.99
```

**Thor 上 `T_QK_pure ≈ T_PV_pure ≈ 820 cyc，ratio ~1.00`**（锁频 1197MHz，跨全部 workload；与 boost 期 ~825 一致——印证 cycle 计数与时钟无关）。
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

| 场景 | B200（boost ~1.85GHz，待锁 1.200） | Thor（**锁频 1.197GHz**） | Thor/B200 |
|---|---|---|---|
| 每 block（TC-bound，小 s_kv） | 1758cyc / 1.85GHz ≈ **0.95 µs** | 1776cyc / 1.197GHz ≈ **1.48 µs** | ~1.6×（纯时钟差） |
| 每 block（s_kv=32768，gather-bound） | 1858cyc / 1.85GHz ≈ **1.0 µs** | 8776cyc / 1.197GHz ≈ **7.3 µs** | **~7.3×**（gather stall + 时钟） |
| 聚合并发 cluster | 148/2 = **74** | 20/2 = **10** | ~7.4× 少 |

→ 真实长序列（大 s_kv）prefill 下，**Thor 与 B200 的总吞吐差距 ≈ 每-block(~7×) × 并发(~7.4×)**，
且这 ~7× 的每-block 惩罚**几乎全部来自 KV-gather stage**，而非计算。
（Thor 列已是锁频 1.197GHz 的确定值；B200 列待按策略锁 1.200GHz 重采后，TC-bound 每-block 约 `1810/1.2≈1.51µs`，与 Thor 持平——印证计算 stage 等价。）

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
> 注：Thor 数据已锁频 1.197GHz（clock64 实测 1.1970）；B200 列仍是锁频策略之前的 boost clock。cycle 域结论（II 比值、KV/II、MFU）与时钟无关、稳健；
> §5 的 wall-clock 绝对值待锁频后重采（届时 Thor 用 1.197 GHz、B200 用 1.200 GHz）。

---

## 7. 局限与下一步

- ~~**KV-gather 为排除法判定**~~ → **已直测**（§3.5）：W8 的 `T_KV` 戳显示大 s_kv 时 `bar_KV_full.wait` 占 II 的 85–97%。
  剩余可选：把等效带宽算出来（`T_KV` 已知、每 block gather 量已知），或在 WG1 gather 发射侧补戳看 gather 起始延迟 vs 带宽限制的拆分。
- **只覆盖 topk=1024**（>1280 在 prefill 下落回 regular kernel）。topk 越小 N_blk 越少、fill/drain 占比越大。
- **clock64 频率**：Thor 已锁频 → clock64 = 1.197 GHz 确定（spin-loop 与 kernel 内一致）；B200 待锁 1.200GHz 重采；
  §5 的 wall-clock 为量级估计。cycle 域结论（§2/§3）与时钟无关，是严密部分。
- **单 tile 采样**：每 workload 取 cluster0/cta0 第一个 tile（16 block），块间 II 有抖动；如需更稳可多 tile 采样。
