# FlashMLA `fwd_for_small_topk` (prefill) — clock64 打戳实测：ResMII vs RecMII

> 对 [`csrc/sm100/prefill/sparse/fwd_for_small_topk/head128`](../../3rdparty/FlashMLA/csrc/sm100/prefill/sparse/fwd_for_small_topk/head128/phase1.cuh)
> 加 clock64 插桩，在 B200 上实测不同 workload 落在**资源界（Fig A）**还是**依赖环界 RecMII（Fig B）**。
>
> 设计文档：[`2026-06-25-flashmla_small_topk_clock64_instrumentation-design.md`](2026-06-25-flashmla_small_topk_clock64_instrumentation-design.md)
> · 原阶段建模：[`flashmla_small_topk_stage_model.md`](flashmla_small_topk_stage_model.md)
> · 原始数据：[`flashmla_small_topk_clock64_results.json`](flashmla_small_topk_clock64_results.json)

---

## 0. 一句话结论

在 **topk=1024、prefill** 下，这个 kernel 的 regime **取决于 online-softmax 的 rescale_O 是否触发**：

- **不触发 rescale（常规数据）**：所测全部 21 个 workload（s_q∈{1024,2048,4096} × s_kv∈{1024…131072}）
  **一律是 tensor-core 资源界（Fig A）**——TC 占满、softmax 跟得上，环1（P-tmem）/环3（O-rescale）都有正裕量。
- **高频触发 rescale（§5.5 构造验证）**：kernel **翻到 Fig B**，由 **env3（O-rescale）依赖环** binding，
  `II` 比无-rescale TC 底高 **~27%**，气泡来自 W8 等 `bar_S_O_full`。

这与原文档 §7.1 用 sibling `fwd` 数据做的代理判定（`measured_II/ResMII≈2.0`，倾向 Fig B）**部分相反**：
small_topk 在常规数据下是 Fig A，只有 rescale 高频触发才进入 env3 主导的 Fig B（且仅 +27%，非翻倍）。

---

## 1. 测量方法（实测值，非估计）

- **硬件**：单卡 NVIDIA B200（sm_100f），CUDA 13.3 / torch 2.12.1+cu130，本仓库 `.venv`。
- **插桩**：6 个 clock64 戳点，全部落在 cluster0 的 cta0（`blockIdx.x==0`）**同一个 SM**上，第一个 tile、前 64 个内层 block；
  宏 `FLASHMLA_PROF_SMALL_TOPK` 控制，关闭时 kernel 热路径字节不变。
  - W8（MMA 引擎）：`ISSUE_P`、`ISSUE_O`——在 `utcmma` **发射前**（已过 barrier wait），即纯发射时刻。
  - WG3（softmax，cta0 lane0）：`QK_DONE`、`P_EMPTY`、`SV_DONE`、`S_O_FULL`，外加 `DID_RESCALE` 位。
- **正确性**：插桩（宏开）版对 4 个 small_topk 形状逐一对照 `ref`，`out`/`lse` 全部 PASS → 插桩数值零影响。
- **时基**：clock64 是**每 SM** 周期计数；W8 与 cta0 的 WG3 在同一 SM，故可直接相减。**本文所有时间量一律用 clock64 周期（cyc）**，
  不换算 ns——cycle 数是 clock64 的直接读数，且 cycle-MFU 与运行时频率无关，最干净。（参考：rated boost ~1.965 GHz，但下面任何结论都不依赖它。）

**可信信号（同 warp、同时钟，不跨 warp 观测延迟）：**

| 量 | 定义 | 含义 |
|----|------|------|
| `II` | `ISSUE_P[k+1] − ISSUE_P[k]` | TC 的 QK→QK 发射节奏（就是 II） |
| `qk_occ` | `ISSUE_O[k-1] − ISSUE_P[k]` | 发射 QK_k → 发射 PV_{k-1}：≈ QK 在 TC 上的占用 |
| `pv_occ` | `ISSUE_P[k+1] − ISSUE_O[k-1]` | 发射 PV_{k-1} → 发射 QK_{k+1}：≈ PV 占用 + 环1/KV 等待 |
| `T_SMa` | `P_EMPTY[k] − QK_DONE[k]` | softmax 取 P 段（同 warp） |
| `T_SMlate` | `S_O_FULL[k] − SV_DONE[k]` | softmax 写 S + rescale 段（同 warp） |
| `slk1` | `ISSUE_P[k+1] − P_EMPTY[k]` | **环1（P-tmem）裕量**：≈0 则 QK_{k+1} 被 softmax 取 P 卡住 |
| `slk3` | `ISSUE_O[k] − S_O_FULL[k]` | **环3（O-rescale）裕量**：≈0 则 PV_k 被 softmax late 段卡住 |

> 注：跨 warp 的 `QK_DONE−ISSUE_P` / `SV_DONE−ISSUE_O`（"observed QK/PV"）含 softmax warp 到达 barrier 的延迟，
> **不是** TC 串行 busy，故**不**用于判定（它们会让 `T_QK+T_PV>II` 出现负 bubble）。判定只用上表的同-warp 量。
> 自洽校验：`qk_occ + pv_occ ≈ II`（实测 ~1240+~570≈1810 vs II≈1800 cyc）成立，说明 W8 自计时拆分可信。

**判定规则**：`g1=slk1/II`、`g3=slk3/II`。`min(g1,g3) ≥ 8%` → 无 softmax 边卡 W8 → **资源界（TC/KV）**；
否则裕量最小的那条环 binding（环1 或环3）。再用 s_kv 扫描把"TC/KV"细分：II 随 s_kv 不变 → TC；随 s_kv 上升 → KV/HBM。

---

## 2. 实测结果（21 workload，topk=1024，**单位 = clock64 周期 cyc**）

`QKmfu/PVmfu` = 理论 cyc ÷ 实测 occ（理论：QK=1084、PV=542 cyc，见 §7）。

```
   s_q    s_kv  Nb |     II qk_occ pv_occ  T_SMa  T_SMl   slk1   slk3 |  QKmfu  PVmfu rsc% | verdict
  1024    1024  16 |   1831   1292    563    160    202    418    250 |  84.0%  96.3%    0 | RESOURCE (Fig A: TC)
  1024    4096  16 |   1780   1254    560    159    196    406    248 |  86.5%  96.8%    0 | RESOURCE (Fig A: TC)
  1024    8192  16 |   1794   1242    582    162    190    402    243 |  87.3%  93.1%    0 | RESOURCE (Fig A: TC)
  1024   16384  16 |   1736   1176    589    169    180    407    279 |  92.2%  92.0%    0 | RESOURCE (Fig A: TC)
  1024   32768  16 |   1858   1178    589    166    205    416    236 |  92.0%  92.0%    0 | RESOURCE (Fig A: TC)
  1024   65536  16 |   1832   1136    562    150    190    389    224 |  95.4%  96.5%    0 | RESOURCE (Fig A: TC)
  1024  131072  16 |   1898   1217    578    170    188    404    276 |  89.1%  93.7%    0 | RESOURCE (Fig A: TC)
  2048    1024  16 |   1758   1202    568    175    194    380    276 |  90.2%  95.4%    0 | RESOURCE (Fig A: TC)
  2048    4096  16 |   1807   1248    574    163    204    388    235 |  86.9%  94.5%    0 | RESOURCE (Fig A: TC)
  2048    8192  16 |   1798   1254    552    164    183    420    301 |  86.4%  98.3%    0 | RESOURCE (Fig A: TC)
  2048   16384  16 |   1834   1283    556    165    188    402    250 |  84.5%  97.5%    0 | RESOURCE (Fig A: TC)
  2048   32768  16 |   1785   1224    570    174    184    398    249 |  88.6%  95.2%    0 | RESOURCE (Fig A: TC)
  2048   65536  16 |   1774   1235    573    180    196    380    263 |  87.8%  94.6%    0 | RESOURCE (Fig A: TC)
  2048  131072  16 |   1840   1260    562    157    188    404    256 |  86.1%  96.5%    0 | RESOURCE (Fig A: TC)
  4096    1024  16 |   1847   1284    566    172    264    380    243 |  84.5%  95.9%    0 | RESOURCE (Fig A: TC)
  4096    4096  16 |   1792   1218    578    155    210    415    246 |  89.0%  93.8%    0 | RESOURCE (Fig A: TC)
  4096    8192  16 |   1828   1242    578    154    196    421    260 |  87.3%  93.8%    0 | RESOURCE (Fig A: TC)
  4096   16384  16 |   1812   1266    566    158    186    410    284 |  85.6%  95.9%    0 | RESOURCE (Fig A: TC)
  4096   32768  16 |   1860   1178    594    157    189    412    252 |  92.1%  91.3%    0 | RESOURCE (Fig A: TC)
  4096   65536  16 |   1863   1260    574    154    190    415    270 |  86.1%  94.4%    0 | RESOURCE (Fig A: TC)
  4096  131072  16 |   1789   1227    564    160    186    383    240 |  88.4%  96.1%    0 | RESOURCE (Fig A: TC)
```

中位数：`II≈1810`、`qk_occ≈1240`、`pv_occ≈570`、`T_SMa≈160`、`T_SMl≈190`、`slk1≈405`、`slk3≈250` cyc；
`QKmfu≈88%`、`PVmfu≈95%`。

---

## 3. 分析

1. **II ≈ 1736–1898 cyc，几乎是常数**（跨全部 s_q、s_kv 仅 ±5%）。两个不变性各有结论：
   - **对 s_q 不变**（1024→4096，cluster 数从 1024 涨到 4096，远超 74 满载）：稳态 II 与 occupancy/wave 数无关
     → 除 TC 外没有全局资源争用，每个 cluster 的流水线以同一速率跑。
   - **对 s_kv 不变**（1024→131072，128×）：topk 固定 → 每 block 仍 gather 64 token，但 s_kv 越大 indices 越分散、
     L2 命中越差。II 纹丝不动 → `NUM_K_BUFS=4` 的 KV 预取**完全把 gather 藏在 TC 后面**
     → **不是 KV/HBM 带宽界**，是**纯 TC 界**。这把逐行的 "TC/KV" 收敛到 **TC**（且 §7 的 MFU 也印证）。

2. **`qk_occ ≈ 2.2 × pv_occ`**（≈1240 vs ≈570 cyc）。QK=Q·Kᵀ MAC=`128×128×512`，PV=O+=S·V MAC=`128×512×64`，
   QK 的 MAC **正好是 PV 的 2 倍**（见 §7）；TC 上 QK 段约为 PV 段的两倍，`II ≈ qk_occ + pv_occ` 就是这条 TC 串行链。

3. **两条 recurrence 环都有正裕量**：`slk1≈405 cyc（~22% II）`、`slk3≈250 cyc（~13% II）`，全程 > 0
   → softmax warpgroup 始终**先于** W8 需要的时刻把 P_empty / S_O_full 交付，**从不**卡 TC。
   设计意图（图 A：让 TC 占满）成立。

4. **环3 比环1 更紧**（`slk3 < slk1`，13% vs 22%）：O-rescale 链是离 binding 最近的一条；若 softmax late 段变重，
   它会**先于**环1 变成瓶颈（§5.5 已验证）。当前还有 ~13% 余量。这也解释了 §7 里 **QKmfu(88%) < PVmfu(95%)**：
   env3 的轻微 bubble 记在了 `qk_occ` 窗口（W8 在发 PV 前等 `bar_S_O_full`）。

5. **`rsc%=0`：rescale_O 在本测试数据下从未触发**（在线 softmax 的 `cur_pi_max − mi > 6.0` 没被命中，
   因 `generate_testcase` 的数据被 /10 缩放、分布窄）。这是**数据相关分支**：真实推理里若触发 rescale，
   `T_SMlate` 会变长、环3 裕量（13%）被吃掉——这是该 kernel 从 Fig A 滑向 Fig B（环3 binding）的**最可能路径**。见 §5。

---

## 4. 与原代理判定的对比

| | 原 §7.1 代理（sibling `fwd`，B_TOPK=128, d_qk=576） | 本次实测（`fwd_for_small_topk`, B_TOPK=64, d_qk=512, topk=1024） |
|---|---|---|
| 数据来源 | profiler busy 时长，无绝对时间轴 | clock64 绝对时间轴，目标 kernel 本身 |
| 判定 | `measured_II/ResMII≈2.0` → 倾向 **Fig B** | `slk1,slk3` 全正、II 对 s_kv/s_q 不变 → **Fig A（TC 界）** |

代理判定不适用于目标 kernel：`fwd`（d_qk=576、更大 B_TOPK）的 softmax/valid 段更重，才会出现 ~2× 气泡；
small_topk 在 topk=1024 下 softmax 跟得上，落在资源界。**结论：不能用 sibling kernel 代理这条 kernel 的 regime。**

---

## 5.5 rescale_O 触发后：regime 翻转到 env3（已验证）

§3.5 的最大未知——"真实负载触发 rescale 后是否仍 Fig A"——已用
[`tools/prof_rescale_probe.py`](../../tools/prof_rescale_probe.py) 实测验证：构造**逐 block 递增幅度的 K**
（升序 indices，block k = token [64k,64k+64)），让每个后续 block 的 P-max 超过 running max → `should_scale_o` 命中。

```
 ramp |     II qk_occ pv_occ  T_SMl   slk3 rsc% |  bubble | verdict   (cyc, s_q=2048 topk=1024)
    0 |   1787   1204    572    206    248    0 |    0.0% | RESOURCE (Fig A: TC-bound)
    1 |   1794   1206    577    195    251    8 |    0.4% | RESOURCE (Fig A)
    2 |   2006   1481    560    236    650   25 |   10.9% | RESOURCE (borderline)
    4 |   2233   1659    570    881    263   67 |   20.0% | RecMII env3 (O-rescale) -- Fig B
    8 |   2400   1831    577    871    234  100 |   25.5% | RecMII env3 -- Fig B
   16 |   2425   1834    570    873    234  100 |   26.3% | RecMII env3 -- Fig B
   32 |   2453   1886    574    861    242  100 |   27.2% | RecMII env3 -- Fig B
```

**结论：rescale 一旦高频触发，kernel 从 Fig A（TC 界）翻到 Fig B（env3 O-rescale 界）。**
- `rsc%` 随 ramp 0→100%；`T_SMlate` 从 ~206 cyc 跳到 ~870 cyc（rescale_O 约是无 rescale late 段的 ~4–5×）。
- `II` 从 1787 涨到 ~2450 cyc（**+27%**），增量**几乎全部落在 `qk_occ`**（1204→1886），`pv_occ` 不变
  → W8 在发射 PV 前**卡在 `bar_S_O_full`** 上等 softmax 的 rescale 完成，正是 env3 把气泡灌进 TC 时间线。
- bubble 在 rsc=100% 处**饱和在 ~27%**（不是翻倍）：rescale_O 由 softmax warpgroup 做、与较长的 QK MMA **部分重叠**，
  所以只露出约 1/4 的 TC 空转，而非完全串行化。
- 全程 `out` 有限（无 NaN/overflow）——巨大 K 下仍正确，正因为在线 softmax 的 rescale 机制（rescale_O 的存在意义）。

> **方法论备注**：`slk3`（W8 发射 PV 相对 S_O_full 的局部裕量）**单独不足以**判 env3——rescale 把 `ISSUE_O` 与
> `S_O_full` **一起**往后推，局部裕量几乎不变（始终 ~240 cyc），但整条环被拉长。正确判据是 **II 相对无-rescale TC 底**
> 的 bubble（上表用 ramp=0 的 II 作底）。`tools/prof_small_topk.py` 的 slack 分类器对"整环拉长"型 env3 会**漏报**，
> 已在该探针里用 baseline-bubble 修正。

## 5. 局限与下一步

- **只覆盖 topk=1024**（用户指定；topk=2048 在 prefill 下会被 dispatcher 路由到 regular kernel，未测）。
  topk 越小、N_blk 越少、fill/drain 占比越大，稳态结论可能变化——需单独扫 topk 才能补全。
- ~~**rescale 分支未被触发**~~ → **已在 §5.5 验证**：构造命中 `cur_pi_max−mi>6` 的输入，rsc% 0→100%，
  kernel 翻到 env3 主导（Fig B），II +27%。剩余开放点：真实推理数据里 rescale 的实际触发频率分布，决定它在多大程度上偏向 Fig B。
- **KV（环2）为间接判定**：未直接给 gather/mask 打戳，靠"II 对 s_kv 不变"反推 KV 被藏住。
  若要直接确认 KV 永不 binding，可按设计文档把 `T_G`/`T_MK` 戳补上（已留接口）。
- **单 tile 采样**：每个 workload 只取 cluster0/cta0 的第一个 tile（前 16 block），块间 II 有 ~10% 抖动；
  如需更稳的稳态估计可改多 tile 采样（设计文档 §5 已留选项）。

---

## 7. 理论一致性核对（TC 吞吐 / MFU）

把 `qk_occ`、`pv_occ`、`T_SMl` 拿去和 B200 tensor core 理论吞吐对，验证数字合理。

**FLOP 账（每 cluster=2 SM、每 block）**：

| MMA | 输出 | 收缩维 | MAC/cluster | FLOP/**SM** |
|---|---|---|---|---|
| QK `P=Q·Kᵀ` | H_Q×(B_TOPK·2)=128×128 | D_K=512 | 128·128·512 = 8.39M | **8.39M** |
| PV `O+=S·V` | H_Q×D_V=128×512 | B_TOPK=64 | 128·512·64 = 4.19M | **4.19M** |

QK 的 MAC **正好是 PV 的 2 倍**（QK 的 N×K=128×512 vs PV 的 512×64），这就是实测 `qk_occ:pv_occ≈2.1` 的来源。
（P 在 tmem 占 384→512 共 128 列，印证 QK 发射 N=128。每 SM 做半个 2SM-MMA：QK 每 CTA `128×128×256`、PV 每 CTA `128×256×64`，与上表一致。）

**B200 BF16 峰值**（dense ~2.25 PFLOPS @ 148 SM、rated boost ~1.965 GHz）：
`FLOP/cyc/SM = 2.25e15/(148×1.965e9) ≈ 7737`（硬件常数，与运行时频率无关 → cycle-MFU 不依赖实际 boost）。
→ 理论 cyc：**QK = 8.39M/7737 ≈ 1084**、**PV = 4.19M/7737 ≈ 542**。

**MFU = 理论 cyc ÷ 实测 occ**（实测取 §2 中位数）：

| op | FLOP/SM | 理论 cyc | 实测 occ (cyc) | **MFU** |
|---|---|---|---|---|
| QK | 8.39M | 1084 | ~1240 | **~88%**（84–95%） |
| PV | 4.19M | 542 | ~570 | **~95%**（91–98%） |

- **两个 MMA 都接近峰值**（QK ~88%、PV ~95%），`II` 里 ~90% 是纯 MMA，~10% 是发射/握手/env3 轻微 bubble
  → 数字层面坐实 **TC 资源界（Fig A）**。
- **QK(88%) < PV(95%)** 的 ~7% 差额不是 QK 效率低，而是 env3 的轻微等待记在了 `qk_occ` 窗口（W8 发 PV 前等 `bar_S_O_full`），与 §3.4 一致。
- **免费交叉验证**：实测 QK 达成 `8.39M/1240 ≈ 6766 FLOP/cyc/SM`。若 B200 dense BF16 真是常被误传的 **1.1 PFLOPS**
  （→3783 FLOP/cyc/SM），实测就是 **179% MFU（物理不可能）**。所以**数据本身证明峰值 ≈ 2.25 PFLOPS**，并排除 1.1 PF。

**T_SMl（非 TC 操作，MFU 不适用，仅量级核对）**：
- 无 rescale ~190 cyc：写 S[64×64] bf16（每线程 4× `st_shared` 128b）+ `fence_view_async_shared` + barrier，延迟主导，合理。
- 有 rescale ~870 cyc（§5.5）：多了 `rescale_O`，即整块 O 累加器 `[64×512]` floats/CTA 的 **tmem read-scale-write**
  （每线程 32768/128=256 floats，`tmem_ld_32dp32b` 一次 32 个 → 8 load+8 store/线程）。多出的 ~680 cyc ≈ 2.7 cyc/elem，与 tmem RMW 量级一致。

> 残余不确定：上面理论 cyc 用了"2.25 PFLOPS @ 1.965 GHz"这一对外参数推 `FLOP/cyc/SM`；若想把 MFU 钉到 ±1%，
> 可用 `3rdparty/microbench-blackwell` 跑一个纯 dense `[128×128×512]` bf16 microbench，实测这台机器的 TC 峰值来标定。

---

## 附：复现

```bash
# 1) 装 torch（cu130）+ 构建依赖
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv/bin/pip install ninja setuptools wheel numpy
# 2) 带插桩编译（sm100 only 提速）
cd 3rdparty/FlashMLA && git submodule update --init csrc/cutlass
CUDA_HOME=/usr/local/cuda-13.3 FLASHMLA_PROF_SMALL_TOPK=1 FLASH_MLA_DISABLE_SM90=1 NVCC_THREADS=32 \
  ../../.venv/bin/python setup.py build_ext --inplace
# 3) 扫 21 个 workload（输出全为 clock64 周期 + MFU）
cd ../.. && .venv/bin/python tools/prof_small_topk.py
# 4) rescale_O 探针（§5.5，Fig A→B 翻转）
.venv/bin/python tools/prof_rescale_probe.py
```
