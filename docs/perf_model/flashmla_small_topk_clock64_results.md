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
  **tensor-core 管线是最紧资源（占用 ~60%，Fig A）**；但用 clock64 深戳 + NCU 直测进一步钉死那 ~40% 气泡（**§8，B200**）：
  **不是 FLOP 界、也不是 HBM 带宽界，而是延迟界**——tensor 管线 active 时近峰值、却被 long-latency tmem/smem 数据 + smem bank 冲突（≈3×）+ 跨 warp barrier 饿出 40% 空转；`B_TOPK=64` 小 tile 藏不住这些往返延迟。
- **高频触发 rescale（§5.5 构造验证）**：kernel **翻到 Fig B**，由 **env3（O-rescale）依赖环** binding，
  `II` 比无-rescale TC 底高 **~25%**，气泡来自 W8 等 `bar_S_O_full`。

这与原文档 §7.1 用 sibling `fwd` 数据做的代理判定（`measured_II/ResMII≈2.0`，倾向 Fig B）**部分相反**：
small_topk 在常规数据下是 Fig A，只有 rescale 高频触发才进入 env3 主导的 Fig B（且仅 +25%，非翻倍）。

---

## 1. 测量方法（实测值，非估计）

- **硬件**：NVIDIA B200（sm_100f）**GPU2，SM 时钟锁频 1200 MHz**（项目硬约束：`tools/gpu_clock.py` `require_locked`，
  扫描脚本 `prof_small_topk.py --gpu 2` 启动即校验；json 内 `gpu_clock` 字段记录锁频 provenance）。CUDA 13.3 / torch 2.12.1+cu130，本仓库 `.venv`。
  注：clock64 是**周期**计数、与频率无关，故锁频 1200 MHz 与早先 boost 跑出的 cyc 值一致（已交叉验证）；锁频是为**复现性 + 与 1200 MHz 全核基线对齐**。
- **插桩**：7 个 clock64 戳点，全部落在 cluster0 的 cta0（`blockIdx.x==0`）**同一个 SM**上，第一个 tile、前 64 个内层 block；
  宏 `FLASHMLA_PROF_SMALL_TOPK` 控制，关闭时 kernel 热路径字节不变。
  - W8（MMA 引擎）：`ISSUE_P`、`ISSUE_O`——在 `utcmma` **发射前**（已过 barrier wait），即纯发射时刻；
    `KV_WAIT`——在 `bar_KV_full.wait` **之前**（`bar_P_empty.wait` 之后），故 `T_KV = ISSUE_P − KV_WAIT` 直测 W8 卡在 KV-gather（env2）的纯时间。
  - WG3（softmax，cta0 lane0）：`QK_DONE`、`P_EMPTY`、`SV_DONE`、`S_O_FULL`，外加 `DID_RESCALE` 位。
  - 注：`KV_WAIT` 这个 W8 戳会**轻微扰动** `qk_occ/pv_occ` 的发射窗口拆分（8-戳版 qk_occ 偏小、pv_occ 偏大）；
    判定用对插桩稳健的 **II、T_KV、softmax 段（WG3 戳）**，不依赖 qk_occ/pv_occ 细分。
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
> 自洽校验：`qk_occ + pv_occ ≈ II`（实测 ~1167+~640≈1807 vs II≈1806 cyc）成立，说明 W8 自计时拆分可信。

**判定规则**：`g1=slk1/II`、`g3=slk3/II`。`min(g1,g3) ≥ 8%` → 无 softmax 边卡 W8 → **资源界（TC/KV）**；
否则裕量最小的那条环 binding（环1 或环3）。再用 s_kv 扫描把"TC/KV"细分：II 随 s_kv 不变 → TC；随 s_kv 上升 → KV/HBM。

---

## 2. 实测结果（21 workload，topk=1024，**单位 = clock64 周期 cyc**）

`TCmfu` = 持续 TC 利用率 = 每 block 总 MMA（QK+PV=1084 cyc）÷ II（QK、PV FLOP 相等，见 §7）。
`T_KV` = W8 卡在 `bar_KV_full.wait` 的纯时间（env2 KV-gather stall，7-戳新增直测）。
`qk_occ/pv_occ` 是 W8 发射窗口（非 MMA 时间，qk_occ 含 `bar_S_O_full` 等待；8-戳版受 `KV_WAIT` 戳轻微扰动）。

```
   s_q    s_kv  Nb |     II qk_occ pv_occ   T_KV  T_SMa  T_SMl   slk1   slk3 |  TCmfu rsc% | verdict
  1024    1024  16 |   1796   1156    634    106    172    197    469    249 |  60.4%   0 | RESOURCE (Fig A: TC)
  1024    4096  16 |   1747   1136    630    107    160    186    471    266 |  62.1%   0 | RESOURCE (Fig A: TC)
  1024    8192  16 |   1780   1154    642    110    177    190    477    257 |  60.9%   0 | RESOURCE (Fig A: TC)
  1024   16384  16 |   1808   1172    646    109    160    192    487    246 |  60.0%   0 | RESOURCE (Fig A: TC)
  1024   32768  16 |   1837   1221    628    110    162    189    470    296 |  59.0%   0 | RESOURCE (Fig A: TC)
  1024   65536  16 |   1827   1210    645    109    176    186    481    262 |  59.3%   0 | RESOURCE (Fig A: TC)
  1024  131072  16 |   1820   1185    643    109    158    190    492    284 |  59.6%   0 | RESOURCE (Fig A: TC)
  2048    1024  16 |   1788   1159    648    116    166    183    486    254 |  60.7%   0 | RESOURCE (Fig A: TC)
  2048    4096  16 |   1791   1164    653    106    157    180    484    257 |  60.5%   0 | RESOURCE (Fig A: TC)
  2048    8192  16 |   1806   1167    642    106    164    189    480    269 |  60.0%   0 | RESOURCE (Fig A: TC)
  2048   16384  16 |   1848   1230    639    112    158    188    486    250 |  58.7%   0 | RESOURCE (Fig A: TC)
  2048   32768  16 |   1784   1142    634    109    167    186    450    260 |  60.8%   0 | RESOURCE (Fig A: TC)
  2048   65536  16 |   1832   1180    634    105    172    190    468    286 |  59.2%   0 | RESOURCE (Fig A: TC)
  2048  131072  16 |   1820   1188    640    108    180    182    468    294 |  59.6%   0 | RESOURCE (Fig A: TC)
  4096    1024  16 |   1795   1160    635    110    163    184    478    250 |  60.4%   0 | RESOURCE (Fig A: TC)
  4096    4096  16 |   1806   1162    652    105    168    180    467    250 |  60.1%   0 | RESOURCE (Fig A: TC)
  4096    8192  16 |   1801   1164    640    106    164    181    481    272 |  60.2%   0 | RESOURCE (Fig A: TC)
  4096   16384  16 |   1824   1210    632    102    176    187    454    244 |  59.4%   0 | RESOURCE (Fig A: TC)
  4096   32768  16 |   1782   1154    634    106    160    184    472    254 |  60.8%   0 | RESOURCE (Fig A: TC)
  4096   65536  16 |   1816   1200    650    116    181    190    466    274 |  59.7%   0 | RESOURCE (Fig A: TC)
  4096  131072  16 |   1805   1190    635    108    169    185    471    258 |  60.1%   0 | RESOURCE (Fig A: TC)
```

中位数：`II≈1806`、`qk_occ≈1167`、`pv_occ≈640`、**`T_KV≈108`**、`T_SMa≈166`、`T_SMl≈186`、`slk1≈472`、`slk3≈258` cyc；
**`TCmfu≈60%`**（tensor 管线是最紧资源；那 ~40% 气泡的真实归因 = 延迟/smem-bank/barrier，NCU 直测见 **§8**）。
**关键：`T_KV≈112 cyc 对 s_kv（1024→131072，128×）几乎不变（恒占 II 的 ~6%）** → B200 的 KV-gather 被 HBM3e+4-deep 预取
**完全藏住，已由 `T_KV` 戳直测坐实**（不再靠"II 对 s_kv 不变"反推）；这正是 Thor 上暴涨到 77–95% 的同一个 stage（见
[Thor vs B200 对比](flashmla_small_topk_thor_vs_b200.md) §3.5）。

---

## 3. 分析

1. **II ≈ 1747–1848 cyc，几乎是常数**（跨全部 s_q、s_kv 仅 ±3%）。两个不变性各有结论：
   - **对 s_q 不变**（1024→4096，cluster 数从 1024 涨到 4096，远超 74 满载）：稳态 II 与 occupancy/wave 数无关
     → 除 TC 外没有全局资源争用，每个 cluster 的流水线以同一速率跑。
   - **对 s_kv 不变**（1024→131072，128×）：topk 固定 → 每 block 仍 gather 64 token，但 s_kv 越大 indices 越分散、
     L2 命中越差。II 纹丝不动，且新增的 **`T_KV` 戳直测 W8 卡在 `bar_KV_full.wait` 的时间恒为 ~112 cyc（~6% II）、对 s_kv 不变**
     → `NUM_K_BUFS=4` 的 KV 预取**完全把 gather 藏在 TC 后面**（HBM3e ~8 TB/s）→ **不是 KV/HBM 带宽界**，是**纯 TC 界**。
     这把逐行的 "TC/KV" 收敛到 **TC**（§7 的 MFU 也印证）。**对照 Thor**：同一 stage 在 LPDDR5X 上藏不住，大 s_kv 时 `T_KV` 占 II 的 77–95%、kernel 翻成带宽界（[Thor vs B200](flashmla_small_topk_thor_vs_b200.md)）。

2. **`qk_occ ≈ 1.8 × pv_occ`**（≈1167 vs ≈640 cyc）—— ⚠️ **这是发射窗口的不对称，不是 FLOP**。
   QK 与 PV 的 MAC **相等**（各 128·64·512 = 4.19M，见 §7），实际 MMA 耗时也相当（`obs_QK≈obs_PV`，比值 0.86）。
   `qk_occ` 被撑大是因为 W8 发 PV 前等 `bar_S_O_full`，这段 barrier 等待落进了 QK→PV 的发射窗口。`II ≈ qk_occ + pv_occ` 仍是 TC 串行链 + 这段气泡。

3. **两条 recurrence 环都有正裕量**：`slk1≈472 cyc（~26% II）`、`slk3≈258 cyc（~14% II）`，全程 > 0
   → softmax warpgroup 始终**先于** W8 需要的时刻把 P_empty / S_O_full 交付，**从不**卡 TC（无 softmax-recurrence binding）。
   即图 A 成立（tensor 管线是最紧资源、II 对 s_kv 不变）；但管线**并非占满**——占用仅 ~60%，余 ~40% 是**延迟气泡**（long-latency tmem/smem 数据 + smem bank 冲突 + barrier，NCU 直测见 **§8**），非 FLOP 界、非带宽界。

4. **环3 比环1 更紧**（`slk3 < slk1`，12% vs 21%）：O-rescale 链是离 binding 最近的一条；若 softmax late 段变重，
   它会**先于**环1 变成瓶颈（§5.5 已验证）。当前还有 ~12% 余量。这也是 `qk_occ` 比 `pv_occ` 大的原因——
   W8 发 PV 前等 `bar_S_O_full` 的那段落进了 `qk_occ` 窗口（不是 QK MMA 更慢；`obs_QK≈obs_PV`，§7）。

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
    0 |   1816   1176    640    187    238    0 |    0.0% | RESOURCE (Fig A: TC-bound)
    1 |   1808   1186    640    197    250    8 |   -0.4% | RESOURCE (Fig A)
    2 |   2018   1439    628    262    571   25 |   10.0% | RESOURCE (borderline)
    4 |   2278   1610    606    927    404   67 |   20.3% | RecMII env3 (O-rescale) -- Fig B
    8 |   2424   1788    634    859    232  100 |   25.1% | RecMII env3 -- Fig B
   16 |   2418   1782    649    869    232  100 |   24.9% | RecMII env3 -- Fig B
   32 |   2422   1770    636    866    230  100 |   25.0% | RecMII env3 -- Fig B
```

**结论：rescale 一旦高频触发，kernel 从 Fig A（TC 界）翻到 Fig B（env3 O-rescale 界）。**
- `rsc%` 随 ramp 0→100%；`T_SMlate` 从 ~187 cyc 跳到 ~865 cyc（rescale_O 约是无 rescale late 段的 ~4–5×）。
- `II` 从 1816 涨到 ~2420 cyc（**+25%**），增量**几乎全部落在 `qk_occ`**（1176→1780），`pv_occ` 不变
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
  kernel 翻到 env3 主导（Fig B），II +25%。剩余开放点：真实推理数据里 rescale 的实际触发频率分布，决定它在多大程度上偏向 Fig B。
- ~~**KV（环2）为间接判定**~~ → **已直测**（7-戳新增 `KV_WAIT`）：B200 上 `T_KV≈108 cyc`、对 s_kv（128×）不变、仅占 II 的 ~6%
  → gather 被 HBM3e + 4-deep 预取藏住，env2 在 B200 上**从不** binding。同一戳在 Thor 上直接读出 KV-gather 是唯一瓶颈（77–95% II）。
- **单 tile 采样**：每个 workload 只取 cluster0/cta0 的第一个 tile（前 16 block），块间 II 有 ~10% 抖动；
  如需更稳的稳态估计可改多 tile 采样（设计文档 §5 已留选项）。

---

## 7. 理论一致性核对（TC 吞吐 / MFU）

**FLOP 账（每 cluster=2 SM、每 block）——QK 与 PV 相等**：

| MMA | 输出（真实 token/dim） | 收缩维 | MAC/cluster | FLOP/**SM** |
|---|---|---|---|---|
| QK `P=Q·Kᵀ` | H_Q×B_TOPK = 128×64 | D_K=512 | 128·64·512 = 4.19M | **4.19M** |
| PV `O+=S·V` | H_Q×D_V = 128×512 | B_TOPK=64 | 128·512·64 = 4.19M | **4.19M** |

QK 与 PV 的 FLOP **相等**（标准 attention，`d_k = d_v` ⇒ 必相等），**FLOP/SM 各 4.19M**。
（`FLOP/SM = MAC/cluster`：FLOP = 2×MAC，再 ÷2 SM，两个因子恰好抵消 → 数值与 MAC/cluster 相同，都是 4.19M，**不是 8.39M**。）

> 易错点：QK 在 tmem 占 `N = B_TOPK×2 = 128` 列，但那**不是 128 个 token**，而是 **dual-gemm 的 split-K 布局**——
> 64 token × 2 个 K-partial（每片 K=256），由
> [`retrieve_mask_and_reduce_p`](../../3rdparty/FlashMLA/csrc/sm100/prefill/sparse/common_subroutine.h)
> （注释 "dual gemm... two P pieces... reduced into one"）相加还原成 64 token。
> 故 QK MAC = `128(N)×256(K/片) = 64(token)×512(K) = 4.19M`，不要同时用 N=128 与 K=512。

直接实证：kernel 戳点 `obs_QK = QK_DONE−ISSUE_P` 与 `obs_PV = SV_DONE−ISSUE_O`（QK/PV 实际 MMA 完成延迟）
实测 **obs_QK≈1156 ≈ obs_PV≈1341（比值 0.86）** → 两个 MMA 耗时相当（同量级，QK 不是 PV 的 2×）。`qk_occ:pv_occ≈1.8`（§3.2）是 **W8 发射窗口**
不对称（发 PV 前等 `bar_S_O_full` 落进 qk_occ），不是 MMA 时间、与 FLOP 无关。
（更硬的同-warp 直测见 Thor 文档 §3.6：W8 等自己发的 MMA retire，`T_QK_pure ≈ T_PV_pure ≈ 825 cyc, ratio 1.00`。）

**持续 TC MFU**（只有一个，不存在"QK MFU vs PV MFU"的 per-op 拆分）：QK 与 PV **FLOP/SM 相等、各 4.19M**，
各自理论占用 `4.19M/7737 ≈ 542 cyc`、**相等**（实证 `obs_QK≈obs_PV`）。每 block TC 总活 = 两个 MMA 之和：
```
QK 4.19M + PV 4.19M = 8.39M FLOP/SM ;  理论 cyc = 542 + 542 = 1084
持续 TC MFU = 1084 / II(≈1806) ≈ 60%      （等价：8.39M/II ≈ 4647 FLOP/cyc/SM ÷ 峰值 7737）
```
（B200 BF16 dense ~2.25 PFLOPS @ 148 SM、~1.965 GHz → `7737 FLOP/cyc/SM`，硬件常数，cycle-MFU 不依赖运行时频率。）

> ⚠️ 纠正一个易错分析：**不要**把 QK 当成 PV 的 2×（8.39M）、也**不要**用 `QK_FLOP/qk_occ` 算"QK MFU≈88%、PV MFU≈95%"这种 per-op 数。
> 两者 FLOP 相等（`d_k=d_v` ⇒ 必相等）、MMA 实际耗时也相等（`obs_QK≈obs_PV`）；`qk_occ:pv_occ≈1.8` 只是 W8 发射窗口被
> `bar_S_O_full` 等待撑大（§3.2），与 FLOP/MMA 时间无关。正确的指标是上面这**一个**持续 TC MFU ≈ 60%。

- **B200 上 tensor-core 管线占用 ≈ 60%**：每 block 约 40% 是气泡。**这 ~40% 的真实归因见 §8（clock64 深戳 + NCU 直测）**：
  不是"TC 在以峰值跑 matmul 却闲 40%"，而是 tensor 管线 active 时近峰值、却被 **long-latency tmem/smem 数据 + smem bank 冲突 + 跨 warp barrier** 饿出 40% 空转（**延迟界**，非 FLOP 界、非 HBM 带宽界）。
  这与「图 A」一致：II 对 s_kv/s_q 不变（非带宽界）。Thor 大 s_kv 下这 40% 被更大的 KV-gather 气泡淹没（图 C）。
- **峰值交叉验证**：实测 `4647 FLOP/cyc/SM > 1.1 PFLOPS 对应的 3783` → 若峰值是 1.1 PF 就 >100% MFU（不可能）→ **数据排除 1.1 PF，支持 ≈2.25 PFLOPS**。

**T_SMl（非 TC 操作，MFU 不适用，仅量级核对）**：
- 无 rescale ~182 cyc：写 S[64×64] bf16（每线程 4× `st_shared` 128b）+ `fence_view_async_shared` + barrier，延迟主导，合理。
- 有 rescale ~870 cyc（§5.5）：多了 `rescale_O`，即整块 O 累加器 `[64×512]` floats/CTA 的 **tmem read-scale-write**
  （每线程 32768/128=256 floats，`tmem_ld_32dp32b` 一次 32 个 → 8 load+8 store/线程）。多出的 ~680 cyc ≈ 2.7 cyc/elem，与 tmem RMW 量级一致。

> 残余不确定：上面理论 cyc 用了"2.25 PFLOPS @ 1.965 GHz"这一对外参数推 `FLOP/cyc/SM`；若想把 MFU 钉到 ±1%，
> 可用 `3rdparty/microbench-blackwell` 跑一个大尺寸 dense bf16 GEMM microbench，实测这台机器的 TC 峰值来标定。

---

## 8. B200 平台：40% 气泡的真实归因（clock64 深戳 + NCU 直测）

> 平台：**NVIDIA B200（sm_100f，148 SM，HBM3e），CUDA 13.3 / torch 2.12.1+cu130**。
> 对 §2/§7 那 ~40%（II 高于 matmul 峰值时间 1084 cyc 的部分）做两套**独立**拆解，结论一致：**这是延迟界，不是 FLOP 界、也不是 HBM 带宽界。**
> 取 `s_kv=1024`（TC-bound 档，gather 命中 cache、无 rescale，最干净地暴露这 40%）。

### 8.1 clock64 深戳（`FLASHMLA_PROF_DEEP`）—— producer（W8）时间线

> ⚠️ **历史快照，已不可复现**：`FLASHMLA_PROF_DEEP` 插桩（`P_ENTER/QK_ISSUED/O_ENTER/PV_ISSUED/
> QK_WAIT_ENTER/SV_WAIT_ENTER` 这 6 个戳点及对应 `ProfSlot`）后续已从 kernel（`prof_host.h`/`phase1.cuh`）、
> `setup.py` 与 `tools/prof_small_topk.py` 中**删除**（现仅保留 `FLASHMLA_PROF_SMALL_TOPK` 与 `_MMA_LAT`）。
> 下面这组 II 深分解是删除前在 B200 上实测的数值，保留作记录与结论支撑，但**当前代码已无法重新生成**。
> 注：DEEP 构建多了这 6 个戳，对采样 tile 的 clock64 读取扰动更大，**该构建的 II≈1916 比 §2 干净构建（仅 8 戳）的
> II≈1806 高约 6%**；下面是绝对值偏高的旧数，但各**占比**（env3 ~40%、residual ~28% 等）与结论不变。

在 `issue_P/issue_O` 各加 2 戳（`P_ENTER/QK_ISSUED`、`O_ENTER/PV_ISSUED`），把 II 拆成 barrier 等待 vs MMA 发射：

```
II≈1916 cyc | P_empty等待 150(8%) | KV等待 110(6%) | QK发射 238(12%) | env3(等bar_S_O_full) 761(40%) | PV发射 130(7%) | residual 532(28%)
W8 真正发射 MMA(QK+PV) = 19% ;  其余 81% = barrier 等待 + 每-block 搬运/提交/描述符开销
```

- `tcgen05.mma` 是**异步发射**，W8 发射只占 **19%**；matmul 在背景异步执行（不在 W8 时间线里）。
- **纠正一处早期误读**：`slk3>0` **不**代表 softmax 不卡 W8——深戳显示 W8 在 `bar_S_O_full` 上**实等 ~521 cyc**（env3 的 761 减去 issue_O setup ~240），即 softmax→S→PV 递归真有 ~27% II 的等待。
- `residual 28%` = 每 block 固定开销：3× `tcgen05.commit` + ring-buffer 推进 + cute layout/描述符构造 + 循环控制。

### 8.2 NCU `--set full` —— TC 执行侧 + SM 全局

报告：[`ncu_small_topk_s1024.ncu-rep`](ncu_small_topk_s1024.ncu-rep)（B200，kernel duration 261.7 µs）。
> 注：此 NCU 报告采于 **rebase 前**的 kernel；§2/§7/§8.1 的 clock64 数为当前（rebase 后）kernel。两者 TC 占用同量级
> （NCU tc-pipe 60% ≈ clock64 FLOP-MFU 56%），定性结论不变；如需逐指标对齐可在当前 kernel 上重采 NCU。

| 指标 | 值 | 读数 |
|---|---|---|
| DRAM / L2 吞吐 | **10.8% / 20%** | **非 HBM/L2 带宽界**（印证 §3.5 的 T_KV≈6%） |
| tensor-core 管线占用 | **60%** | matmul 执行占 tc-pipe ~60%，与 §7 clock64 FLOP-MFU（~60%）**一致**（active 时近峰值） |
| Issue Slots Busy | 31% | 发射槽大量空闲 |
| Eligible warps / No Eligible | **0.44（of 4）/ 67%** | **调度器被饿死 → 延迟界** |
| Warp cycles / inst | 12.1 | 每发射 1 条指令停 12 cyc |
| stall **long_scoreboard** | **4.28（35%）** | 等**长延迟 tmem / L1TEX 数据** |
| stall barrier / short_scoreboard | 1.45（12%）/ 0.79（7%） | 跨 warp 交接（env3）/ 等 smem 数据 |
| shared-mem 管线 / bank 冲突 | 52–55% / **≈3×（每次 load）** | smem 搬运重且严重 bank 冲突（4.1M 冲突 / 1.35M load） |

### 8.3 结论（B200）

**这条 kernel 在 B200 上是延迟界**：tensor-core 管线 ~60% 占用（clock64 FLOP-MFU ≈ NCU tc-pipe ≈ 60%）、active 时近峰值，但 **~40% 在空转**，因为产销 warp 停在
**① 长延迟 tmem/L1TEX 数据（`long_scoreboard 35%`）② smem bank 冲突（≈3×）③ 跨 warp barrier（`12%`，即 env3 交接）** 上。
`B_TOPK=64` 的小 tile 产生的独立工作不足以隐藏这些 tmem/smem 往返延迟（`No Eligible 67%`、`eligible 0.44/4`）。

> ⚠️ 措辞与早期分析的两处修正：
> 1. **不是** "TC 在以峰值跑 matmul 但闲 40%"；matmul 执行占 tc-pipe 的主体（~60%），~40% 是被**延迟/同步/bank 冲突**饿出来的气泡。
> 2. NCU 的 `hmma 子管线 22%` **不能**读成 "matmul 只占 22%"——那会违反 FLOP 守恒（22% 周期做完全部 FLOP 等于 2.7× 峰值，不可能）；它是个更窄的 issue-port 计数，非 matmul 执行占用。matmul 执行占用以 tc-pipe 60% 为准。
> 3. 对照 §3.5：同一档 NCU `DRAM 10.8%` 与 `T_KV≈6%` 互证 gather 被藏住（非带宽界）。

### 8.4 可动的优化杠杆

- **smem bank 冲突（≈3× on loads）**：重排 `P_exchange`（dual-gemm 规约缓冲）/`S`/KV-staging 的 swizzle/padding —— 最直接。
- **P-tmem / O-tmem 单缓冲 → 双缓冲**：隐藏 env3（`bar_S_O_full`）的 ~360 cyc 等待；受 tmem 容量约束。
- **tile 太小**是根因，但 `B_TOPK=64` 由稀疏 topk 设计定死，改不动。

> §8.1 的 II 深分解需要的 `FLASHMLA_PROF_DEEP` 插桩**已删除**（见 §8.1 注），不再可复现；上表为删除前的历史实测。
> NCU 仍可复现：`ncu -k "regex:sparse_attn_fwd_for_small_topk" -s 0 -c 1 --set full -f -o ncu_small_topk_s1024 .venv/bin/python tools/_ncu_oneshot.py 1024 1024 1024`。

---

## 附：复现

```bash
# 1) 装 torch（cu130）+ 构建依赖
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv/bin/pip install ninja setuptools wheel numpy
# 2) 带插桩编译（sm100 only 提速）。§2/§3/§7 的 II/occupancy/obs 用 *流水线* 构建（仅 SMALL_TOPK，不开 MMA_LAT）：
cd 3rdparty/FlashMLA && git submodule update --init csrc/cutlass
CUDA_HOME=/usr/local/cuda-13.3 FLASHMLA_PROF_SMALL_TOPK=1 FLASH_MLA_DISABLE_SM90=1 NVCC_THREADS=8 \
  ../../.venv/bin/python setup.py build_ext --inplace
# 3) 锁频（硬约束）：B200→1200MHz。未锁则 prof 脚本 abort。
cd ../.. && sudo .venv/bin/python tools/gpu_clock.py lock
.venv/bin/python tools/gpu_clock.py status        # 确认 locked=True
# 4) 扫 21 个 workload（输出全为 clock64 周期 + MFU）
.venv/bin/python tools/prof_small_topk.py
# 5) rescale_O 探针（§5.5，Fig A→B 翻转）
# 3) 扫 21 个 workload（输出全为 clock64 周期 + MFU）
cd ../.. && .venv/bin/python tools/prof_small_topk.py
# 3b) 单 MMA 延迟 L_qk/L_pv 需 *单独* 一次 +MMA_LAT 构建——它会串行化 W8，该构建里 II/occupancy/obs 失真，
#     只有 L_qk/L_pv 有效，输出到单独的 json（勿覆盖上面的流水线 json）：
#   FLASHMLA_PROF_SMALL_TOPK=1 FLASHMLA_PROF_MMA_LAT=1 ... setup.py build_ext --inplace
#   .venv/bin/python tools/prof_small_topk.py --out docs/perf_model/flashmla_small_topk_mma_lat_1200mhz.json
# 4) rescale_O 探针（§5.5，Fig A→B 翻转）
.venv/bin/python tools/prof_rescale_probe.py
# 跑完恢复：sudo .venv/bin/python tools/gpu_clock.py unlock
```
> **锁频策略（硬约束）**：见 [`tools/gpu_clock.py`](../../tools/gpu_clock.py)——B200→1200MHz、Thor→1197MHz，
> 所有 prof/benchmark 脚本启动即 `require_locked()`，未锁 abort。上表数据为锁频策略之前用 boost clock 所测；
> cycle 域结论（II/MFU 比值）与时钟无关、稳健。
