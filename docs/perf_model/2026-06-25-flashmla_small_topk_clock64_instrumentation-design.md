# 设计文档：`fwd_for_small_topk` clock64 打戳 → 每 workload 判定 ResMII vs RecMII

> 目标：给 `3rdparty/FlashMLA/csrc/sm100/prefill/sparse/fwd_for_small_topk/head128` 这个稀疏 MLA prefill
> kernel 加 `clock64()` 时间戳，跑出真实的逐 block 流水线 timeline，从而对**不同 workload** 给出判定：
> 它落在**资源界（ResMII，图 A）**还是**依赖环界（RecMII，图 B）**，并定位是哪条 recurrence 环 binding。
>
> 关联：[`flashmla_small_topk_stage_model.md`](flashmla_small_topk_stage_model.md)（stage 建模 / 依赖图 / II 模型）、
> [`flashmla_pipeline.drawio`](flashmla_pipeline.drawio)（图 A / 图 B）。

---

## 0. 背景变化（相对 stage_model 文档 §7）

stage_model.md §7.2 列了三个"无法真正打戳"的硬约束。本设计成立的前提是其中**最关键的一条已失效**：

| stage_model §7.2 的约束 | 现状（2026-06-25） |
|---|---|
| 本机是 Jetson Thor（aarch64），无 B200 | **已失效**：本机 x86_64，**8× B200**（compute_cap 10.0），CUDA 13.3、nvcc 13.3，可本地编译运行 |
| kernel 无任何 clock64 插桩 | 仍成立 → **本设计要补的就是它** |
| 只在 d_qk=512 & topk≤1280 才 dispatch；现有 benchmark 全是 d_qk=576 | 仍成立 → 用 d_qk=512、h_q=128、topk≤1280 的 workload 命中它（见 §5） |

dispatch 路径已确认：`h_q=128 && d_qk=512 && topk<=1280` →
`Fwd_Sm100_Head128_Small_TopK_Impl`（[`sparse_fwd.h:221-234`](../../3rdparty/FlashMLA/csrc/api/sparse_fwd.h)）。
现有 `tests/test_flash_mla_sparse_prefill.py` 的 perf 模板 `(512,64,512,...)`、`(512,128,1024,...)` 已经命中它。

---

## 1. 关键洞察：单一 SM 时基即可测核心环

- Cluster = `[2,1,1]` = 2 CTA = **2 个 SM**；MMA 是 2SM UMMA，由 **cta0** 的 warp8 发射、multicast。
- 每个 CTA 都有完整 512 线程 = 4 个 warpgroup。所以 **cta0 这个 SM 上同时有 W8（MMA 发射）和它自己的 WG3（softmax）**。
- 核心 recurrence 环（环 1 P-tmem、环 3 O-rescale）全部发生在 W8↔WG3 之间，**都在 cta0 这一个 SM 上**。
- `clock64()` 是 per-SM 计数器 → 在 cta0 内的 W8 与 WG3 之间**直接可比**，无需跨 SM 对齐、无需 `%globaltimer`。

> 这把"需要绝对时间轴才能定位是哪条环"（stage_model §6 末）的难点降为：在 cta0 一个 SM 上记录绝对 clock64 timeline 即可。

---

## 2. 输出机制：编译开关 + `__device__` 全局缓冲（推荐方案）

**要求**：flag 关闭时对 kernel 数值与性能**零影响**，不动 `SparseAttnFwdParams`，不破坏正确性测试路径。

- 新增编译宏 `FLASHMLA_PROF_SMALL_TOPK`（setup.py 读环境变量，仅给该 kernel TU 加 `-D`）。
- 宏**关闭**：现有代码逐字不变（所有插桩在 `#ifdef` 内）。
- 宏**打开**：
  - 在 kernel TU 定义一个 `__device__` 静态数组
    `uint64_t g_prof_buf[N_SAMPLED_ITERS][N_STAMPS]`（+ 一个 `g_prof_meta`：实际记录的 block 数）。
  - **只采样一个 cluster、一个 tile、前 N 个内层 block**：`blockIdx.x ∈ {0,1}`（cta0 这一个物理 cluster）、
    `outer_loop_phase` 的第一次外层迭代、内层 `k < N_SAMPLED_ITERS`（默认 64）。
    → 缓冲固定、O(几 KB)，扰动局部化到一个 cluster。其余 cluster 走原路径。
  - 新增导出函数 `flash_mla.get_prof_buffer()`：`cudaMemcpyFromSymbol` 把 `g_prof_buf` 拷回 host，返回 numpy/torch。

> 为什么不改 `SparseAttnFwdParams` 加 debug 指针：会牵动 params struct、host 接口、pybind 与所有调用点，
> 且把 debug 路径混进正确性路径。`__device__` symbol + `cudaMemcpyFromSymbol` 完全旁路，最干净。

---

## 3. 戳点（只打核心 recurrence 边，6 个点）

按用户选择"只打核心 recurrence 边"。所有戳记录**绝对 `clock64()`**（不是直接算差值），逐内层 block `k` 一行：

| 戳 | 记录线程 | 代码位置（phase1.cuh） | 含义 |
|----|----------|----------------------|------|
| `ts_issueP[k]`  | W8 cta0（已 elect 的单线程） | `issue_P` 内 `utcmma_ts` **前一行**（L570，即 `bar_P_empty.wait`+`bar_KV_full.wait` **之后**）| TC 真正开始算 QK |
| `ts_issueO[k]`  | W8 cta0 同线程 | `issue_O` 内 `utcmma_ss` **前一行**（L591，即 `bar_S_O_full.wait` **之后**）| TC 真正开始算 PV |
| `ts_QKdone[k]`  | WG3 cta0 代表 lane（`idx_in_warpgroup==0`） | `bar_QK_done.wait` 返回后，L812 后 | softmax 看到 P 就绪 |
| `ts_Pempty[k]`  | WG3 同 lane | `bar_P_empty.arrive` 处，L824 | softmax 取走 P（解锁 QK_{k+1}）|
| `ts_SVdone[k]`  | WG3 同 lane | `bar_SV_done.wait` 返回后，L858 后 | 上一次 PV 完成 |
| `ts_SOfull[k]`  | WG3 同 lane | `bar_S_O_full.arrive` 处，L872（含 rescale_O）| S/O 就绪（解锁 PV_k）|

> **戳点放在 MMA-issue 点（barrier wait 之后）的语义**：`T_QK = ts_QKdone − ts_issueP` 与 `T_PV = ts_SVdone − ts_issueO`
> 是**纯 MMA 延迟**（不含 W8 的等待）；而 `II = ts_issueP[k+1] − ts_issueP[k]` 含等待 → `bubble = II − (T_QK+T_PV)`
> 就是 W8 在 `bar_P_empty`/`bar_KV_full`/`bar_S_O_full` 上的总停顿。归因哪条环：对齐 `bubble` 与 softmax 侧到达戳——
> `ts_issueP[k+1]` 紧跟 `ts_Pempty[k]`（距离 1）→ 环1 P-tmem；`ts_issueO` 紧跟 `ts_SOfull` → 环3 O-rescale；
> 若 II 随 s_kv 升而 `T_QK` 也含明显前导停顿 → 环2 KV（需加 gather 戳坐实，本轮留作 fallback）。

实现要点：
- W8 侧戳由 issue 线程（L537 `warp_idx==8 && cta_idx==0 && elect_one_sync()`）直接写。
- WG3 侧戳由 cta0、`idx_in_warpgroup==0` 的那一个 lane 写（避免 128 线程重复写 + 串行化）。
  cta_idx 判定：WG3 在 L787 的 `else` 分支，需额外用 `cta_idx==0` 限定只记 cta0。
- 写入用普通 `g_prof_buf[k][i] = clock64();`，放在 barrier 边界**之后/之前**的既有控制流里，
  尽量不引入新的 `__syncwarp`/分支，最小化对流水线节奏的扰动。
- `should_scale_o`（L837，数据相关）会让 `T_SMlate` 是否含 rescale 随 block 变 → 额外记一个 bit
  `did_rescale[k]`（打包进某个戳的高位或单列），分析时区分。

---

## 4. 派生指标与 A/B 判定（host 端分析）

逐 block（取稳态段，掐掉 fill/drain 前后各若干 block）：

```
T_QK[k]      = ts_QKdone[k]  - ts_issueP[k]
T_PV[k]      = ts_SVdone[k]  - ts_issueO[k]
T_SMa[k]     = ts_Pempty[k]  - ts_QKdone[k]      # softmax 取 P 段（环1）
T_SMlate[k]  = ts_SOfull[k]  - ts_SVdone[k]      # rescale+写回段（环3）
II_meas[k]   = ts_issueP[k+1]- ts_issueP[k]      # TC 发射节奏 = 实测每 block 周期
```

聚合（稳态中位数）：
```
ResMII  = median(T_QK + T_PV)        # 图A：TC 资源界
II      = median(II_meas)
bubble  = II - ResMII                # TC 上解释不了的气泡
```

**判定规则（每 workload 输出一行）：**

| 条件 | 判定 |
|------|------|
| `bubble / II < 0.10` | **资源界（图 A）**：TC 跑满，`II ≈ T_QK+T_PV` |
| 否则且 `II ≈ T_QK + T_SMa`（更接近它） | **RecMII：环1 P-tmem 单缓冲** binding |
| 否则且 `II ≈ T_PV + T_SMlate` | **RecMII：环3 O-rescale 链** binding |
| 否则 | 报告残余气泡，列出 4 个候选环长，标"未归因"（留待加 gather/mask 戳）|

阈值 0.10 是初值，跑出真实分布后可校。输出同时附 `clock64→ns` 换算（用 `clock64` 频率或 `%globaltimer` 抽样一次校准），便于和 stage_model §7.1 的代理数据（~2.5 µs/block）对照。

---

## 5. Workload sweep（prefill，正常 dispatch 命中 small_topk）

**模式确认：prefill**（`SparseAttnFwdMode::Prefill`）。固定 `h_q=128, d_qk=512, topk=1024, have_attn_sink=True`
→ `topk=1024 ≤ 1280` 且满足 small_topk 全部 feature → **正常 dispatcher 直接路由到 small_topk**
（[`sparse_fwd.h:221-234`](../../3rdparty/FlashMLA/csrc/api/sparse_fwd.h)），无需绕过 dispatch。

变量（两条正交的轴）：

- **`s_q ∈ {1024, 2048, 4096}`** —— occupancy / wave 数轴。grid=`[2*s_q,1,1]`，cluster=2 → s_q 个 cluster。
  本机 B200 一个 2-CTA cluster 占 2 个 SM，148 SM 最多并发 74 cluster；s_q∈{1024,2048,4096} 远超 74
  → 满负载、多 wave、稳态充分。看 II 是否随 occupancy 稳定（稳态 II 应与 s_q 无关，若有关说明有全局资源争用）。
- **`s_kv ∈ {1024, 4096, 8192, 16384, 32768, 65536, 131072}`** —— KV locality / 带宽轴。
  topk 固定 1024（N_blk=16 不变），但 indices 落在 `[0, s_kv)` → s_kv 越大，gather 的 L2 命中越低、HBM 压力越大，
  会通过 `issue_P` 里的 `bar_KV_full.wait` 把 KV 延迟灌进 TC 发射节奏。看 II 是否随 s_kv 上升 → KV 带宽界（环2）冒头。
- `topk = 1024` 固定 → `N_blk = ceil(1024/64) = 16` 个内层 block/tile。采样窗口（前 64 block）覆盖完整一个 tile 的
  fill→steady→drain。topk=2048 按用户要求**不跑**（>1280 会落到 regular kernel）。

→ 共 **3 × 7 = 21 个 workload**。输出表：`(s_q, s_kv) → ResMII(ns) | II(ns) | bubble% | 判定 | binding 环`。

> 正确性：sweep 前先用 `tests/test_flash_mla_sparse_prefill.py` 的一个 small_topk case（如 s_kv=8192, topk=1024,
> h_q=128, d_qk=512）验证宏关闭时数值仍 pass，确保插桩不改结果。
> 因 topk=1024 固定且 N_blk=16 较小，稳态段窗口偏短 → 分析时 fill/drain 各掐 2~3 个 block 后取中位数，必要时加大采样 tile 数。

---

## 6. venv / 编译 / 运行（全部落在 `ukernel_perf/`）

1. `python3 -m venv ukernel_perf/.venv`；装与 CUDA 13.3 匹配的 torch（cu13 wheel）。
2. `git submodule update --init 3rdparty/FlashMLA/csrc/cutlass`（嵌套 submodule，setup.py 依赖）。
3. 编 flash_mla：`FLASHMLA_PROF_SMALL_TOPK=1 FLASH_MLA_DISABLE_SM90=1 pip install -e 3rdparty/FlashMLA`
   （禁 sm90 加快编译；只要 sm100f）。
4. 新建驱动 `ukernel_perf/tools/prof_small_topk.py`：构造上面 sweep 的输入张量 → 调 kernel →
   `flash_mla.get_prof_buffer()` 拿戳 → §4 分析 → 打印表 + 落 json 到 `docs/perf_model/`。
5. 插桩本身改的是 submodule 内的 `phase1.cuh`（gated by 宏）；保留为 patch（`3rdparty/FlashMLA` 是 submodule，
   改动不污染主仓库历史，必要时 `git -C 3rdparty/FlashMLA diff` 导出）。

---

## 7. 文件清单（产物）

| 文件 | 改动 |
|------|------|
| `3rdparty/FlashMLA/csrc/sm100/prefill/sparse/fwd_for_small_topk/head128/phase1.cuh` | 加 `#ifdef FLASHMLA_PROF_SMALL_TOPK` 戳点（6 个）+ `g_prof_buf` 定义 |
| `3rdparty/FlashMLA/csrc/.../prof.cuh`（新） | `g_prof_buf` / 采样判定宏 / `get_prof_buffer` 导出，集中插桩逻辑 |
| `3rdparty/FlashMLA/setup.py` | 读 `FLASHMLA_PROF_SMALL_TOPK` 环境变量 → 加 `-D` |
| `3rdparty/FlashMLA/csrc/flash_api.cpp`（或 pybind 入口） | 注册 `get_prof_buffer` |
| `ukernel_perf/tools/prof_small_topk.py`（新） | sweep + dump + 分析 + 打表 |
| `docs/perf_model/flashmla_small_topk_clock64_results.md`（新，运行后） | 真实 A/B 结论表 |

---

## 8. 风险 / 待确认

- **插桩扰动**：写 `g_prof_buf` 是普通 global store，可能轻微拖慢被采样的那个 cluster。缓解：只采样 1 个 cluster、
  只前 64 block、只单 lane 写；分析取稳态中位数。若担心，可对照"插桩 vs 不插桩"的 kineto kernel 时间确认整体偏移可忽略。
- **clock64 频率**：B200 上 `clock64` 频率需实测/查询以换算 ns；A/B 判定本身是比值，不依赖绝对换算。
- **嵌套 submodule 改动管理**：改的是 3rd-party submodule，主仓库只记录 submodule commit 指针；插桩 diff 单独留存。
- **编译时间**：sm100f + cutlass 首次编译较久；用 `FLASH_MLA_DISABLE_SM90=1` 和 `NVCC_THREADS` 加速。
