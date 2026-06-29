# FlashMLA `fwd_for_small_topk` prefill — stage-isolation ukernels 设计

> 目标:把 small_topk prefill kernel 按流水线 stage 拆成可**独立编译运行**的 micro-kernel(ukernel),
> 每个 ukernel **只跑一个 stage**、**准确测出该 stage 的性能**,在**功能/写法/资源占用(smem、tmem、cluster)**上
> 与原 kernel 尽量一致,并支持**多硬件平台**(B200、Thor、其他 b200-like sm_10x/11x)。
>
> 关联:原 kernel [`phase1.cuh`](../../../3rdparty/FlashMLA/csrc/sm100/prefill/sparse/fwd_for_small_topk/head128/phase1.cuh)、
> 阶段建模 [`flashmla_small_topk_stage_model.md`](../../perf_model/flashmla_small_topk_stage_model.md)、
> clock64 实测 [`flashmla_small_topk_clock64_results.md`](../../perf_model/flashmla_small_topk_clock64_results.md)、
> 模板参考 [`3rdparty/microbench-blackwell/umma_latency`](../../../3rdparty/microbench-blackwell/umma_latency)。

---

## 0. 范围

- **本次只做 QK-MMA(S2)一个 stage,作为框架模板**;框架(harness + Makefile + 计时 + 跨平台)一并做扎实。
- 后续 stage(PV-MMA、softmax、KV-gather、Q-load/UTCCP、epilogue)复用同一 harness,只换 stage body —— 不在本 spec 实现,但结构要为其留好接口。

---

## 1. 关键决策(已确认)

| 决策 | 选择 |
|---|---|
| ukernel 结构 | **单 stage 隔离 + 全资源占用**(其余 stage 不在,但 smem/tmem/cluster 与原 kernel 一致) |
| 保真度/依赖 | **复用 FlashMLA 设备头文件**:include 原 `config.h` / `kerutils` / `common_subroutine.h` / `cutlass`,直接调同一批 helper(`utcmma_ts` 等);**不依赖 torch** |
| 平台 | **B200 / Thor / 其他 b200-like**,Makefile 单 `ARCH` 开关 |
| 计时 | clock64 周期(平台无关)为主;**latency**(自轮询完成)+ **throughput**(背靠背)两种模式 |

---

## 2. 目录结构与构建(独立、microbench-blackwell 风格)

```
stages/flashmla/prefill/small_topk/
  common/
    stage_harness.cuh    # 共享:2-CTA cluster 启动、全 smem(SharedMemoryPlan)+tmem(512列) 分配、
                         #       clock64 计时、SM 时钟 spin 标定、dummy 输入填充、结果打印
  qk_mma/
    qk_mma_stage.cu      # QK-MMA stage ukernel(本次实现)
    Makefile             # 仅 nvcc;-I 到 FlashMLA csrc/kerutils/cutlass/cccl;-arch 由 ARCH 决定;无 torch
  README.md              # 平台 arch 码表 + 用法 + 各 stage 状态
```

- 每个 stage 独立 `.cu` + `Makefile`(各 stage body 差异大,不用单文件宏切换;但共享 `common/stage_harness.cuh`)。
- `make` 编译、`make run` 跑;`make ARCH=sm_110a run` 跑 Thor。
- **独立性**:只需 nvcc + FlashMLA 头文件(已在 submodule)。验证过 `config.h`/设备 helper 仅依赖 cute/cutlass/kerutils,**无 torch**。

**Makefile 要点**(仿 [`umma_latency/Makefile`](../../../3rdparty/microbench-blackwell/umma_latency/Makefile)):
```make
NVCC ?= nvcc
ARCH ?= sm_100a                      # B200; Thor: sm_110a; 其他 b200-like: sm_10xa/sm_11xa
FM := ../../../../../3rdparty/FlashMLA/csrc
INCLUDES := -I$(FM) -I$(FM)/kerutils/include -I$(FM)/cutlass/include \
            -I$(FM)/cutlass/tools/util/include -I$(CUDA_HOME)/include/cccl
NVCCFLAGS := -O3 -std=c++20 --expt-relaxed-constexpr --expt-extended-lambda \
             -gencode arch=compute_$(ARCH:sm_%=%),code=$(ARCH)
```
（`cccl` include 是 CUDA 13.x 的 libcu++ 路径,host/device 都要,见 B200 构建经验。）

---

## 3. 资源保真(满足"smem/tmem 与原 kernel 一致")

harness 直接实例化原 `KernelTemplate<SparseAttnFwdMode::Prefill, 512>`(来自 `config.h`),复用其**真实**类型:

- **smem**:动态 smem 大小 = `sizeof(KernelTemplate<...>::SharedMemoryPlan)`(逐字段与原 kernel 相同);`cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, that_size)`。
- **tmem**:`cute::TMEM::Allocator2Sm().allocate(512, ...)` —— 与原 kernel 同样占满 512 列;`tmem_cols`(O@0 / Q@256 / P@384)沿用原定义。
- **cluster / 线程**:`dim3 cluster(2,1,1)`、`512` 线程/CTA、`__launch_bounds__(512,1,2)` —— 与原 kernel 一致(2-SM UMMA 必须 2-CTA cluster)。
- **barrier**:用原 `transac_bar_t`、同样的 init(`bar_QK_done.init(1)` 等),保证发射/完成路径一致。

> 这样 register/smem/occupancy 压力与原 kernel 同档,测出的 stage 成本才有可比性。

---

## 4. QK-MMA stage ukernel(本次实现)

**stage 定义**(取自原 `issue_P`):`P = Q·Kᵀ`,2-SM TS UMMA,A=`tQ`(tmem Q),B=`sK`(smem K),写 `tP`(tmem P)。

**初始化(一次性,不计入 stage 计时)**:
- 填 `smem.K` 为 dummy bf16(任意有限值,保证 MMA 真执行)。
- 把 Q 经原 **UTCCP** 路径搬进 tmem `tmem_cols::Q`(与原 prologue 同写法),得到有效 `tQ`。
- 构造与原 kernel 相同的 `TiledMMA_P`、`tQ`/`sK`/`tP` fragment(`tP.data()=tmem_cols::P` 等)。

**计时(W8 = warp8/cta0/`elect_one_sync()`,与原一致,clock64)**:
- **latency 模式**:发 1 个 QK MMA → `umma_arrive`(commit)→ W8 用**非挂起、非消费** `try_wait` 自轮询完成 → stamp。`L = t_done − t_issue`。**验收门槛:复现 in-kernel `L_qk ≈ 821 cyc`**(见 §6)。
- **throughput 模式**:连发 `N` 个 QK MMA 到**少量轮转的 P 累加器**(足够在飞以掩盖延迟)→ `总时间 / N` = 单 MMA 的 TC 占用(≈ ResMII 贡献,~542 cyc 量级)。
- 两种都输出 clock64 周期;附 spin 标定的 GHz 仅供 ns 参考。

**输出**:`QK-MMA stage: latency=<L> cyc, throughput=<T> cyc/mma`,以及 arch、smem 字节、tmem 列数(便于核对资源一致)。

---

## 5. 跨平台(B200 / Thor / b200-like)

- **唯一开关 = Makefile `ARCH`**:B200 `sm_100a`、Thor `sm_110a`、其他 `sm_10xa/11xa`。发 `-gencode arch=compute_<X>,code=sm_<X>`,对应 FlashMLA 的 `FLASHMLA_SM100_CODE`。
- **设备守卫自动解析**:`KERUTILS_ENABLE_SM100A` 在 `__CUDA_ARCH__ ∈ [1000,1200)` 自动开([`common.h:60`](../../../3rdparty/FlashMLA/csrc/kerutils/include/kerutils/device/common.h#L60)),覆盖 B200(1000)、Thor(1100)、其他 sm_10x/11x,排除消费级 sm_120。无需手动宏。
- **结果平台可比**:主输出是 **clock64 周期**(每-SM 硬件计数,平台无关);ns 由**运行时 spin-loop 标定 SM 时钟**得到(CUDA 13 移除了 `cudaDeviceProp.clockRate`),自适应 B200(~1.85–1.96 GHz)/Thor(~1.26 GHz)。
- ukernel 内**无平台 `#ifdef`**;唯一平台输入是 `-arch`。README 给 arch 码表。

---

## 6. 验收标准

1. **独立编译**:`cd stages/flashmla/prefill/small_topk/qk_mma && make`(默认 B200)零错误产出可执行;`make ARCH=sm_110a` 也能编(Thor 交叉编,产出 cubin,不要求本机跑)。
2. **资源一致**:ukernel 打印的 smem 字节 == `sizeof(SharedMemoryPlan)`、tmem == 512 列、cluster==2。
3. **准确性(核心)**:B200 上 latency 模式复现 **`L_qk ≈ 821 cyc`(±5%)** —— 与 `FLASHMLA_PROF_MMA_LAT` 的 in-kernel 实测一致。这是"准确测出 stage 性能"的硬验收。
4. **写法一致**:QK MMA 调用 = 原 `ku::utcmma_ts(tiled_mma_P, tQ, sK, tP, true)`,同 fragment/layout/tmem_cols,无重写。

---

## 7. 非目标 / 留待后续

- 其余 5 个 stage(PV-MMA、softmax、KV-gather、Q-load/UTCCP、epilogue)本 spec 不实现,但 harness 接口为其预留。
- 不接 torch、不接原 host launcher(`run()`);ukernel 自带 `main()` 直接 cluster-launch。
- Thor 上的实跑数(本机无 Thor 时)留待有硬件时补;本次保证可交叉编译。

---

## 附:为什么不用"全骨架仅目标 stage 活跃"

保留 4-warpgroup 全骨架能保留 stage 间资源竞争,但:① 难以隔离**单** stage 的纯成本(竞争混入);② 重、复杂。
本设计用"单 stage 隔离 + 全资源占用"——既给出干净的单 stage 成本(latency/throughput),又通过分配等量 smem/tmem/cluster 保留资源**压力**(占用层面的一致),是两者的折中,且与 microbench-blackwell 既有风格统一。
