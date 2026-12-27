# Halcyon

在 8G 显存、16G 内存的笔记本上跑 Qwen4-35B-A3B 的本地推理引擎。

基于 [PolyStrata](https://github.com/simplexai-labs/PolyStrata) 改（fork），合入
[appergb/Qwen4-8G-Turbo](https://github.com/appergb/Qwen4-8G-Turbo) 的 `qwen4-sm89.patch`（Apache-2.0），
并从 [Basalt](https://github.com/jesdga95/basalt) v0.9.0（MIT）原样搬来字节流匹配 respell（长任务不重读）
和单槽会话排队；再加上针对 8G 显存和长任务改的部分：专家在显存 / 内存 / 固态之间流动、检查点重排、VISION_RESERVE 等。

模型是 Qwen4-35B-A3B（GSQ-RCO IQ3_XXS 主权重 + Q8_0 PLE 表），权重不在仓库里。
英文说明 [HALCYON.md](HALCYON.md)，逐文件改动 [PATCHES.md](PATCHES.md)，版权与来源 [NOTICE](NOTICE)。

> **本分支补充（Windows / RTX 3060 Ti 8G / 16G 内存）**：包含 Windows 构建修复、`STRATA_POLY_PIN_HEADROOM_MIB`、
> RTX 3060 Ti 实测配置与踩坑记录，详见 [Windows / RTX 3060 Ti 8G / 16G 内存实测补充](#windows--rtx-3060-ti-8g--16g-内存实测补充)。

---

## Windows / RTX 3060 Ti 8G / 16G 内存实测补充

以下是本 fork 新增的 Windows 实测分支，和上面原版 Halcyon 的 Linux / RTX 5060 Laptop 数据相互独立。
完整配置模板见 [examples/strata_win_rtx3060ti.example.json](examples/strata_win_rtx3060ti.example.json)。

测试平台：Windows 11 / RTX 3060 Ti 8 GB（sm_86，驱动 621.40）/ AMD Ryzen 5 5600（6 核 12 线程）/
16 GB 内存 / CUDA 13.5.79 / MSVC 19.52（Visual Studio 18 / 2026）/ CMake 4.3.1-msvc1 / Ninja 1.13.2。
模型：Qwen4-35B-A3B GSQ-RCO IQ3_XXS + Q8_0 PLE（`--ram-experts-mib 7600`，部分专家放主机内存）。

### 本分支代码改动

- `engine/src/poly/engine.cpp`：新增环境变量 `STRATA_POLY_PIN_HEADROOM_MIB`（单位 MiB，合法范围 0–65536），
  用于覆盖 `kPinnedRamHeadroomBytes` 默认的 3072 MiB 锁页内存余量。它作用于 `compute_pinned_ram_budget` 与
  `compute_unbounded_lock_cap` 的调用点（warm swap 初始化、加载以及外部锁页上限）；不设置或值非法时仍用默认值。
- `engine/src/quant/x86/dot_avx2.cpp`：`poly_silu_span_avx2` 的定义去掉 `STRATA_RESTRICT`，与
  `engine/src/poly/cpu_experts.cpp` 中的声明一致，修复 MSVC 的 LNK2019 无法解析外部符号；数值逻辑不变。

编译产物不放进源码目录，也不提交进 Git：`build/` 已被 `.gitignore` 忽略。本机把发布用的
`strata-poly.exe` 单独放到仓库外的 `G:/AI/Halcyon-bin/`。

### Windows 编译（VS 2026 + CUDA 13.5 + sm_86）

```bat
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
set "CMAKE=C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
set "NINJA=C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
cd /d G:\AI\Halcyon\engine
"%CMAKE%" -G Ninja -B ..\build -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CUDA_ARCHITECTURES=86-real -DSTRATA_BUILD_POLY=ON ^
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF ^
  -DCMAKE_CUDA_COMPILER="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5/bin/nvcc.exe"
"%NINJA%" -C ..\build strata-poly
```

首次配置约 20 秒、编译 185 个目标；之后只改 1–2 个源文件时 `ninja` 只重编对应目标并重新链接 `build/strata-poly.exe`。
该 exe 是单文件（约 65 MB），导入 `cublas64_13.dll`（其余是系统自带 MSVC/UCRT 运行库），所以运行环境需要
CUDA 13.5 的 `bin/x64` 在 `PATH` 中（或把 `cublas64_13.dll`、`cublasLt64_13.dll` 放到 exe 同目录）。

### 推荐配置（RTX 3060 Ti 8G + 16G）

完整模板：`examples/strata_win_rtx3060ti.example.json`。相对基础配置（comment640ck），核心增量是：

- 参数：`--prompt-batch 1024`（优于 2048/4096），保留 `--window 8`、`--threads 6`、`--vram-reserve-mib 640`、
  `--ram-experts-mib 7600`、`--max-context 524288 --kv nvfp4`。
- 无损内核栈环境变量：
  `STRATA_MMVQ_IL_PF=3`、`STRATA_POLY_MOE_FUSED=1`、`STRATA_POLY_GR_FAST=1`、`STRATA_B6_MMVQ_ROWS=4`、
  `STRATA_PLE_CACHE_ROWS=4194304`、`STRATA_POLY_STAGE_RING=0`、`STRATA_POLY_STREAM_STAGE=1`、`STRATA_POLY_CPU_SPIN_US=0`。
- 速度优先可选（会改变部分专家路由）：再加 `--cache-bias 0.5 --cache-bias-from-rank 2`；如果要严格保持原路由，
  删掉这两项即为无损版（本机对应 `combo_kernel` 配置）。

### 实测结果（RTX 3060 Ti 8G + 16G，同机顺序对比）

900 token 生成（`combo_bias`，67 token 提示词）：

| 项 | 自动频率（未锁） | 锁频 1980 / 7001 后 |
|---|---|---|
| 生成时 GPU 状态 | P3，780 / 5001 MHz | P2，1950~1965 / 6801 MHz |
| 900 token 耗时 | 18.13 s（49.6 tok/s） | 13.41 s / 12.97 s（67.1 / 69.4 tok/s） |
| 生成时功耗 中位 / 峰值 | 65.9 / 67.8 W | 90.9~93.7 / 149.8~151.2 W |
| 空载功耗 | 21.9 W（P8，210/405 MHz） | 62.7 W（P0，1980/7001 MHz） |

16 轮增量长上下文（约 8K → 127K prompt）：

| 配置 | 16 轮增长总耗时 | 累计提示词读取 | 后续纯解码 | 后续工具调用解码 |
|---|---:|---:|---:|---:|
| 原始基线 `comment640ck` | 209.6 s | 162.1 s | 50.3 tok/s | 61.3 tok/s |
| + 无损内核栈（`combo_kernel`） | 130.2 s（-37.9%） | 113.3 s | 47.1 tok/s | 58.1 tok/s |
| + cache-bias（`combo_bias`） | 130.6 s（-37.7%） | 117.1 s | 69.8 tok/s | 75.1 tok/s |
| `combo_bias` + GPU 锁频（较 `combo_bias` 再 -32.3%） | 88.4 s（较原始基线 -57.8%） | 78.1 s | 136.7 tok/s | 143.6 tok/s |

注：测试时有 Qoder/Edge/DSH Next 等桌面后台，存在系统噪声；上表为同机多轮/锚点对照后的结果。
`combo_kernel` 的收益主要在长上下文读取与 prefill；`combo_bias` 额外显著提升 decode；锁频进一步提升约三成以上。

### 踩过的坑

1. **RTX 3060 Ti 在推理时会降到 P3（最大坑）**
   - 默认状态生成时长期停在 P3、核心 780 MHz、显存 5001 MHz、约 66 W（上限 200 W），并不是 P0。
   - 最小化任务管理器不会唤醒它（实测仍为 P3、780/5001，900 token 18.93 s vs 基线 18.13 s）。
   - 需要用管理员终端锁频：`nvidia-smi -lgc 1980`、`nvidia-smi -lmc 7001`（先 `nvidia-smi -q -d SUPPORTED_CLOCKS`
     确认本卡最高档位是 2100 / 7001，`-lmc` 需 RTX 30 系及以上）。普通权限会报
     `The current user does not have permission to change clocks`。
   - 锁频后负载下实际显示 P2、约 1950~1965 / 6801 MHz，仍比 P3 的 780/5001 高很多；收益见上表。
   - 用完务必要恢复：`nvidia-smi -rgc`、`nvidia-smi -rmc`，或重启电脑。锁频空载功耗从 ~22 W 升到 ~63 W，
     生成峰值约 151 W，建议只在跑模型时锁。
   - 视频/社区里的 Force P2 State（NVIDIA Profile Inspector）主要针对 P2，且要第三方工具、管理员和重启；
     本机在 P3，直接用 `nvidia-smi` 锁频即可。
2. **不要让 `--expert-profile` 直接指向仓库里的内置 profile**
   - 引擎退出时会 `save_profile()` 把使用计数写回 `--expert-profile` 指定的文件（除非设 `STRATA_POLY_PROFILE_RO=1`）。
   - 直接指向 `terminal/data/profiles/qwen4exp-40x256.prof` 会把它从 10,295 行/总计数 1.9M 写成 10,475 行/951M，
     导致工作区变脏且热点分布被自己的测试带偏。请复制一份到仓库外，或设 `STRATA_POLY_PROFILE_RO=1` 只读使用。
3. **MSVC 编译 LNK2019：`poly_silu_span_avx2` 无法解析**
   - 声明（`cpu_experts.cpp`）没有 `STRATA_RESTRICT`，定义（`dot_avx2.cpp`）带了 `__restrict`，MSVC 对指针修饰的
     名字修饰不一致导致链接失败；去掉定义上的 `STRATA_RESTRICT` 即可，逻辑不变。
4. **VS 2026 的 CMake/Ninja 选择**
   - 系统 `C:\Program Files\CMake` 是 4.0.1，不认 VS 18（2026）；要用 VS 自带的 `4.3.1-msvc1` CMake 和 Ninja 1.13.2，
     先 `vcvars64.bat`。Git Bash 里没有 `ninja`，要用完整路径或在 x64 Native Tools 命令提示符里执行。
   - CUDA 架构写 `86-real`（RTX 3060 Ti 是 sm_86），不要照抄原版 README 的 `120-real`（sm_120 是 RTX 50 系）。
5. **这些参数/组合别照抄或别再开**
   - `--window 16` 非法：合法范围是 1–8（或 0 用模型自带）。
   - `--threads 8` 比 6 慢（本机 6 核 12 线程，prefill 约 -12%）；`--prompt-batch 4096` 比 1024 慢；
     `STRATA_POLY_READ_MIB=512/1024` 比 256 慢；`--ram-experts-mib 8000` 比 7600 慢。
   - `STRATA_POLY_STAGE_RING=0` 要和 `STRATA_POLY_STREAM_STAGE=1` 成对使用。
   - 实测有害或无效：`--draft-screen`、`STRATA_B6_MMVQ_ROWS=0`、`STRATA_POLY_WIDE_MMA=0`、
     `STRATA_POLY_STOCHASTIC_MTP=0`、`STRATA_POLY_MTP_CUMULATIVE=0`、`STRATA_POLY_OMNI_TREE=0`、`STRATA_QSA_V3=0/2`、
     `STRATA_DCUT=1`、`STRATA_POLY_HC_NATIVE=0`、`--lookup 6`、`--swap-adaptive`、`STRATA_POLY_THIN_PREFILL=1`、
     `STRATA_PREFILL_CPU_SHARE=0`、`STRATA_PLE_THREADS=12`、`--vram-reserve-mib 512`（不增加专家数）、
     `--dense-requant q4_0+head`、`--snap-dtype fp16`（未复现收益）。
   - `--cache-bias 0.5 --cache-bias-from-rank 2` 是有损/改路由的提速项，实测生成代码质量检查仍通过，但与原始路由不同；
     追求稳定输出请只用无损内核栈。`--tail-skip 4 --tail-renorm` 单独看快，但与 cache-bias 叠加深测无额外收益且
     质量风险更高，推荐配置没有启用。
6. **16 GB 内存的锁页余量**
   - `STRATA_POLY_PIN_HEADROOM_MIB` 默认 3072 MiB；部分 128K 配置设 512 MiB 可以锁更多专家到内存，但和
     Qoder/IDE 同时跑时容易触发内存压力/裁剪；推荐配置未覆盖该值，保持默认，按实际可用内存谨慎调整。
   - 显存预留 `--vram-reserve-mib 640` 是实测平衡点；若同时开占用显存的 IDE/桌面程序，建议提高到 1024 并重测。
7. **其它**
   - 先在桌面空闲时测速；后台应用、显存/温度、驱动状态都会影响结果，尽量用 3~4 个基线锚点/重复取中位数。
   - 编译产物 `strata-poly.exe` 与 CUDA 架构/驱动相关，且依赖 `cublas64_13.dll`；不要把它提交到仓库或跨机直接使用。

---

## 实测结果

机器：RTX 5060 Laptop 8 GiB（sm_120）/ Intel Core Ultra 7 251HX（18 核）/ 16 GB 物理内存
（15.0 GiB 可用）/ Kubuntu 26.04.1 LTS / CUDA 13.1 / gcc 15.2。

| 项 | 数值 |
|---|---|
| 上下文 | 524,288 tokens（`--kv nvfp4`）|
| decode（72K prompt，官方采样，xhigh）| 110–130 tok/s（MTP 接受率 ~54%）|
| 长任务 decode（加权）| 113.7 tok/s（86 请求 / 65 分钟 / 370K 上下文）|
| 缓存命中（长任务，Pi Agent）| 99.88%（25.3M prompt tokens，只新读 29,089）|
| 热缓存 prompt 读取 | 中位 0.8 s（只读 26–1,000 个新 token）|
| 专家分布 | 显存 4,390 / 内存 6,106 + 1,965 空槽（2.0 GiB）|
| PLE 行缓存命中 | 86–91%（S3-FIFO，2M 行，跨重启持久化）|
| 视觉 | mmproj，CPU 弹性视觉编码 + 图片缓存 |

### 长任务 #1：浮屿（Three.js 场景）

一次完整 Agent 任务：86 请求 / 约 65 分钟（10:39:54 → 11:44:22）/ 370K 上下文。
提示词：[`examples/prompts/fuyu.md`](examples/prompts/fuyu.md)。

| 项 | 数值 |
|---|---|
| prompt 总量 | 25,307,810 tokens，复用 99.88%（25,278,662；新读 29,089）|
| 上下文峰值 | 371K / 512K |
| 输出 | 342,319 tokens，加权 decode 113.7 tok/s |
| prompt 读取 | 中位 0.8 s；首轮 4,552 token 读 9.3 s |
| GPU | 中位 90%，68–69 °C，~77 W |
| 内存 / swap | 13.1 GiB / 3.3 GiB（8 GiB zram）|

分上下文长度（每请求 decode 中位 / 缓存命中 / prompt 读取中位）：

| prompt 长度 | 请求 | decode t/s | 缓存命中 | prompt 读取 |
|---|---:|---:|---:|---:|
| < 20K | 3 | 110.6 | 44.2% | 3.5 s |
| 60–120K | 1 | 137.4 | 97.6% | 2.0 s |
| 120–200K | 9 | 132.7 | 99.97% | 0.7 s |
| 200–300K | 9 | 111.9 | 99.98% | 1.2 s |
| 300–370K | 64 | 87.3 | 99.94% | 0.6 s |

> 300K 以后 decode 从 ~133 掉到 ~87：显存专家被 KV 挤到内存（VRAM hit 74% → 50%）。

Prefill：

| 场景 | 速度 |
|---|---|
| 全程平均（29,089 新 token / 104.3 s）| 279 tok/s |
| 冷读（首轮 4,552 token）| 491 tok/s（9.3 s）|
| 冷读（第 3 轮 7,340 token）| 2,098 tok/s（3.5 s）|
| 热缓存续接（每轮 26–1,000 token）| 0.2–1.7 s（中位 0.8 s）|

各输出类型（1 秒采样，中位；括号内样本数，<20 不列）：

| 输出类型 | 全部 | <120K | 120–200K | 200–300K | 300–370K |
|---|---:|---:|---:|---:|---:|
| thinking | 105.8 (2,201) | 111.9 (1,122) | 116.3 (231) | 102.4 (421) | 86.5 (427) |
| 工具参数：write | 139.6 (488) | — | 149.1 (245) | 133.9 (231) | — |
| 工具参数：edit | 116.6 (234) | — | 134.5 (24) | 121.1 (110) | 107.0 (100) |
| 工具参数：bash | 93.2 (56) | — | — | — | 93.0 (55) |
| answering | 81.4 (24) | — | — | — | 79.0 (21) |

读图（1280×720 截图 → ~951 input tokens，含文字）：

| 场景 | 耗时 |
|---|---|
| 冷（编码器启动 1.0 s + 编码 + 图行读入）| prompt read 6.0 s，整请求 8.8 s |
| 热（同图 `/dev/shm` 命中）| prompt read 0.3 s，整请求 0.9 s |

产物与监控面板：

<img src="docs/media/halcyon-monitor-tall.png" width="720" alt="Halcyon 监控面板">

> 上：PolyStrata 原生监控面板（2560×2800，2× 截屏），86 请求 / 65 分钟 / 2530 万 prompt token、
> 缓存命中 99.88% 的结束状态。
>
> 下：同一轮任务里模型写出的「浮屿」——桌面 1280×720 视口（截图 2560×1440）+ 手机 390×844 视口（截屏 1272×2412）：

<img src="docs/media/fuyu-demo-desktop.png" width="640" alt="浮屿 desktop">
<img src="docs/media/fuyu-demo-mobile.jpg" width="160" alt="浮屿 mobile">

### 长任务 #2：天穹圣城 + 浮屿（含一次上下文压缩）

同一台机器、同款引擎，`reasoning.effort=xhigh`。一个会话里连续跑两个任务：

1. 天穹圣城（req 1–127，73 分钟）
2. 浮屿（req 128–213，40 分钟）——跑到 504K 上下文时 Pi 触发一次上下文压缩（req 140）

采样 1 秒一条（`/metrics`），6,754 条有效样本。

| 项 | 数值 |
|---|---|
| 请求数 / 墙钟 | 213 / 112.6 分钟 |
| 生成时间 | 4,929 s（82.2 分钟）|
| 输出总量 | 519,163 tokens |
| 平均 decode | 104.1 tok/s（活跃秒均值）/ 105.3（输出÷生成秒）|
| 单请求 decode | 中位 103.0，最低 56.5，最高 153.4 |
| 上下文峰值 | 504,173 / 512K |
| prompt 读取 | 中位 0.88 s，p90 4.7 s，合计 507 s（占墙钟 7.5%）|
| MTP 接受率 | 中位 74% |

分段速度：

| 段 | 请求 | 生成秒 | decode 中位 | decode 均值 | 上下文峰值 | 输出 |
|---|---:|---:|---:|---:|---:|---:|
| 任务 1 天穹圣城 | 1–127 | 3,348 | 108.6 | 110.8 | 419K | 378,928 |
| 任务 2 浮屿（压缩前） | 128–139 | 1,006 | 82.7 | 82.5 | 504K | 77,656 |
| 压缩调用本身 | 140 | 82 | 66.2 | 65.9 | 188K | 6,072 |
| 任务 2 浮屿（压缩后） | 141–213 | 440 | 108.5 | 109.4 | 125K | 56,507 |

> 压缩把 504K 的 82.7 换回 108.5，代价是压缩那次调用 3.5 分钟跑在 66。

分上下文长度（生成中，1 秒采样）：

| 上下文 | 样本 | decode 中位 | decode 均值 |
|---|---:|---:|---:|
| 0–50K | 711 | 108.1 | 110.9 |
| 50–100K | 388 | 118.6 | 124.7 |
| 100–150K | 575 | 119.3 | 123.5 |
| 150–200K | 459 | 119.6 | 115.3 |
| 200–250K | 415 | 111.9 | 114.8 |
| 250–300K | 347 | 101.0 | 103.3 |
| 300–350K | 391 | 104.5 | 104.8 |
| 350–400K | 446 | 89.4 | 87.7 |
| 400–450K | 515 | 77.5 | 78.5 |
| 450–500K | 549 | 90.1 | 87.7 |
| 500–504K | 133 | 74.5 | 74.3 |

各输出类型（1 秒采样）：

| 类型 | 样本 | 中位 | 均值 |
|---|---:|---:|---:|
| thinking | 2,850 | 95.8 | 93.9 |
| 工具参数：write | 1,301 | 127.2 | 123.4 |
| 工具参数：edit | 561 | 116.1 | 115.6 |
| 工具参数：bash | 77 | 100.9 | 105.8 |
| 工具参数：read | 24 | 81.3 | 87.9 |
| 工具参数：todo | 6 | 112.3 | 109.9 |
| answering | 107 | 79.2 | 85.2 |

资源占用（任务窗口 112.6 分钟）：

| 项 | 平均 | 中位 | 峰值 | 最低 |
|---|---:|---:|---:|---:|
| 内存 used（15.0 GiB 可用）| 13.16 GiB | 13.12 | 14.03 | 10.94 |
| swap used（8 GiB zram）| 4.08 GiB | 4.07 | 5.42 | 1.69 |
| 显存 used（8 GiB）| 7.75 GiB | 7.75 | 7.75 | 7.65 |
| GPU 利用率 | 68.3% | 90% | 100% | 0% |
| GPU 温度 | 61.7 °C | 63 | 77 | 40 |
| GPU 功率 | 53.8 W | 61.9 | 94.8 | 4.6 |
| GPU 专家个数 | 2,912 | 2,849 | 4,391 | 1,227 |

磁盘：

| 项 | 数值 |
|---|---|
| SSD 读 | 508 GB（冷专家从固态读回）|
| SSD 写 | ~12 GB（3 次对话快照 park ≈ 9 GB）|
| zram swap 压缩写 | 100+ GB（内存内，不算磁盘磨损）|

### 数学基准

| 基准 | 结果（n=3 平均）| 说明 |
|---|---|---|
| AIME 2025 | 87/90 = 96.7% | 3 次错（#7 采样 2、#15 采样 1/2）|
| AIME 2026 | 87/90 = 96.7% | 只有 #15 未过（3 次都打满 128K 输出上限）|

口径：同款引擎，`reasoning.effort=xhigh`，`temperature=1.0 top_p=0.95 top_k=20`，
`max_output_tokens=128000`，无工具；MathArena 风格 `\boxed{}` + last-chance，提取数字精确比对；
3 次独立采样取平均。其它基准未测。

---

## 做了什么

### 1. 专家三档：显存 / 内存 / 固态

- 4,390 个专家放显存（~4.8 GiB），6,106 个锁在内存（`--lock-experts`，~7.1 GiB）
- 显存里的专家会在长任务里慢慢被挤掉（让位给 KV 和新专家）：先落内存，内存不够再退回固态，用到再从文件读回
- `STRATA_POLY_MIRROR_SPARE_GIB=2.0`：内存里留 2 GiB 空槽接被挤出来的专家（空槽不占内存页，放了专家才占）
- `release_cold_pinned()`：内存吃紧时按 LRU + 热度释放最冷的 pin 专家，并清 `lock_asked_` 让专家能回流
- `STRATA_POLY_LOCK_HEADROOM_MIB`（1.5 GiB）+ lock 滞回（释放到 1536 停，回流门槛 2048）
- 释放 piece 时把最热的 1/4 专家重新排队；`lock_queue` 准入门槛 + `recent_>0` 放行；`settle_swaps()` 防悬空
- 释放顺序：先 `soft_floor`（1920 MiB）放 host buffers / 页缓存，再在 `LOCK_HEADROOM`（1536 MiB）放冷专家
- 视觉加载前 `VISION_RESERVE 1536 1536`：先腾 host RAM 再起 CPU 视觉编码器（加载完 avail 仍 ≥1.5 GiB）
- 专家上传到显存：`pinned_upload.hpp` 16 MiB pinned 双缓冲 + `cudaMemcpyAsync` 重叠（cherry-pick 上游 `541b52b54`）
- 专家能在三档之间流动，所以这套配置能稳定开 512K 上下文

### 2. 长任务不重读

- respell（字节流匹配）：Agent 把 thinking 文本回传后重新 tokenize，token 边界一变就被判成不匹配。
  从 Basalt v0.9.0 原样搬来 `meet_held` / `splice_held` / `respell_cap` / `respell_refusal` / `respell_before_media`，
  按字节流把 held ids 拼回 prompt。缓存命中从「每次重读 70–90K」变成 99.88% 复用
- 流式参数顺序：`frontend.py` 按模型写出的顺序即时发出非字符串工具参数。
  原来数组参数攒到 call 结束才发，JSON 成员顺序被重排，回传字节不同，respell 就失配
- decode checkpoint：decode 阶段按块写 checkpoint（`--prompt-cache-every 2048`）。
  检查点按位置分布：最后一个 + anchor（上一轮 prompt 末尾）+ 最新窗口 `max(span, 32768)` 内等分（`--prompt-cache 6`）
- 部分 respell：`meet_held` 整体失配时按字节找最后一个双侧 token 边界对齐点，做 `held[..i0) ++ prompt[j0..)`；
  图片（负 id 占位 run）也能跨过，并重新定位行号
- `drop_for_current()` 保护 prompt / root 的 checkpoint，只淘汰 decode checkpoint
- `resume()` 的 `linear_continue`：部分匹配走 `branch(at)` 并把旧对话 park，不再直接 cut 丢缓存
- idle park 默认关闭（`--conversation-idle-seconds 0`）。新会话顶掉旧会话时仍会 park 到磁盘或内存，
  实现见 basalt `idle_expiry.hpp` 的 `idle_expired_at`
- 磁盘 tier：`--conversation-cache-disk-dir`（16 GiB 上限，4096-cell 内容寻址块），
  `--conversation-cache-disk-max-age-days 2` 启动时清掉 2 天没再用的旧快照

### 3. 单槽会话排队

- `--total-slots 1`（保持单槽，不抢显存）
- `session_fifo.py`：最近跑过的会话在任务还活着（idle 60 s / tool-hold 600 s）期间继续占槽，其他会话排队
- Pi 扩展 `extras/pi/session-activity.ts` 通过 `POST /v1/session-activity` 上报活动，请求带 `x-session-affinity`

### 4. 采样与精度

- KV nvfp4；checkpoint bf16（省一半内存，恢复有 <0.4% 状态舍入，可改 f32 求 bit-exact）
- 采样用官方默认：`temperature=1.0 top_p=0.95 top_k=20`
- 内置 MTP（模型自带 MTP 头）+ `--draft-head-q4` + `--draft-vocab-file`
- `STRATA_POLY_STOCHASTIC_MTP=1`：Leviathan 精确拒绝采样（随机采样下不偏）
- `--dense-requant q6_k`（dense 层重算）

### 5. 其它

- PLE 表 `--ple-direct` 从 GGUF 按需读（不常驻内存），S3-FIFO 行缓存 2M 行落盘复用
- PolyStrata 原生 6 面板网页监控（`http://127.0.0.1:8081/`）
- `script_filter: auto`、expert profile 写回、`--shared-prefix-mib 256`

---

## 模型文件（不在本仓库）

混合精度：主权重 IQ3_XXS，PLE/engram 表（ngram 查表，20.3 GiB）是 Q8_0，用 `--ple-direct` 按需从 GGUF 读。

命名说明：上游 GSQ-RCO 仓（`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`）只有
`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` 一个分片，没有 00002；
PLE/engram 表是单独发布的（`Qwen4-35B-A3B-engram-Q8_0.gguf`，21,760,487,616 B ≈ 20.3 GiB，Q8_0）。
我们把 PLE 表改名成 `...-00002-of-00002.gguf`，让 `--model` 看起来像一份两分片模型。

- `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`（主权重，~14.5 GiB）
- `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` = 改名后的 `Qwen4-35B-A3B-engram-Q8_0.gguf`（PLE 表，Q8_0，~20.3 GiB）
- `Qwen4-35B-A3B-ngram-Q8_0.gguf` → 指向上面 PLE 表的软链（`--ple-gguf` 用）
- `mmproj-Qwen4-35B-A3B-BF16.gguf`（视觉，可选，0.84 GB）
- `draft_vocab.bin`（MTP curated 词表，可选）
- tokenizer 目录（`ps_tokenizer/tokenizer`）

## 编译

```bash
cd engine
cmake -G Ninja -B ../build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120-real -DSTRATA_BUILD_POLY=ON \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF
ninja -C ../build strata-poly
```

## 运行

复制 `examples/strata_turbo.example.json`，填好路径、`api_key`、`exe`（编好的 `strata-poly`）：

```bash
CONFIG=/path/to/strata_turbo.json TOKENIZER=/path/to/tokenizer ./examples/run.sh
```

等价于在 `terminal/` 下：

```bash
python3 -u -m serve.server --engine strata --config /path/to/strata_turbo.json \
  --host 127.0.0.1 --port 8081 --tokenizer /path/to/tokenizer
```

服务提供 OpenAI Responses API（`/v1/responses`），网页监控在 `http://127.0.0.1:8081/`。

## 目录基座

- `engine/`：PolyStrata `5d1dc8a09`（+ cherry-pick `541b52b54`）+ `qwen4-sm89.patch` + 我们的补丁
- `terminal/`（serve / 监控 / CLI）：PolyStrata `e61f1179f`（+ cherry-pick `461599a9c`）+ 我们的补丁
- 其它目录跟随 `e61f1179f`
- 上游 README 保留在 [README.polystrata.md](README.polystrata.md)

## 已知限制

- 只在 RTX 5060 Laptop 8 GiB（sm_120）+ 16 GiB RAM + Kubuntu 26.04 + CUDA 13.1 上实测过；其它显卡按自己的 arch 重编
- 从 Basalt v0.9.0 搬来的 `prefix_anchor.hpp` / `idle_expiry.hpp` / `conv_cache.hpp` 是纯 CPU 头文件（token 字节匹配、空闲判定），与显卡架构无关；`session_fifo.py` 是纯 Python。Basalt 本身只支持 Blackwell（sm_120 / 50 系），但我们只搬了这几个跟 GPU 无关的模块，所以它们在别的显卡上也能用
- 单槽（`total_slots 1`），面向单用户单任务；多人并发用多槽配置（未调过）
- 内存需要 16 GiB 级（`--lock-experts` 把 ~7.1 GiB 冷专家锁在内存里）；内存更少就去掉 `--lock-experts`（冷专家从 SSD 读，变慢）
- 只针对 Qwen4-35B-A3B GSQ-RCO IQ3_XXS 这套权重调过参；别的模型/量化用 PolyStrata 原版配置
- 权重不含；引擎要自己编（约几分钟，见 HALCYON.md「Build」）
- 新会话顶掉旧对话时，旧对话会 park 到磁盘（同步流式写 1.4–3.2 s，期间新请求稍等）；再切回来从磁盘恢复
- `engine/` 基于 PolyStrata `5d1dc8a09`，`terminal/` 基于 `e61f1179f`（说明见 HALCYON.md「Layout note」）

## FAQ

| 现象 | 原因 / 处理 |
|---|---|
| 找不到 `...-00002-of-00002.gguf` | 上游只有 00001；PLE 表是 `Qwen4-35B-A3B-engram-Q8_0.gguf`，我们改名成 00002 |
| `/v1/...` 返回 401 | `examples/strata_turbo.example.json` 的 `api_key` 是 `CHANGE_ME`，改掉或请求带 `Authorization: Bearer <key>` |
| 启动报 `unknown argument` | 用本仓库编的 `strata-poly`（`exe` 指向它）|
| 加载失败 `RAM ran out loading` | 内存不够：去掉 `--lock-experts`（降 `MIRROR_SPARE_GIB` 没用，空槽不占内存）|
| 显存不够 | 降 `--max-context` 或 `--vram-reserve-mib`；保持 `--kv nvfp4` |
| 速度感觉慢 | 官方采样（temp=1.0）下 MTP 接受率 ~54%，110–130 t/s 正常；greedy 会更快 |
| 长任务里切到别的会话 | 单槽会把旧对话 park 到磁盘，切回来恢复（约 1–3 秒）；`session_fifo.py` 让同一会话保持占槽 |
| 想关掉会话排队 | 环境变量 `STRATA_SESSION_IDLE_S` / `STRATA_SESSION_TOOL_HOLD_S` 调小或设 0 |

## 许可与致谢

本仓库是**混合许可**：

- **Apache License 2.0**（全文见 [LICENSE-APACHE](LICENSE-APACHE)）：
  `qwen4-sm89.patch` 来自 [appergb/Qwen4-8G-Turbo](https://github.com/appergb/Qwen4-8G-Turbo)（© 2026 Qwen4-8G-Turbo Contributors），
  该补丁已合入 `engine/`，因此 `engine/` 中由它带来的改动按 Apache-2.0 分发（副本在 `third_party/turbo-qwen4-8g/`）。
- **MIT**（[LICENSE](LICENSE)）：PolyStrata 基础代码（© 2026 Niko1221 / Strata contributors、© 2026 VecSzn / PolyStrata contributors）、
  Basalt v0.9.0 的 `prefix_anchor.hpp` / `idle_expiry.hpp` / `conv_cache.hpp` / `session_fifo.py`（© 2026 Jesús Gulfo，见 `third_party/basalt/LICENSE`）、
  Halcyon 自己的补丁与文档（© 2026 skyrayss and the Halcyon contributors）。
- 模型权重不在本仓库内，按各自作者的许可分发。

两份许可全文都在仓库里：[LICENSE](LICENSE)（MIT）、[LICENSE-APACHE](LICENSE-APACHE)（Apache-2.0）；逐项来源与修改说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 与 [NOTICE](NOTICE)。
