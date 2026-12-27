# Halcyon — Windows / RTX 3060 Ti 8G 实测分支

本仓库是 [Halcyon](https://github.com/Skyrayss/halcyon) 的 fork，针对
**Windows + RTX 3060 Ti 8 GB + 16 GB 内存 + Qwen4-35B-A3B GSQ-RCO IQ3_XXS** 做了构建修复、参数实测与整理。

- 上游 Halcyon 原始说明：[英文版 HALCYON.md](HALCYON.md) / [中文版 README.halcyon.zh-CN.md](README.halcyon.zh-CN.md)
- 上游逐文件改动说明见 [PATCHES.md](PATCHES.md)
- PolyStrata 上游说明见 [README.polystrata.md](README.polystrata.md)
- 版权与第三方来源见 [NOTICE](NOTICE) 和 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

---

## 测试平台

| 项 | 配置 |
|---|---|
| 系统 | Windows 11（10.0.26300） |
| GPU | NVIDIA RTX 3060 Ti 8 GB（sm_86，驱动 621.40，最高档 2100 / 7001 MHz） |
| CPU | AMD Ryzen 5 5600（6 核 12 线程） |
| 内存 | 16 GB |
| CUDA | 13.5.79 |
| 编译工具 | MSVC 19.52（Visual Studio 18 / 2026）、CMake 4.3.1-msvc1、Ninja 1.13.2 |
| 模型 | Qwen4-35B-A3B GSQ-RCO IQ3_XXS 主权重 + Q8_0 PLE 表 |

> 实测仅在本机完成。其它显卡/驱动/内存组合需要按自己的 CUDA 架构重编并重新验证参数。

---

## 本分支改动

### 1. `STRATA_POLY_PIN_HEADROOM_MIB`

文件：`engine/src/poly/engine.cpp`

新增环境变量 `STRATA_POLY_PIN_HEADROOM_MIB`（单位 MiB，合法范围 0–65536），用于覆盖
`kPinnedRamHeadroomBytes` 默认的 3072 MiB 锁页内存余量。它作用于
`compute_pinned_ram_budget` 与 `compute_unbounded_lock_cap` 的调用点（warm swap 初始化、加载以及外部锁页上限）。
不设置或值非法时使用默认值。

### 2. 修复 MSVC 链接错误

文件：`engine/src/quant/x86/dot_avx2.cpp`

`poly_silu_span_avx2` 的定义去掉 `STRATA_RESTRICT`，与 `engine/src/poly/cpu_experts.cpp` 中的声明保持一致，
修复 MSVC 的 `LNK2019` 无法解析外部符号问题；数值逻辑不变。

---

## 编译产物与目录约定

- 编译产物不进源码目录，也不提交到 Git（`build/` 已被 `.gitignore` 忽略）。
- 建议把编译后的 `strata-poly.exe` 单独放到仓库外目录，例如 `G:/AI/Halcyon-bin/`。
- 本仓库新增的实测配置模板：[examples/strata_win_rtx3060ti.example.json](examples/strata_win_rtx3060ti.example.json)。

---

## Windows 编译（VS 2026 + CUDA 13.5 + sm_86）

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

首次配置约 20 秒，编译 185 个目标；后续只改少量源文件时 `ninja` 只重编对应目标并重新链接
`build/strata-poly.exe`。

`strata-poly.exe` 是单文件（约 65 MiB），导入 `cublas64_13.dll`（其余为系统自带 MSVC/UCRT 运行库）。
运行环境需要把 CUDA 13.5 的 `bin/x64` 加入 `PATH`，或把 `cublas64_13.dll`、`cublasLt64_13.dll`、
`cudart64_13.dll` 复制到 exe 同目录。

---

## 推荐配置（RTX 3060 Ti 8G + 16G）

完整配置模板：[examples/strata_win_rtx3060ti.example.json](examples/strata_win_rtx3060ti.example.json)。

按实际情况修改 `model`、`tokenizer`、`exe`、profile、缓存目录等路径，并替换 `api_key`。

相对基础配置（测试中的 `comment640ck`），核心增量是：

- 参数：`--prompt-batch 1024`（优于 2048/4096），保留 `--window 8`、`--threads 6`、
  `--vram-reserve-mib 640`、`--ram-experts-mib 7600`、`--max-context 524288 --kv nvfp4`。
- 无损内核栈环境变量：
  `STRATA_MMVQ_IL_PF=3`、`STRATA_POLY_MOE_FUSED=1`、`STRATA_POLY_GR_FAST=1`、`STRATA_B6_MMVQ_ROWS=4`、
  `STRATA_PLE_CACHE_ROWS=4194304`、`STRATA_POLY_STAGE_RING=0`、`STRATA_POLY_STREAM_STAGE=1`、
  `STRATA_POLY_CPU_SPIN_US=0`。
- 速度优先可选（会改变部分专家路由）：再加 `--cache-bias 0.5 --cache-bias-from-rank 2`。
  模板对应这一档（`combo_bias`）；要严格保持原路由，删除这两项即为无损版（`combo_kernel`）。

---

## 实测结果（同机顺序对比）

### 900 token 生成（`combo_bias`，67 token 提示词）

| 项 | 自动频率（未锁） | 锁频 1980 / 7001 后 |
|---|---|---|
| 生成时 GPU 状态 | P3，780 / 5001 MHz | P2，1950-1965 / 6801 MHz |
| 900 token 耗时 | 18.13 s（49.6 tok/s） | 13.41 s / 12.97 s（67.1 / 69.4 tok/s） |
| 生成时功耗 中位 / 峰值 | 65.9 / 67.8 W | 90.9-93.7 / 149.8-151.2 W |
| 空载功耗 | 21.9 W（P8，210/405 MHz） | 62.7 W（P0，1980/7001 MHz） |

### 16 轮增量长上下文（约 8K → 127K prompt）

| 配置 | 16 轮增长总耗时 | 累计提示词读取 | 后续纯解码 | 后续工具调用解码 |
|---|---:|---:|---:|---:|
| 原始基线 `comment640ck` | 209.6 s | 162.1 s | 50.3 tok/s | 61.3 tok/s |
| + 无损内核栈（`combo_kernel`） | 130.2 s（-37.9%） | 113.3 s | 47.1 tok/s | 58.1 tok/s |
| + cache-bias（`combo_bias`） | 130.6 s（-37.7%） | 117.1 s | 69.8 tok/s | 75.1 tok/s |
| `combo_bias` + GPU 锁频（较 `combo_bias` 再 -32.3%） | 88.4 s（较原始基线 -57.8%） | 78.1 s | 136.7 tok/s | 143.6 tok/s |

说明：

- 测试时有 Qoder/Edge/DSH Next 等桌面后台，存在系统噪声；以上为同机多轮/基线锚点对照后的结果。
- `combo_kernel` 的收益主要在长上下文读取与 prefill；`combo_bias` 额外显著提升 decode；锁频进一步提升约三成以上。
- `cache-bias` 虽通过了当时的生成代码语法/语义检查，但会改变路由；稳定优先请使用无损内核栈。

---

## 256K / 384K / 512K 上下文补测

在「16 轮增量长上下文」之后，用同一份推荐配置（`combo_bias` + GPU 锁频 1980 / 7001）补测了单次超长 prompt 的冷读与热读。

测试方式：

- 每个目标单独重启引擎；prompt 由 heldout token 文档拼接，从零读取，不走 16 轮增量。
- 冷请求：`max_tokens=256`、`temperature=0.3`、`reasoning_budget_tokens=16`、`tool_choice=none`；热请求在同一上下文继续，`max_tokens=192`。
- 因 `reasoning_budget_tokens=16`，每个 HTTP 请求会在引擎里产生「推理段 + 回答段」两次 serve；「冷首轮读取」取第一段，decode 取两段合计。
- 两个请求都因 `max_tokens` 截断（`finish_reason=length`）；本测试只量吞吐，不评价输出质量。
- 测试期间机器上仍有 Qoder / 桌面等后台，系统内存 used 包含这些应用。

### 256K / 384K 结果

| 上下文目标 | 实际 prompt tokens | 冷首轮读取 | 冷阶段总耗时 | 冷 decode（两段合计） | 热阶段总耗时 | 热 decode（两段合计） | prompt 峰值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 256K | 261,972 | 141.6 s（1849.5 tok/s） | 156.4 s | 243 tok / 5.29 s = 45.9 tok/s | 5.54 s | 177 tok / 3.26 s = 54.4 tok/s | 262,301 |
| 384K | 393,044 | 222.1 s（1769.5 tok/s） | 241.5 s | 242 tok / 5.12 s = 47.3 tok/s | 7.23 s | 178 tok / 2.99 s = 59.6 tok/s | 393,373 |

- 热请求几乎全部命中前缀缓存：256K 热阶段只重读 58 tokens（合计 1.80 s），384K 只重读 75 tokens（合计 3.74 s）。
- 资源占用：

| 目标 | 引擎启动 | 启动时专家 VRAM | VRAM 峰值 | 系统内存 used 峰值 | 引擎树 RSS 峰值 | 冷阶段 GPU 功耗 中位 / 峰值 | 冷阶段 GPU 利用率 中位 | 温度峰值 | guards / host trim |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256K | 30.2 s | 3586 / 10496 | 7,462 MiB | 14.80 GiB | 9.03 GiB | 172.6 / 194.2 W | 92% | 50.6 °C | 0 / 1 |
| 384K | 27.5 s | 3589 / 10496 | 7,454 MiB | 14.53 GiB | 9.05 GiB | 169.4 / 195.7 W | 95% | 52.6 °C | 0 / 1 |

- 两次启动的 VRAM pool 分别为 4068 / 4072 MiB；负载下为 P2（约 1935–1950 / 6801 MHz）。
- 除 `--vram-physical` 的提示 WARN 外没有其它 WARN；`VRAM pressure guard` 0 次，引擎裁剪后 `host RAM recovered` 1 次。

### 512K：推荐配置下受 8 GiB 显存限制未通过

512K 目标的 prompt 为 517,075 tokens（1,788,515 字符）。推荐的 `--vram-reserve-mib 640` 下两次尝试都在 prompt 读取阶段返回 HTTP 400：

- **首次（640 MiB）**：启动 pool 4072 MiB、3589 / 10496 专家在 VRAM。读取到 474,736 / 517,075 tokens（308 s，约 1541 tok/s）时，引擎需要把 attention cache 增长到 487,424 行，还差 44 MiB；此时 pool 只剩 14 MiB、专家缓存 0 MiB、attention 已占 3234 MiB。请求总耗时 344.3 s。
- **第二次设 `--vram-reserve-mib 512` 重试**：`terminal/serve/server.py` 的 Windows WDDM guard 会把这个默认值抬回 640 MiB（引擎启动日志显示 `margin left outside it 640 MiB`，pool 4048 MiB）。读取到 466,144 / 517,075 tokens（284 s）时同样差 44 MiB 失败（pool 剩 34 MiB、attention 3190 MiB），总耗时 321.2 s。

原因与结论：

- 640 MiB 是 8 GiB 卡在 Windows 下的 WDDM 安全余量（`qwen4_wddm_reserve_floor_mib`）；继续下调可能影响 PassengerIDE 等桌面 GPU 应用，未作为推荐配置。
- 从 487,424 行增长到 524,288 行还差约 245 MiB 显存（nvfp4 每行约 6.8 KiB），即使略微下调 reserve 也不够。
- 引擎的 `--kv-block-cache` / `--kv-block-stage-above` 可把 attention 缓存放到锁页内存从而读更长 prompt，但 517K 行需要额外约 3.4 GiB 内存；与现有 `--ram-experts-mib 7600`（约 7.6 GiB）叠加会超过本机 16 GB（可用 15.95 GiB）和「总内存小于 14.4 GiB」的预算，因此未纳入推荐配置。
- 本机按推荐配置已验证的范围是 **384K 通过、读取到 474,736 tokens 时触及显存上限**；512K 单条 prompt 在 Windows 8 GiB + 640 MiB 余量下不可行。原 README 的 504K 峰值来自 Kubuntu（无 Windows WDDM 余量）；需要更长上下文时应把客户端压缩阈值压到约 440K–450K 以下（Pi 默认 `contextWindow=524288`、`reserveTokens=16384`，触发点约 507,904 tokens，本次任务 #2 在 456K 就被显存中断，见下节），或使用更大显存 / 更多内存的机器。

---

## Pi CLI 长任务对照（原 README 任务 #1 / #2）

本机装有 Pi CLI v1.11.0，使用隔离的 `--agent-dir` / `--session-dir`（均在仓库外）接入 `127.0.0.1:18098` 的 OpenAI 兼容接口，未改动用户主目录下的 `.pi/agent` 配置。

测试环境与原 README 的差异：

- 硬件：Windows 11 / RTX 3060 Ti 8 GB / Ryzen 5 5600 / 16 GB；原 README 为 RTX 5060 Laptop 8 GB / Core Ultra 7 251HX / 16 GB / Kubuntu 26.04。
- 模型与参数：Qwen4-35B-A3B GSQ-RCO IQ3_XXS，`--thinking xhigh`，`temperature=1.0`、`top_p=0.95`、`top_k=20`，`maxTokens=16384`，`contextWindow=524288`；推荐配置（无损内核栈 + `cache-bias` + GPU 锁频 1980 / 7001）。Pi 开启自动压缩（`reserveTokens=16384`、`keepRecentTokens=20000`）。
- 工具差异：本机 Pi 只启用了内置 `read` / `bash` / `edit` / `write`（`--no-extensions --no-mcp --no-skills --no-prompt-templates --no-context-files`），**没有原 README 任务所用的浏览器 MCP、视觉工具和 todo 工具**。任务 #1 的浏览器渲染自检因此未完成；任务 #2 中模型自行在 `scratch` 里用 `puppeteer-core` 渲染截图并做像素/投影探针，部分补回了自检，但仍不能直接看图。下面的结果用于速度与 token 规模对照，不能直接当作产物质量或完整任务耗时的等价对比。
- 任务 #2 的「天穹圣城」题面不在 Halcyon 仓库中；本次使用公开 benchmark `Wendystar0628/AI-All-Round-Bench` 的 `天穹圣城.md` 作为候选/近似题面（无法确认与原 README 逐字一致）。「浮屿」使用仓库内 [examples/prompts/fuyu.md](examples/prompts/fuyu.md)。

### 任务 #1：浮屿（单任务、新会话）

| 项 | 本机（RTX 3060 Ti / Windows） | 原 README（RTX 5060 Laptop / Kubuntu） |
|---|---:|---:|
| 请求数 | 85 | 86 |
| 墙钟 | 约 40.5 分钟（步骤 39.9 分钟，引擎启动 31 s） | 约 65 分钟 |
| 输出 tokens | 202,102（引擎统计 202,068） | 342,319 |
| 加权 decode | 111.74 tok/s | 113.7 tok/s |
| 上下文峰值 | 226,877 / 524,288 | 371K / 512K |
| prompt 总量 / 命中 | 13,167,631 / 99.67%（新读 44,558） | 25,307,810 / 99.88%（新读 29,089） |
| 自动压缩 | 0 次 | 0 次 |

- decode 单请求中位 102.6、最低 43.3、最高 153.1 tok/s；按上下文分段：<20K 86.7、20–60K 123.0、60–120K 116.7、120–200K 108.7、200–300K 89.8 tok/s。
- MTP 接受率：按请求中位 72.4%，合计 67.9%。prompt 读取中位 0.874 s、p90 3.841 s，合计 140.8 s；首轮 8,824 tokens 冷读 19.37 s（455.6 tok/s）。
- 工具调用：`bash` 50、`write` 9、`edit` 28、`read` 7，其中 12 次报错（多为无浏览器环境下自检脚本/语法修正失败，以及一次 `write` 因 `max_tokens` 截断被 Pi 拒绝后重发）；1 次响应 `stopReason=length`。
- 资源：系统内存 used 中位 14.54 / 峰值 15.27 GiB（最小可用 0.68 GiB，包含 Qoder 和 Pi 等后台，已超过 14.4 GiB 目标）；引擎树 RSS 峰值 9.43 GiB；VRAM 中位 7,546 / 峰值 7,705 MiB；GPU 利用率中位 82%；功耗中位 146.3 W / 峰值 186.4 W；温度峰值 48.8 °C。`VRAM pressure guard` 9 次，host RAM trim 2941 次，无 WDDM/host pressure 告警。
- 产物：`浮屿.html`（93,645 字节），包含 `three@0.170.0` importmap，未检出 TODO/占位符。由于无浏览器和视觉工具，未完成真实浏览器渲染自检（模型尝试过 Playwright/截图检查但环境中没有可用浏览器）。
- 对照结论：请求数和加权 decode 基本一致，但本机输出 token 数、上下文峰值和墙钟都明显更小；这主要来自缺少浏览器/视觉/ todo 工具导致每轮输出更短、少了一部分看图与自检循环，不能等同于原任务同等细节水平。

### 任务 #2：天穹圣城 + 浮屿（同会话）

同一会话（`--session` 续跑，session id `01a2b7cd-…`，只有一个 session 文件）里先跑候选「天穹圣城」题面，再发 [examples/prompts/fuyu.md](examples/prompts/fuyu.md)。**本机未触发上下文压缩：第二步在上下文涨到 456K 时先撞上 8 GiB 显存上限**（与上面 512K 补测同一瓶颈），最后一条请求失败结束。

| 项 | 本机（RTX 3060 Ti / Windows） | 原 README（RTX 5060 Laptop / Kubuntu） |
|---|---:|---:|
| 请求数 | 170 次成功 + 1 次显存失败（步骤 1：124，步骤 2：46） | 213 |
| 墙钟 | 约 111.0 分钟（步骤合计 110.2：71.3 + 38.9；引擎启动 30.5 s） | 112.6 分钟 |
| 生成时间 | 4,236 s（70.6 分钟） | 4,929 s（82.2 分钟） |
| 输出 tokens | 389,883（引擎统计 389,857；步骤 1：251,840，步骤 2：138,043） | 519,163 |
| 加权 decode | 92.03 tok/s（单请求均值 90.9） | 104.1（活跃秒均值）/ 105.3（输出÷生成秒） |
| 单请求 decode | 中位 90.6，最低 25.1，最高 155.5 | 中位 103.0，最低 56.5，最高 153.4 |
| 上下文峰值 | 456,187（加生成 461,776）/ 524,288 | 504,173 / 512K → 压缩到 188K |
| prompt 总量 / 命中 | 40,930,548 / 99.811%（新读 78,091） | — |
| prompt 读取 | 中位 1.46 s，p90 4.50 s，合计 380.5 s（5.7% 墙钟） | 中位 0.88 s，p90 4.7 s，合计 507 s（7.5% 墙钟） |
| MTP 接受率 | 按请求中位 71.2%，合计 70.0% | 中位 74% |
| 自动压缩 | 0 次（未触发） | 1 次（req 140） |

分步速度：

| 段 | 请求 | 生成秒 | 加权 decode | decode 中位（单请求均值） | 上下文峰值 | 输出 |
|---|---:|---:|---:|---:|---:|---:|
| 步骤 1 天穹圣城 | 124 | 2,407 | 104.61 | 96.0（99.6） | 305K | 251,840 |
| 步骤 2 浮屿 | 46 成功 + 1 失败 | 1,829 | 75.48 | 67.6（67.5） | 456K（失败请求 456,194） | 138,043 |

- 同会话续跑正常：第二步起始 prompt 313,593 tokens，其中复用 306,257、只新读 7,340（17.8 s，412.2 tok/s），第一步的 KV 前缀被带了过来；随后 46 次成功请求的上下文从 313K 涨到 456K。
- 中断点：23:50:44，在上一条 456,187 tokens 的请求生成 5,589 tokens 之后，下一条 prompt 456,194 时引擎报 `no VRAM for a prompt's buffers (2 MiB more)`，Pi 以 `stopReason=error` 结束（进程 rc=0，stderr 为空）。这与 512K 补测（474,736 tokens 差 44 MiB）一致：8 GiB + 640 MiB reserve 的长会话实际上限在 456K–475K。
- Pi 的压缩触发点按 `contextWindow - reserveTokens` 估算约 507,904 tokens，本次在到达前就失败，**压缩路径没有被触发/验证**。要在本机 8 GiB 上稳定跑长会话，应把 Pi 的 `contextWindow` / `reserveTokens` 调到约 440K 前触发压缩；原 README 的压缩段（504K → 188K 后中位 108.5 tok/s）本机无法对照。
- 分上下文桶（请求级加权 decode）：步骤 1 为 <20K 91.2（3 请求）/ 20–60K 113.0（8）/ 60–120K 129.4（11）/ 120–200K 110.8（54）/ 200–300K 88.9（45）/ 300–400K 78.8（3）；步骤 2 为 300–400K 82.9（12）/ 400–500K 63.6（34）。本机口径是请求级加权；原 README 是 1 秒采样中位（400–450K 77.5、450–500K 90.1、500–504K 74.5），口径不同，但同样呈现上下文越大 decode 越低。
- 工具调用：`bash` 117、`edit` 68、`write` 22、`read` 1；`tool_errors` 15 次（步骤 1 5 次、步骤 2 10 次：puppeteer 截图/探针超时、脚本语法与路径错误、1 次 `edit` 匹配失败、1 次 `write` 因 `max_tokens` 截断被拒后重发等）；stop 原因 `toolUse` 166 / `stop` 1 / `length` 1 / `error` 1；无自动重试。任务 #2 中模型自行在 `scratch` 下用 `puppeteer-core` 跑无头浏览器，共留下 36 张截图（16 个观景点、导出测试、像素/投影探针），但本机没有视觉工具，无法直接看图。
- 产物：工作目录 115 MB / 3,476 个文件（含 `scratch/node_modules` 与截图）。第一步产出 `index.html`、`src/`、`vendor/three.module.js`、`README.md` 等；第二步新建 `floating-isle.html`（103,012 字节，含 `three@0.170.0` importmap，结尾 `</html>` 完整，未检出 TODO/占位）。第二步在最后一轮「投影探针」自检后、准备继续下一轮编辑时被显存错误中断，没有最终总结回复；文件本身是完整可打开的版本，但任务未自然结束。
- 资源（全程 6,301 条 1 秒采样）：系统内存 used 中位 14.65 / 峰值 15.04 GiB（最小可用 0.90 GiB，包含 Qoder、Pi、无头浏览器等后台）；引擎树 RSS 峰值 9.20 GiB；VRAM 中位 7,479 / 峰值 7,784 MiB（第二步）；GPU 利用率中位 81% / 均值 56.2%；功耗中位 119.1 W / 峰值 169.3 W；温度峰值 48.1 °C；负载下 P2（核心 1935–1995、显存 6801 MHz）。启动 load 27.8 s、3488 / 10496 专家常驻（pool 3952 MiB，effective reserve 720 MiB）；`VRAM pressure guard` 0 次，host RAM trim 9,903 次，host pressure 0，WDDM 0；唯一 WARN 是 `--vram-physical`。
- 对照结论：总墙钟 111.0 分钟已接近原 README 的 112.6 分钟，但输出只有 389,883 tokens（原 519,163，约 75%），原因是：天穹题面为候选近似文本；没有浏览器 MCP / 视觉 / todo 工具，任务 #2 靠模型自行安装 `puppeteer-core` 部分补回截图自检；第二步在 456K 被显存上限中断，未能像原 README 那样在 504K 触发压缩并继续跑完。缓存复用（99.81%）与 MTP（71.2%）正常，但 400–500K 区间的加权 decode 降到 63.6 tok/s，原 README 在压缩后回到 108.5。

---

## 踩过的坑

### 1. RTX 3060 Ti 推理时会降到 P3（最大坑）

- 默认状态生成时长期停在 P3、核心 780 MHz、显存 5001 MHz、约 66 W（上限 200 W），并不是 P0。
- 最小化任务管理器不会唤醒它（实测仍为 P3、780/5001，900 token 18.93 s vs 基线 18.13 s）。
- 需要用管理员终端锁频：`nvidia-smi -lgc 1980`、`nvidia-smi -lmc 7001`。先运行
  `nvidia-smi -q -d SUPPORTED_CLOCKS` 确认本卡最高档位（本机为 2100 / 7001）；`-lmc` 需要 RTX 30 系及以上。
  普通权限会报 `The current user does not have permission to change clocks`。
- 锁频后负载下实际显示 P2、约 1950-1965 / 6801 MHz，仍比 P3 的 780/5001 高很多。
- **用完务必恢复**：`nvidia-smi -rgc`、`nvidia-smi -rmc`，或重启电脑。锁频空载功耗从约 22 W 升到约 63 W，
  生成峰值约 151 W，建议只在跑模型时锁。
- 视频/社区里的 Force P2 State（NVIDIA Profile Inspector）主要针对 P2，且需要第三方工具、管理员和重启；
  本机在 P3，直接用 `nvidia-smi` 锁频即可。

### 2. 不要让 `--expert-profile` 直接指向仓库里的内置 profile

- 引擎退出时会 `save_profile()` 把使用计数写回 `--expert-profile` 指定的文件（除非设置
  `STRATA_POLY_PROFILE_RO=1`）。
- 直接指向 `terminal/data/profiles/qwen4exp-40x256.prof` 会把它从 10,295 行/总计数 1.9M 写成
  10,475 行/951M，导致工作区变脏，热点分布也会被自己的测试带偏。
- 请复制一份 profile 到仓库外，或设置 `STRATA_POLY_PROFILE_RO=1` 只读使用。

### 3. MSVC 编译 `LNK2019`：`poly_silu_span_avx2` 无法解析

- 声明（`cpu_experts.cpp`）没有 `STRATA_RESTRICT`，定义（`dot_avx2.cpp`）带了 `__restrict`，
  MSVC 对指针修饰的名字修饰不一致导致链接失败。
- 去掉定义上的 `STRATA_RESTRICT` 即可，逻辑不变。

### 4. VS 2026 的 CMake/Ninja 选择

- 系统 `C:\Program Files\CMake` 是 4.0.1，不认 VS 18（2026）；需要使用 VS 自带的 `4.3.1-msvc1` CMake
  和 Ninja 1.13.2，并先运行 `vcvars64.bat`。
- Git Bash 里没有 `ninja`，需使用完整路径，或在 x64 Native Tools 命令提示符里执行。
- CUDA 架构写 `86-real`（RTX 3060 Ti 是 sm_86），不要照抄原版说明的 `120-real`（sm_120 是 RTX 50 系）。

### 5. 这些参数/组合别照抄或别再开

- `--window 16` 非法：合法范围是 1–8（或 0 使用模型自带设置）。
- `--threads 8` 比 6 慢（本机 6 核 12 线程，prefill 约 -12%）；`--prompt-batch 4096` 比 1024 慢；
  `STRATA_POLY_READ_MIB=512/1024` 比 256 慢；`--ram-experts-mib 8000` 比 7600 慢。
- `STRATA_POLY_STAGE_RING=0` 要和 `STRATA_POLY_STREAM_STAGE=1` 成对使用。
- 实测有害或无效：`--draft-screen`、`STRATA_B6_MMVQ_ROWS=0`、`STRATA_POLY_WIDE_MMA=0`、
  `STRATA_POLY_STOCHASTIC_MTP=0`、`STRATA_POLY_MTP_CUMULATIVE=0`、`STRATA_POLY_OMNI_TREE=0`、
  `STRATA_QSA_V3=0/2`、`STRATA_DCUT=1`、`STRATA_POLY_HC_NATIVE=0`、`--lookup 6`、`--swap-adaptive`、
  `STRATA_POLY_THIN_PREFILL=1`、`STRATA_PREFILL_CPU_SHARE=0`、`STRATA_PLE_THREADS=12`、
  `--vram-reserve-mib 512`（不增加专家数）、`--dense-requant q4_0+head`、`--snap-dtype fp16`（未复现收益）。
- `--cache-bias 0.5 --cache-bias-from-rank 2` 是有损/改路由的提速项；追求稳定输出请只用无损内核栈。
- `--tail-skip 4 --tail-renorm` 单独看快，但与 cache-bias 叠加深测无额外收益且质量风险更高，推荐配置未启用。

### 6. 16 GB 内存的锁页余量

- `STRATA_POLY_PIN_HEADROOM_MIB` 默认 3072 MiB；部分 128K 配置设 512 MiB 可以锁更多专家到内存，
  但和 Qoder/IDE 同时跑时容易触发内存压力/裁剪。推荐配置未覆盖该值，保持默认，按实际可用内存谨慎调整。
- 显存预留 `--vram-reserve-mib 640` 是实测平衡点；若同时开占用显存的 IDE/桌面程序，建议提高到 1024 并重测。

### 7. 其它

- 先在桌面空闲时测速；后台应用、显存/温度、驱动状态都会影响结果，尽量用 3-4 个基线锚点或重复取中位数。
- 编译产物 `strata-poly.exe` 与 CUDA 架构/驱动相关，且依赖 `cublas64_13.dll`；不要提交到仓库或跨机直接使用。

---

## 许可与致谢

本仓库遵循上游的混合许可：

- **Apache License 2.0**（[LICENSE-APACHE](LICENSE-APACHE)）：`qwen4-sm89.patch` 来自
  [appergb/Qwen4-8G-Turbo](https://github.com/appergb/Qwen4-8G-Turbo)，并已合入 `engine/`。
- **MIT**（[LICENSE](LICENSE)）：PolyStrata 基础代码、Basalt v0.9.0 搬来的模块，以及 Halcyon 自身的补丁与文档。
- 本 fork 新增的 Windows 构建修复、配置模板与文档同样按 MIT 分发。

详细来源、修改说明与版权信息见 [NOTICE](NOTICE)、[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 和
[PATCHES.md](PATCHES.md)。模型权重不在本仓库内，按各自作者的许可分发。
