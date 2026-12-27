# Halcyon — Windows / RTX 3060 Ti 8G 实测分支

本仓库是 [Halcyon](https://github.com/Skyrayss/halcyon) 的 fork，针对
**Windows + RTX 3060 Ti 8 GB + 16 GB 内存 + Qwen4-35B-A3B GSQ-RCO IQ3_XXS** 做了构建修复、参数实测与整理。

- 上游 Halcyon 的原始说明见 [HALCYON.md](HALCYON.md)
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
