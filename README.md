# Basalt 双 A100 部署指南

在 Linux 上用两张 A100 80 GB PCIe 运行 **DeepSeek V4.1 Flash 1214 · STQ 3.250 bpw**。这里提供固定版本的 SM80 源码补丁、编译和启动脚本、可选的 NVMe 缓存工具，以及 P2P 测试程序。

> **下载约 402 GB 的模型前，请先核对[测试机硬件与复现条件](#测试机硬件与复现条件)。** 本次测试使用 128 GiB 四通道内存、两张各自运行在 PCIe 4.0 ×16 的 A100 80GB，双向 P2P 读写通过。仅凭两张显卡的型号无法判断能否复现。

参考部署在默认深入思考下完成 8 次编程回答，**整段解码 80.17 t/s**，单次 74.15–88.70 t/s，隐藏测试通过 8/8。整段包含思考和正文，排除预填充。单独统计可见正文约 127.71 t/s。34,530 词元的首次预填充在专家预取对照中从 22.31 秒缩短至 18.42 秒。[测试方法、选型依据与验证范围](BENCHMARKS.md)

| 项目 | 默认配置 |
| --- | --- |
| 显卡 | GPU 0 和 1 按层切分，实测各 20 层 |
| 模型精度 | STQ 3.250 bpw，FP8 KV |
| 上下文 | 1,048,576 词元，单并发 |
| 采样 | temperature 1.0，top_p 1.0，reasoning effort 为 max |
| DSpark | GPU 1，128 个草稿专家，`--spec 8`，窗口自适应。内置 DSpark 单块最多提议 5 个词元，另有后缀复用 |
| 投影 | 默认启用。使用 `PROJECTION=0` 可关闭 |
| 服务 | 只绑定 127.0.0.1，默认端口 8080，模型 ID 为 `deepseek-1214-stq` |

## 测试机硬件与复现条件

下表记录实际测试环境。尚未测出最低内存或最低 PCIe 带宽。

| 项目 | 测试机配置 |
| --- | --- |
| CPU 与主板 | AMD Ryzen Threadripper 3970X，32 核 64 线程，SMT 开启，ASRock TRX40 Taichi |
| 主存 | 8 × 16 GiB DDR4，四通道，每通道 2 条，实际 2400 MT/s。Linux 可见约 125.7 GiB，未启用 swap |
| 显卡 | 2 × NVIDIA A100 80GB PCIe，每卡 81,920 MiB，ECC 开启，MIG 关闭，每卡功耗上限 300 W |
| PCIe 与 NUMA | 两卡同时为 Gen4 ×16（16 GT/s），同属 NUMA 0，整机 1 个 NUMA 节点。卡间拓扑为 `NODE`，经同一节点内的 PCIe 主桥互连，未使用 NVLink |
| P2P | 两个方向的读、写均为 `OK`。32 MiB 传输单向约 25 GB/s，双向并发合计约 49.9 GB/s |
| 存储 | SATA 机械盘保留完整模型包。两块 PCIe 3.0 ×4 NVMe 使用 ext4，A 盘放 Engram 和部分权重，B 盘放其余缓存，实际空间见第 4 节 |
| 软件 | Ubuntu 22.04，Linux 6.8.0-138-generic，NVIDIA 驱动 610.57.04，CUDA 13.0.88，GCC 13.4，CMake 3.31.6，Python 3.12 |

**先看可用内存。** 测试机加载前引擎报告约 118 GiB 可用，加载后有 83.6 GiB 权重放在主存，运行中的引擎进程常驻内存约 99.4 GiB。96 GiB 或更少的主存放不下这次观测到的进程驻留量。建议用 128 GiB 或更多，启动前尽量接近上述可用量。容器或虚拟机还要核对实际内存限额。两卡显存、主存和 SSD 容量需要分别核对。

**再查两卡的实际链路。** 两张卡装好后，在 GPU 有负载时查看当前代际和宽度。空闲时链路可能降速。若只有 ×8、跨 NUMA 节点，或任一方向的 P2P 读写未显示 `OK`，请先按第 5 节验证链路。内存通道数、频率和磁盘缓存布局也会影响性能。

在 Linux 上运行以下只读命令。查看空闲显存和主存时，请先确认没有其他大模型占用资源。

```bash
LC_ALL=C lscpu | grep -E 'Model name|Thread\(s\)|Core\(s\)|Socket\(s\)|NUMA node\(s\)'
awk '/^(MemTotal|MemAvailable|SwapTotal):/{printf "%-16s %7.1f GiB\n",$1,$2/1048576}' /proc/meminfo
nvidia-smi --query-gpu=index,name,memory.total,memory.free,pcie.link.gen.current,pcie.link.width.current --format=csv
nvidia-smi topo -m
nvidia-smi topo -p2p r
nvidia-smi topo -p2p w
```

有管理员权限时，还可检查固件报告的每条内存容量、通道位置与配置速率。通道名称由主板固件提供。

```bash
LC_ALL=C sudo dmidecode -t 17 | grep -E '^[[:space:]]+(Size|Bank Locator|Configured Memory Speed):' | sort | uniq -c
```

## 1. 准备环境

系统需要支持 SM80 的 NVIDIA 驱动、CUDA 开发工具链、C++ 编译器、CMake、Ninja、Git、curl、GNU tar、flock、Python 3.12 和 uv。通过 `nvidia-smi` 和 `nvcc --version` 分别检查驱动和编译器。

模型约 402 GB。首跑可以只保留完整模型包，之后再选择是否将 Engram 和其余权重缓存放到 SSD。仓库只包含代码和文档，模型、投影参数须自行取得并遵守各自的许可条件。

```bash
git clone https://github.com/8gkgcom/basalt-dual-a100.git
cd basalt-dual-a100
sha256sum -c SHA256SUMS
export BASALT_WORK="$HOME/.local/share/basalt-dual-a100"
JOBS=8 bash build.sh
```

脚本核对固定提交压缩包的 SHA-256，依次检查并应用 [SM80 基础补丁](basalt-sm80.patch) 和 [STQ 性能补丁](stq-sm80.patch)，再按上游锁文件配置 Python 环境。只编译 DeepSeek 4.1 目标。可执行文件位于 `$BASALT_WORK/basalt/bin/basalt`。

**从旧版升级时请先换一个空的工作目录**，例如 `export BASALT_WORK="$HOME/.local/share/basalt-dual-a100-stq"`，再执行 `JOBS=8 bash build.sh`。把 `MODEL` 和 `EDIT_FILE` 指向已有文件即可。使用外部缓存时，请在启动前按第 4 节用原 SSD 路径再次执行 `cache.py`，为新安装校验并登记缓存。同一版构建中断且已有源码清单时，可用 `bash build.sh --resume` 复核并继续。切回原目录可使用旧版。

### 新增的推理优化

- **长输入预填充**。在双卡可用时，提前把主存中的部分专家异步传到两张卡，让传输与 Attention 计算重叠。每卡预取区上限 1,792 MiB，实际分配受空闲显存和保留量限制。小于 512 行的批次跳过预取。
- **STQ 专家解码**。按专家组数和每组最大行数选择两种 SM80 内核。只对支持的形状与量化布局启用，其他情况沿用原分组实现。
- **MXFP8 转换**。在 SM80 矩阵向量计算中批量转换 E4M3 数据，减少解码时的格式转换开销。模型包和 KV 精度不变。

编译后自动使用这些路径。CPU 与 PCIe 专家调度、DSpark 自适应窗口和采样参数沿用参考配置。

网络受限时，可将 `BASALT_ARCHIVE` 指向同一提交的 codeload 压缩包，将 `BASALT_WHEELS` 指向预先核验的 Python 3.12 wheel 目录。离线模式要求本机已有 Python 3.12，依赖版本来自上游 pyproject.toml。

## 2. 准备模型和可选投影

从 [STQ 3.250 bpw 模型仓库](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt) 取得下方文件。已下载可跳过 wget，修改 MODEL 后核对哈希。其他量化或不同修订版不能沿用本仓库的分段偏移。

```bash
mkdir -p "$HOME/models"
name=DeepSeek-V4.1-Flash-1214-STQ-3.250bpw.basalt
export MODEL="$HOME/models/$name"
wget -c -O "$MODEL" "https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt/resolve/main/$name"
echo "a4d62f7811690372c55cef18b524b68af78152bb74c4d13abf5f9eea0667ec8f  $MODEL" | sha256sum -c -
```

确认校验通过后再启动。参考配置使用 [Aesoteric 为 1214 提供的投影参数](https://huggingface.co/aesoteric/DeepSeek-V4.1-Flash-1214-Uncensored-STQ-2.7bpw-Basalt/blob/880c97782b10728a34d5b638e120885bc9870b7f/abliteration-edit.npz)。这份参数来自同代的 2.7 bpw 仓库，参考实测把它加载到 3.250 bpw 包。投影会改变输出行为，原包保持原样。只需下载 NPZ，无需下载第二份模型。

```bash
export EDIT_FILE="$BASALT_WORK/abliteration-edit.npz"
curl -fL --retry 3 -o "$EDIT_FILE" \
  'https://huggingface.co/aesoteric/DeepSeek-V4.1-Flash-1214-Uncensored-STQ-2.7bpw-Basalt/resolve/880c97782b10728a34d5b638e120885bc9870b7f/abliteration-edit.npz'
echo "e87d7e146be0a6ef1d380fdc4f2e86f3f0599d5d4113c7ae8de460234b549346  $EDIT_FILE" | sha256sum -c -
```

如需原模型行为，跳过 NPZ 下载并执行 `export PROJECTION=0`。启动脚本会检查模型大小和已启用的投影文件哈希。完整模型 SHA-256 由上面的命令或首次建立缓存时校验。

## 3. 检查和启动

在同一个终端执行。更换终端后需要重新设置相关环境变量。先用 `check` 检查文件和参数，再用 `plan` 计算显存规划。建议两卡空闲时运行规划。

```bash
bash run.sh check
bash run.sh plan
```

**读完规划结果再启动。** 命令正常退出时也要查看 JSON 中的 `memory.verdict`。若为 `no`，先看 `memory.why`，检查其他进程和两张卡的剩余显存。若 `memory` 为空，检查 `memory_reason` 和 `error`。若为 `ram`，说明部分专家在启动时或上下文增长后需要放到主存，这在本配置下是预期情况。还要看 `memory.host.total` 和 `memory.host.available`（单位为字节），给系统及运行开销留余量。`fits` 表示规划中所有专家可留在显卡上。规划结果无法替代长上下文生成测试。

确认资源足够后，在同一终端启动服务。

```bash
bash run.sh serve
```

从另一个终端检查本机 API。

```bash
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-1214-stq","messages":[{"role":"user","content":"用 Python 实现二分查找"}],"max_tokens":1024}'
```

可通过 `PORT` 调整端口，通过 `CONTEXT` 调整上下文，例如 `CONTEXT=524288 bash run.sh serve`。需要鉴权时，令 `API_KEY_FILE` 指向仓库外的本机密钥文件，客户端按上游要求发送授权头。示例按本机访问编写。

## 4. 可选的 Engram 和双盘缓存

请先停掉使用该模型的进程，确认挂载点和剩余空间。下面两个目录需要由使用者在对应的盘上事先准备好，路径不要包含空白字符。第一种方式只复制 Engram，第二种方式再将其余权重分布到两盘。

```bash
python3 -B test_cache.py
# 将两个示例值改为实际的 SSD 目录
SSD_A=/mnt/ssd-a/basalt-cache
SSD_B=/mnt/ssd-b/basalt-cache

# 选项一，只有 Engram
python3 cache.py "$MODEL" "$SSD_A"

# 选项二，Engram 加双盘权重缓存
python3 cache.py "$MODEL" "$SSD_A" "$SSD_B"
```

- Engram 约 150.2 GiB。双盘模式按 75 GiB 条带编排，A 盘还需约 149.2 GiB，B 盘还需约 75 GiB。A 盘实际合计约 299.4 GiB。建议在支持稀疏文件的文件系统上分别预留 305 GiB 和 80 GiB。若不支持稀疏文件，A 盘可能需要约 375 GiB，请额外留出余量。
- 脚本会顺序读取完整原包、核对 SHA-256、回读缓存。校验成功才在模型旁建立 `.engram` 符号链接和本地缓存记录。模型所在目录需要可写。重复运行会复核已有文件，遇到不匹配的文件将停止。
- 模型、缓存或磁盘挂载发生变化时，请先核对文件并重新运行对应的缓存命令。脚本为每份安装维护一套缓存映射。原模型包始终需要保留。

## 5. 验证 P2P 和推理内核

在模型停止且两张卡可用时运行。测试程序只使用当前进程的 CUDA 上下文。确认 GPU 0 和 1 是目标卡。

```bash
nvidia-smi topo -m
nvidia-smi topo -p2p r
nvidia-smi topo -p2p w
nvcc -O2 -std=c++17 -arch=sm_80 p2p.cu -o "$BASALT_WORK/p2p"
"$BASALT_WORK/p2p"
```

程序先检查两个方向的 DMA 与跨卡内核读写，再测试 64 KiB、512 KiB 和 32 MiB 三种传输。若校验失败，请先查清 PCIe 拓扑与驱动状态。可选的引擎回归检查如下。

```bash
cmake --build "$BASALT_WORK/build" --parallel 8 --target \
  ds41_dspark_parity ds41_dspark_cand_parity ds41_attn_mqa_parity \
  ds41_attn_out_parity ds41_attn_index_parity ds41_q_path_parity \
  ds41_proj_edit_test ds41_proj_edit_parity ds41_peer_parity ds41_prefill_attn_parity
ctest --test-dir "$BASALT_WORK/build" -R '^ds41_(dspark(_cand)?|attn_(mqa|out|index)|q_path|proj_edit|peer|prefill_attn)_parity$|^ds41_proj_edit_test$' --output-on-failure
```

### 单卡核对 STQ 专家输出

在仓库根目录执行。该测试使用合成输入和权重，无需加载模型。使用与构建引擎相同的 CUDA 和宿主编译器，示例选择第一张可用 A100。

```bash
nvcc -ccbin="${CXX:-g++}" -std=c++20 -O3 -arch=sm_80 -DBASALT_CUDA_CC=80 \
  -I"$BASALT_WORK/basalt/include" test_stq.cu "$BASALT_WORK/build/libkernels.a" \
  -o "$BASALT_WORK/test_stq"
CUDA_VISIBLE_DEVICES=0 "$BASALT_WORK/test_stq"
```

[测试程序](test_stq.cu) 将两种优化内核分别与原分组内核逐位比对，并检查输出均为有限数。成功时显示 `STQ parity OK: 112 shapes, two variants, bitwise identical`。此项检查仅覆盖 STQ 专家计算。

## 来源和改动范围

基于 [Aesoteric Basalt 固定提交](https://github.com/aesoteric-labs/basalt/tree/9a30b30f1e92aab65a26e5ed4dce06ebca285dc2)，在其 [多架构支持](https://github.com/aesoteric-labs/basalt/pull/11) 和 [运行时投影](https://github.com/aesoteric-labs/basalt/pull/12) 基础上，增加 SM80 主卡构建、预填充转换、外置 Engram、可选双盘缓存和专家调入策略。

选取上游 [DSpark 分组与 Markov 融合](https://github.com/jesdga95/basalt/pull/3024)、[Attention 合并量化和查询优化](https://github.com/jesdga95/basalt/pull/3065)、[长工具历史渲染](https://github.com/jesdga95/basalt/pull/3988) 和 [中断前缀恢复保护](https://github.com/jesdga95/basalt/pull/5108)。保留原有候选词快速路径，融合 Markov 只用于没有候选词的路径。此组合面向双 A100 单并发，未全量升级到 0.12。

上游 Basalt 的 MIT 许可见 [LICENSE.basalt](LICENSE.basalt)。获取完整源码后请一并参阅上游的 THIRD_PARTY_LICENSES。模型与投影文件由各自提供方发布。

