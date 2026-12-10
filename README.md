# CUDA if/else 与 OptiX SER 微基准

每项任务从输入字的最高位得到布尔条件，以其余 31 位为初值，在 A 或 B 分支内执行指定轮数的无符号整数递推，最后按原始下标写回一个 32 位结果。三条路径共用 workload.h 中的谓词和计算。CUDA 每个线程处理一项任务，OptiX 每个 launch index 处理一项任务。两个 raygen 入口由同一个模板实例化，SER 版在分支前执行一次 optixReorder(use_a, 1)。管线 maxTraceDepth 为 0，没有几何体、BVH、射线和 hit/miss 程序。硬件 SER 能力通过 OptiX 在启动时查询。

## 构建与运行

在装有兼容驱动、CUDA Toolkit、OptiX 8.x 或 9.x 头文件的 Linux RTX 机器上运行。以下示例以 Ada RTX 和 CUDA 12.x 为例，OPTIX 指向含 include/optix.h 的目录。其他架构请指定目标 GPU 的 SM 数字和支持它的 CUDA Toolkit。使用 CUDA_VISIBLE_DEVICES 选择设备，程序使用可见设备 0。

```sh
make OPTIX=/path/to/OptiX ARCH=89
./ifelse_bench raygen.ptx 1048576 64 alternating 15
```

命令参数依次是 PTX 路径、任务数、分支循环轮数、输入排列、计时轮数。任务数为 64 的正倍数，计时轮数为至少 3 的奇数。更换架构或 SDK 前先执行 make clean。

## 扫描分支长度与输入排列

```sh
set -eu
for layout in grouped alternating shuffled; do
  for rounds in 0 4 16 64 256 512; do
    ./ifelse_bench raygen.ptx 1048576 "$rounds" "$layout" 15
  done
done > measurements.tmp
awk 'NR == 1 || $0 !~ /^n,/' measurements.tmp > measurements.csv
```

| 排列 | 输入中 A/B 的位置 | 用途 |
|---|---|---|
| grouped | 前一半 A，后一半 B | 天然一致的 CUDA warp，估计重排在低分歧输入上的代价 |
| alternating | A、B 严格交替 | 每个完整 CUDA warp 恰有 16 A 与 16 B |
| shuffled | 固定种子打散全部记录 | 相同全局比例，局部混合程度随位置变化 |

三种排列使用相同的一批记录，每条记录携带分支标签和计算初值。整个比较都保持相同的 A/B 数量、两条分支的总工作量以及连续输入的字节数。grouped 和 alternating 描述逻辑下标的分布。OptiX 的物理分组由驱动决定。

## 如何读数

| 列 | 含义 |
|---|---|
| cuda_ms | 直接 CUDA if/else |
| raygen_plain_ms | OptiX raygen 的同一段 if/else |
| raygen_ser_ms | raygen 在分支前调用 1-bit SER |
| plain_over_ser | raygen_plain_ms / raygen_ser_ms，大于 1 表示加入 SER 的版本更快 |
| cuda_over_ser | cuda_ms / raygen_ser_ms，大于 1 表示该实现也超过了 CUDA 基线 |

数据传输、CPU 校验、OptiX 编译和预热均在计时区间外。每条路径分别覆盖预填为期望结果按位取反的输出缓冲区，在计时前逐元素与 CPU 整数参考结果比对。每个计时样本在同一 stream 用 CUDA events 包围 8 次启动，除以 8 得到每次启动的时间。三条路径轮换测量顺序，报告每次启动时间的中位数。数据在各次启动之间复用，测量反映这种缓存状态和提交方式下的耗时。计时包含分支判断、计算、结果写回和重排产生的代价，短任务也可能受提交间隙影响。同一台卡上重复完整扫描，可检验接近 1 的比值能否稳定复现。

先看交错输入下随着 rounds 增大，两种比值是否先后跨过 1，再用 grouped 和 shuffled 验证对分歧程度的依赖。rounds=0 是最低有效工作量对照。对于分支很短或耗时接近的组，可用 Nsight Compute 复查 SASS 中的实际分支、分支体内每条 warp 指令的平均活跃线程数以及全局 store 的内存事务。编译器可能对短分支做谓词化，重排后按原下标写回也可能影响访存合并。单凭耗时可以判断此实现的得失，归因到活跃 lane 变化需要指令或计数器证据。

## API 文档

- NVIDIA OptiX Programming Guide，第 8 章 Shader execution reordering。<https://raytracing-docs.nvidia.com/optix8/guide/optix_guide.241022.LTR.pdf>
- NVIDIA OptiX 公共设备头文件，含 optixReorder 和默认 nop hit object 的说明。<https://github.com/NVIDIA/optix-dev/blob/main/include/optix_device.h>
