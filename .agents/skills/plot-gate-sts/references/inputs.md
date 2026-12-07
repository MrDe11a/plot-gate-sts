# 输入、单位和常用命令

在 skill 目录运行下面的 Python 命令；数据文件和输出目录可使用绝对路径。需要 Python 3.10+、NumPy 和 Matplotlib 3.6+。沿坐标轴做 Gaussian 平滑时还需 SciPy。

## Nanonis 文件夹

先从文件头和 [DATA] 后第一行读取精确名称，确认每个文件对应哪个 gate。这是一个**示例**设置文件 panel-a.json；字段名和通道名按数据替换。

```json
{
  "gate_key": "Gate monitor (V)",
  "bias_column": "Bias calc (V)",
  "signal_column": "LI Demod 1 X (A)",
  "current_column": "Current (A)",
  "vset_key": "Bias>Bias (V)",
  "iset_key": "Z-Controller>Setpoint"
}
```

以上配置保留锁相电流单位。对这种输入选择 raw 可以立即作图。若要得到电导，先核实该通道的归一化、相位及结上交流电压。例如，**只有当** X 已是正确相位的一阶电流 RMS、结上调制为 0.5 mV RMS 且未除过调制幅度时，以下两项才适用于这组数据：

```json
{
  "gain_s_per_signal_unit": 2000,
  "calibration_note": "Phase-aligned first harmonic in A rms; junction modulation 0.0005 V rms. G = X / 0.0005 V."
}
```

将这两项加入同一设置对象。各条谱增益有差异时，gain_s_per_signal_unit 可填按**原采集顺序**排列的系数数组。输入按列标先换成 SI 再乘 gain，例如 pA 列先乘 10⁻¹²；若仪器直接提供 dI/dV (S) 或 dI/dV (nS)，选择该列即可。可用 acquisition 对象记录温度、磁场、调制幅度/频率、RMS 或峰值约定、针尖和稳针方式；这个对象进入输出记录，数值校准仍使用明确指定的系数。相同的调制数值并不保证两次采集用了相同的电子增益。

| 参数 | 含义 |
| --- | --- |
| gate_key | 逐文件读指定标头的栅压。每个文件夹选一段单调 gate 扫描。重复 gate 和正反扫分别处理。 |
| manifest | gate 标头不存在、采集顺序难以从文件名恢复时，用 CSV 给出 file,gate_v 两列，按采集顺序列出本段文件。CSV 路径相对于设置文件，CSV 内文件名相对于输入目录。 |
| gate_range_v | 只有均匀、完整、顺序已知时才用；例如数组 [-90,84] 配合 file_order 值 natural 和与实验记录相符的 expected_count。前述三种 gate 来源只选一种。 |
| bias_divider | 原始记录的偏压除以该因子得到结上直流偏压；标头 vset_key 也按该因子处理。若分压后数值已经写入，则用 1。调制电压单独核对。 |
| vset_v / iset_a | 可以直接给结上实际稳针偏压（V）和电流（A），标量或每条采集谱对应的数组；对应的标头选项可省略。不要把 sweep start/end 直接代作稳针偏压。 |
| glob / current_column | 用 glob 选同一组文件，例如 Bias*.dat。缺 DC 电流仍可绘制 raw 或 setpoint；current_column 设为 null 可明确略过该通道。 |
| reference_conductance_s / reference_note | reference 模式用每组独立测得的正参考电导（S，标量或按原采集顺序的逐谱数组），并记录参考位置、栅压、能窗和验证依据。参考态的本征权重须在两组间可比，且针高及矩阵元从参考到目标峰的变化有实验约束，才能进一步解释成相对 LDOS。 |
| signal_unit | 当列名缺少单位时用实验记录补齐。和列标冲突时须先核对原始文件。 |

文件内每条谱可逆向扫偏压，读取时连同电流和信号翻转。两列分别命名的正扫和回扫，用精确列名分别处理。同一表内如果偏压轴折返，先按采集分支切开。每个面板内部需共用一致的偏压网格；网格有差异时，优先分面板，或在共同实测范围内显式重采样并记录插值。保留实验中真实的不均匀采样。对于确认漏采的栅压段，分别出图或在整理的矩阵中加空值行，避免网格色块把漏采区域涂满。

## 已整理的 NPZ

提供一维 bias_v 和 gate_v，以及一个形状为 (gate 个数, bias 个数) 的二维矩阵。两根坐标轴的单位均为 V。二维矩阵用 didv_s 表示已标定为 S 的电导，或用 signal 加标量字符串 unit 表示原通道。DC 电流矩阵 current_a（A）和稳针参数 vset_v、iset_a 按需要加入。正向或反向的单调坐标均可。允许矩阵包含 NaN。最简例：

```python
np.savez("AtA.npz", bias_v=bias_V, gate_v=gate_V, didv_s=conductance_S,
         current_a=dc_current_A, vset_v=setpoint_bias_V, iset_a=setpoint_current_A)
```

若两个位置各有一条或多条在共同条件下补测的单谱，按 [同条件单谱标定](paired-spectra.md) 配置 anchored 模式。这里的 reference_conductance_s 只用于标量相除的 reference 模式。

## 外部参考输入

用另一套数据指定两图的相对显示色阶时，在 A、B 的设置中分别提供 `display_contrast.spectra`，绘图量选 `contrast`。可用独立的单谱或同一光谱网格中的不同像素。详细格式、默认选区和示例见 [外部参考调色阶](external-contrast.md)。

## 运行示例

以下命令中的窗口与阈值仅为示例。数据路径从当前目录解析。每次运行始终输出所选量的伪色图，瀑布图和切线按需添加。

```bash
python scripts/plot_gate_sts.py AtA --settings-a panel-a.json --output figure-a --waterfall --waterfall-step 3 --highlight 26 54 --cut-mv 0
python scripts/plot_gate_sts.py AtA.npz AtB.npz --label AtA --label AtB --quantity raw --scale shared --bias-range -30 30 --percentiles 0 99 --cut-gate-v 0 --output paired-raw
python scripts/plot_gate_sts.py AtA.npz AtB.npz --label AtA --label AtB --quantity setpoint --scale shared --limits 0 3 --output paired-setpoint
python scripts/plot_gate_sts.py AtA.npz AtB.npz --settings-a reference-a.json --settings-b reference-b.json --quantity reference --scale shared --cut-gate-v 0 --output paired-reference
python scripts/plot_gate_sts.py AtA.npz --quantity feenstra --current-floor-pa 2 --zero-guard-mv 0.5 --output current-ratio
```

- 使用两个 Nanonis 文件夹时分别传入 --settings-a 和 --settings-b。用同一组数据分别运行 raw 和 setpoint，可以直接核查归一化前后的强弱关系。
- --limits 使用**显示单位**。raw 电导用 nS，未经标定的以 A 计的输出显示为 pA，以 V 计的输出显示为 mV，归一化比值无量纲。未给 --limits 时，--percentiles 从选中并实际绘制的有限像素计算。默认全范围，图间共用色阶时只计算一次。只固定一端时用 --vmin 或 --vmax，例如 --vmin 0 --percentiles 0 99。
- --scale shared-signal 适用于有依据认定两次锁相读数可比且读出单位一致时。它共用原始 pA、mV 或 a.u. 色条。对 a.u. 特别核对仪器、增益、单位定义和通道设置。若调制不同，颜色仍只表示仪器读数；用作电导比较前须标定。
- --sigma-bias 和 --sigma-gate 以采样点计，默认皆为 0。沿非均匀轴平滑需要先明确物理宽度和重采样方案。--shift 是相邻瀑布谱线的偏移，单位等于所显示的原始信号单位。--cut-mv 和 --cut-gate-v 记录实际采用的最近采样点。
- feenstra 要求实际 DC 电流、覆盖零偏压的网格和正的 --current-floor-pa。阈值应来自本次测量的电流噪声。按每条谱的零偏采样或紧邻零的两点插值得到 I0；屏蔽零偏保护区及小电流差。没有实测依据时，使用 raw 或 setpoint 呈现零偏耗尽。
- PDF 内嵌字体，SVG 保留可编辑文本，色块和连续色带栅格化；默认 600 dpi。--formats 可选 pdf、svg、png。Arial 缺失时记录回退字体；--strict-font 要求指定字体实际可用。需要本机编辑 SVG 时给排版机提供对应字体。
- 查看输出目录的 *-plot.json，其中列出输入来源、绘图量、通道单位、显示窗口、上下限、各端超出色阶的比例、缺失值比例、平滑参数、切线实际坐标和渲染字体。按记录核对图注。
