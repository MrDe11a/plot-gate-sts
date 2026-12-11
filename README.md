# plot-gate-sts

把 Nanonis 点谱序列或栅压–偏压矩阵绘制成论文用 STS 伪色图、瀑布图和切线。比较两个位置时，可用另一套 dI/dV 空间网格中选出的像素谱设置相对显示色阶（`contrast`），或用同测点、同栅压的独立单谱标定到共同测量条件的电导（`anchored`）。默认字体为 Arial，伪色图用 `RdYlBu_r`。每次绘图都保存可核查的 JSON 记录。

An Agent Skill and Python CLI for gate-dependent scanning tunneling spectroscopy. Use external pixel spectra to set a shared relative intensity scale, even when peak positions and shapes differ. For matched site and gate measurements, use the separate calibration workflow and check the result on held-out biases.

![合成数据示例：A、B 两个位置使用公共电导色条，右侧为独立单谱与标定后图中切线的对照。](examples/paired-spectra.png)

## 在 Agent 中使用

克隆这个仓库，在仓库目录启动 Codex，它会从 [项目技能目录](.agents/skills/plot-gate-sts/SKILL.md) 读取技能。其他支持 Agent Skills 的工具可以把整个 `plot-gate-sts` 文件夹复制到该工具的技能目录。使用能够执行 Python 并访问输入数据的环境。主脚本和用于读谱、标定的模块都随技能提供。

~~~bash
git clone https://github.com/MrDe11a/plot-gate-sts.git
cd plot-gate-sts
python -m pip install -r .agents/skills/plot-gate-sts/requirements.txt
~~~

使用 Python 3.10 或更高版本。开启高斯平滑时另装 `scipy`。要严格使用 Arial，在渲染机上安装该字体并传入 `--strict-font`。默认允许字体回退并记录实际字体。

可以直接对 Agent 说：

> 用 $plot-gate-sts 比较 A 和 B 的栅压图。两个位置各有一条在相同条件下采的 0 V 栅压单谱。用两侧背景标定，把目标峰留作独立检验。输出共用色条的双图、同栅压单谱叠图和 B/A 峰高比，注明实际使用的偏压区间。

在其他项目使用 Codex 时，将本仓库的 `.agents/skills/plot-gate-sts/` 复制到目标项目同名目录，或安装到个人 `~/.agents/skills/plot-gate-sts/`。在执行绘图命令的 Python 环境中安装该目录里的依赖。

## 用合成数据验证

从仓库根目录运行：

~~~bash
python examples/paired_spectra.py
~~~

脚本在 `sts-demo/` 生成两张合成栅压图、两个独立单谱文件和各自的 JSON 配置，然后调用随附的绘图程序。A、B 原始图的峰值分别是 4 和 12 nS，同条件单谱的峰值分别是 2 和 3 nS。用峰外区间拟合后，脚本会检查标定系数是否为 0.50 和 0.25，并核验留出的峰区中两图与两条参考单谱的 B/A 是否均为 1.50。主图、残差图和绘图记录保存在 `sts-demo/figures/`。

## 用另一张空间谱图调整显示色阶

> 用 $plot-gate-sts 把另一次 dI/dV map 的三个像素作为参考。第一个代表 A，后两个代表 B。把两个栅压图里占据侧的峰按这组参考的峰高调色阶。各图保留原来的峰位和线宽，共用相对强度色条。

在仓库根目录运行下面的示例。空间网格采于 50 V，两张栅压图使用各自的 0 V 行。网格谱和栅压图的偏压范围没有交集，网格谱还有一个额外的峰。A、B 的目标图峰高为 6、3 nS；外部参考像素的峰高为 2 nS 和 3.8、4.2 nS。使用代表 B 的两个像素后，画出的代表峰 B/A 为 2.00。这个比例由显示设置给定。

~~~bash
python examples/external_grid.py
~~~

输入支持单个 Nanonis `.dat`、单谱 NPZ，以及形状为 `(y,x,bias)` 的光谱网格 NPZ。像素坐标为零起算的 `pixel_yx: [y,x]`。配置、归一化和背景窗口见 [外部参考调色阶](.agents/skills/plot-gate-sts/references/external-contrast.md)。

## 处理实验数据

单图可以直接运行，例如以下命令会同时输出最接近零偏压处的栅压切线：

~~~bash
python .agents/skills/plot-gate-sts/scripts/plot_gate_sts.py map.npz --cut-mv 0 --output figures
~~~

NPZ 的 `bias_v` 和 `gate_v` 为一维坐标，`didv_s` 为形状 `(n_gate, n_bias)` 的电导矩阵，单位 S。Nanonis 文件夹可在 JSON 中指定偏压列、测量通道以及栅压来源。对以 A 记录的锁相 X，给出增益、相位和结上调制约定后才能换算电导。

双图单谱标定示例：

~~~bash
python .agents/skills/plot-gate-sts/scripts/plot_gate_sts.py map-A.npz map-B.npz \
  --settings-a settings-A.json --settings-b settings-B.json \
  --quantity anchored --output paired-figures
~~~

对每个位置，用独立参考谱拟合一个正乘数，应用到该位置整张图，然后共享色阶。此时颜色可直接比较**参考测量条件下的电导**。把跨位置峰高比解释成本征 LDOS 比，还需要对两处的隧穿矩阵元、稳针和能量分辨率有独立约束。只有一个参考栅压时，其他栅压行沿用同一系数；补测其他栅压的参考单谱可以检验这个假设。

- [输入格式与完整命令示例](.agents/skills/plot-gate-sts/references/inputs.md)
- [绘图量与色阶的选择](.agents/skills/plot-gate-sts/references/comparison.md)
- [独立单谱标定、残差和峰高比](.agents/skills/plot-gate-sts/references/paired-spectra.md)

## 许可证与科研引用 / License and citation

本项目原创软件及随附文档采用 [MIT 许可证](LICENSE)，另有说明的内容除外。第三方组件遵循各自的许可证，详见 [第三方声明](THIRD_PARTY_NOTICES.md)。如在科研工作中使用本软件，欢迎依据 [CITATION.cff](CITATION.cff) 引用，并记录实际使用的版本或 Git commit、处理参数与标定模式。科研引用是学术建议，不是 MIT 许可证的附加条件。

软件按现状提供，不作担保。显示色阶调整不等于物理标定；使用者应核查输入元数据、测量条件、数值结果及图像的科学解释。用户提供的实验数据不属于本软件许可的范围。

The original software and accompanying project documentation are available under the [MIT License](LICENSE), except where otherwise noted. Third-party components remain subject to their own licenses; see [Third-party notices](THIRD_PARTY_NOTICES.md).

If you use plot-gate-sts in scientific research, please cite the software using [CITATION.cff](CITATION.cff) and report the version or commit, processing parameters, and calibration mode used. This request for scholarly citation is not an additional condition of the MIT License.

The software is provided without warranty. Display contrast adjustment does not constitute physical calibration. Users are responsible for verifying input metadata, measurement conditions, numerical results, and the scientific interpretation of figures. User-provided experimental data are not covered by this software license.
