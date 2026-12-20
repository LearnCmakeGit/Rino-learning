# Day14 实验总结与课程收尾｜2026-12-19

> **课程状态：基础课程教学与核心综合实践已结束（coursework closed）；严格的独立工程验收仍有未完成项。** 本文件记录已观察到的结果，不替代尚未运行的验证。
>
> **后续小课程：Neural Operator Foundations（神经算子基础）**。另开对话开展，不把本次任务直接等同于 RINO 研究实验。

## 1. 任务与模型

学习目标：使用自己实现的 Encoder → Latent → Coordinate-query Decoder，从 16 个固定传感器的函数值预测任意指定查询坐标上的函数值（函数族重建，而非已验证的 PDE 解算子）。

函数族：

```python
u(x) = sin(2*pi*f*x + phase) + 3*x*x
f ~ Uniform[0.5, 3.0]
phase ~ Uniform[0, 1)  # radians
x in [0, 1]
```

- 训练：512 个函数、每个函数 24 个随机查询点、batch size 32、800 epochs、Adam lr=0.001、seed 0。
- Encoder: `[B,16] → [B,L]`，Decoder: `[B,L] + [B,Q,1] → [B,Q,1]`；hidden dimension 64，Tanh。
- Batch inference：由独立 seed 2026 重新采样 512 个函数，各 101 个随机查询点，共 **51,712** 个预测点。
- 由于 `torch.manual_seed(2026)` 放在测试数据生成**紧前面**、且三个测试都使用同一套 MakeData 参数，不同 latent 模型的测试样本和 query coordinates 可保持一致（以用户报告每次切换对应模型/权重为前提）。
- 已核查 GitHub `infer_batch_prac.py`：`eval()`、`no_grad()`、预测/真值形状断言、MSE/RMSE/最大绝对误差公式均正确。

## 2. 训练与批量测试结果

以下结果来自学习者提交的运行日志；本次 GitHub 归档**没有在远程重新运行模型**，也没有核验每个 checkpoint 的二进制内容。

| Latent dimension | 参数量 | Train epoch-799 MSE | Test MSE | Test RMSE | Test max absolute error |
|---:|---:|---:|---:|---:|---:|
| 2 | 5,699 | 0.013190 | **0.0241** | **0.1553** | **1.9521** |
| 3 | 5,828 | 0.001704 | **0.0022** | **0.0465** | **0.5437** |
| 5 | 6,086 | 0.001142 | **0.0013** | **0.0355** | **0.2998** |

**注释**：日志中的 MSE 只显示四位小数，而 RMSE 由未四舍五入的 MSE 计算，因此 `sqrt(0.0013)` 与打印的 `0.0355` 可能略有差异，这是显示精度造成的，不属于公式错误。

- 在这个单次训练设置与固定测试集上，latent 2 → 3 的 MSE 约减少 90.9%，latent 3 → 5 再减少约 40.9%。
- Latent 2 → 5 参数量增加约 6.8%，测试 MSE 降低约 94.6%。
- 最大绝对误差是 51,712 个查询点的极值；与 RMSE 相比较大，提示仍值得研究 hardest sample，但仅凭极值无法证明系统性失效。
- Train MSE 为 epoch 内参数更新过程中的 batch loss 平均；Test MSE 是训练结束后固定权重的独立测试。因此两者之差**不是严格同一参数下的 generalization gap**。

## 3. 解释：内在维度 ≠ 最易优化的隐空间维度

- 函数族由 `(f, phase)` 两个自由参数控制；这对应二维的内在参数化。
- **两维表示理论上可以足够**，并不要求三维。此前 Day13 的圆周相位构造 `(f,cosφ,sinφ)` 是一种方便的三维嵌入，但二维环带嵌入也可能存在；Day14 的 phase 仅在 `[0,1)`，甚至不需要完整周期的拓扑讨论。
- 当前网络在固定预算下，L=5 的训练与批量测试误差均优于 L=3 和 L=2。这只能说明**实际表示与优化效率**，不能证明 L=5 是理论最小/最佳维度，也不能证明 L=2 存在非零逼近下界。
- 改变 latent width 还会影响初始化、参数量与优化路径；没有多随机种子实验或更长训练，因此结论只针对上述运行。
- 固定 16 个输入 sensor、任意数量输出查询点展示了 query flexibility，**没有验证 input-resolution invariance 或学习 PDE solution operator**。

## 4. 课程已完成的实证项目

- Python → NumPy → PyTorch 基础训练路径（Day01–Day13，详见 `COURSE_HANDOFF.md`）。
- 独立编写并调通 `nn.Module` 的 encode/decode/forward、broadcasting、`unsqueeze`、`expand`、`cat`。
- 使用 TensorDataset/DataLoader、autograd、MSE、Adam 完成 800 epoch 的训练。
- checkpoint `state_dict` 保存和 `load_state_dict` 加载；`eval()` / `no_grad()` 推理。
- 单函数 41 查询点、批量 101 查询点；固定随机种子并修复测试数据生成顺序，计算 MSE/RMSE/max error。
- 通过三个 latent 设置检验瓶颈宽度与实际预测精度的联系。

## 5. 未完成的严格验收项（保留，不虚报完成）

- [ ] **独立 validation set**：训练过程尚未实现专用 validation 路径，不能声称已经做了验证集监测或模型选择。
- [ ] **Reload equality**：尚未在同一个训练模型上明确执行保存前后预测的 `torch.allclose` 检查；仅验证能加载 checkpoint 并推理。
- [ ] **五组可读的点级数值**：尚未列出至少五对 `(x,pred,truth)`。
- [ ] **多随机种子/独立 final test**：三个模型已在 seed 2026 的同一测试集上比较，因它已用于比较模型表现，若要正式选最佳模型，应再使用新且从未参与选择的 final test set。

这几项作为下一课程中 evaluation/reproducibility 的延续练习即可；不阻止**按学习计划结束两周基础训练**。

## 6. 下一阶段：Neural Operator Foundations（独立短课程）

按课程交接计划，新对话继续以下主题，不直接进入 RINO 论文研究：

1. Function-to-Function Mapping / 函数到函数的映射：区分函数重建、监督算子学习与参数化映射。
2. Solution Operator / 解算子：使用一个简单、可独立校验的 PDE 生成输入与输出函数配对。
3. DeepONet：Branch/Trunk 网络、坐标查询与最小可运行实践。
4. FNO / Fourier Neural Operator：傅里叶变换、低频谱权重、频域操作及最小实践。
5. Resolution & Sampling：改变输入/输出采样和网格、对比误差、界定跨分辨率声明的证据边界。

**建议新对话开场：**

> 我准备开始 Neural Operator Foundations（神经算子基础）短课程。请先通过 GitHub 读取 `LearnCmakeGit/Rino-learning` 的 `COURSE_HANDOFF.md`、`day14/FINAL_EXPERIMENT_NOTES.md`、Day13/14 的实际练习代码。按短课程循序渐进，每节让我自己写一小段 PyTorch 实现，你负责核查数学、张量维度、训练/测试设计。不要直接推进 RINO 论文，也不要擅自覆盖我的 `*_prac.py`。
