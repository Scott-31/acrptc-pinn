# JSC 正常发表论文对照（别被 PINNs-WE 吓到）

上次看的 **PINNs-WE（激波/间断）** 和 **Cuomo 综述（62 页）** 都属于极端样本，不是 JSC 常态。

下面这些是 **Springer 正式发表** 的 *Journal of Scientific Computing* 论文，已下载到 `paper/references/jsc_typical/`。

---

## 推荐优先对照（3 篇）

### 1. 最像「普通方法+实验」——18 页

**Accelerating Explicit Time-Stepping with Spatially Variable Time Steps Through Machine Learning**  
van der Sande, Flyer, Fornberg — *J. Sci. Comput.* **96**, 31 (2023)  
DOI: [10.1007/s10915-023-02260-z](https://doi.org/10.1007/s10915-023-02260-z)  
本地：`jsc_typical/10.1007_s10915-023-02260-z.pdf`

- **篇幅：约 18 页**
- **结构：** Introduction → Method → Numerical experiments → Conclusion
- **特点：** 用 ML 加速传统数值格式；实验有表格和曲线，**没有** PINNs-WE 那种二十张场图
- **和你们的相似度：** 都是「改训练/求解流程 + 多算例对比」

### 2. 最像「PINN 训练机制」——27 页

**Automatic Differentiation is Essential in Training Neural Networks for Solving Differential Equations**  
Chen, Yang, Xiang, Hao — *J. Sci. Comput.* **104**, 54 (2025)  
DOI: [10.1007/s10915-025-02965-3](https://doi.org/10.1007/s10915-025-02965-3)  
本地：`jsc_typical/JSC_AD_Essential_2025.pdf`

- **篇幅：约 27 页**
- **主题：** PINN/随机特征模型训练；AD vs 有限差分求导
- **特点：** 理论 + 实验并重，页数比你们多，但图量适中
- **和你们的相似度：** 都是 PINN 训练改进，不是改 PDE 方程本身

### 3. 最像「PINN 方法 + 数值实验」——25 页

**Transferable Neural Networks for Partial Differential Equations**  
Zhang, Bao, Ju, Zhang — *J. Sci. Comput.* **99**, 2 (2024)  
DOI: [10.1007/s10915-024-02463-y](https://doi.org/10.1007/s10915-024-02463-y)  
本地：`jsc_typical/JSC_Transferable_PINN_2024.pdf`

- **篇幅：约 25 页**
- **结构：** 方法构造 → 理论分析 → 大量数值实验
- **特点：** 标准 Springer 双栏版式；多算例表格，不是激波论文那种图海

---

## 和你们草稿的直观对比

| 项目 | PINNs-WE（上次看的） | JSC 正常样本（上表 3 篇） | **你们 ACRP 草稿** |
|------|---------------------|---------------------------|-------------------|
| 页数 | ~19（但 20 张图） | **18–27 页** | **16 页** |
| 图数 | ~20（场图为主） | **大约 8–15 张** | **13 张** |
| 实验呈现 | 大量 $x$–$t$ 彩图 | 表格 + 曲线 + 少量场图 | 表格 + 柱状/矩阵图 |
| 是否偏门 | 激波专题，图特别多 | 常规方法论文 | 常规优化器对比 |

**结论：你们 16 页 + 13 图，已经在 JSC 正常范围内，甚至略偏紧凑。**  
怕的不是「太短」，而是缺 **2–4 张解场/曲线图** 来和正文数字互相印证。

---

## 不建议当对照的

| 论文 | 原因 |
|------|------|
| Cuomo et al. PINN 综述 (2022) | **62 页综述**，不是 research article |
| PINNs-WE (Liu et al. 2024) | 激波专题，**图量偏高** |
| ReLU NN Galerkin BEM (2023) | **37 页偏理论**，证明占很大篇幅 |

---

## 在线阅读（有机构订阅可看 Springer PDF）

- 时间步加速 ML：https://link.springer.com/article/10.1007/s10915-023-02260-z  
- AD 与 PINN 训练：https://link.springer.com/article/10.1007/s10915-025-02965-3  
- 可迁移 PINN：https://link.springer.com/article/10.1007/s10915-024-02463-y  
