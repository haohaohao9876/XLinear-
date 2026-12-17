# 绘图交接 · RAF-XLinear

主图从左至右，灰色表示复用，橙色表示 RG，蓝色表示 AFF。实线传特征，虚线传统计量或系数。维度按 B×长度×变量输入，D 和 C 取值见[设计表](IMPROVEMENT_DESIGN.md)。

```mermaid
flowchart LR
 X["History B×L×C"] --> N["Window normalization + transpose"]
 N --> E["Shared projection + dropout B×C×D"]
 E --> T["Target E B×1×D"]
 E --> F["Exogenous F B×(C−1)×D"]
 T --> Z["Feature concat B×1×2D"]
 P["Learnable token P B×1×D"] --> Z
 Z --> M["Time-wise gating"]
 M --> A["First half E ⊙ w_e"]
 M --> U["Second half U B×1×D"]
 A --> R["Residual add T"]
 T --> R
 F --> V["Channel concat + transpose B×D×C"]
 U --> V
 V --> C["Variate-wise gating"]
 C --> G["Last column + transpose G B×1×D"]
 G --> Q["Adaptive fusion B×1×2D"]
 R --> Q
 Q --> H["Dropout + Linear 2D → H"]
 H --> Y["Transpose + OT denormalization B×H×1"]
 N -. OT statistics .-> Y
 style R fill:#ffdbad
 style Q fill:#bfe5ff
```

## 细节图一 · Residual Gating

放大 Time-wise gating。Z 分成两条线，一条经 Linear → ReLU → Dropout → Linear → Sigmoid，另一条直连逐元素乘法。乘积沿末维等分。仅第一半与 E 相加，第二半直接送变量拼接。VGM 复用门结构，宽度改为 C，不画加法。关闭 RG 时删除加号和跳线。

## 细节图二 · Adaptive Feature Fusion

```mermaid
flowchart LR
 T["T B×1×D"] -. Mean absolute value .-> S["Concat B×1×2"]
 G["G B×1×D"] -. Mean absolute value .-> S
 S --> W["Linear 2→8 / Tanh / Linear 8→1 / Sigmoid"]
 W -. α .-> A["× 2α"]
 W -. α .-> B["× 2(1−α)"]
 T --> A
 G --> B
 A --> O["Feature concat B×1×2D"]
 B --> O
```

关闭 AFF 时 T 在前、G 在后直接拼接。两处都关闭即 XLinear，只保留橙色为 R，只保留蓝色为 A。图中勿画成加权求和，勿把全部外生输出连入预测头。输入只包括历史，预测全部 H 步一次完成。
