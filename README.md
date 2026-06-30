# Phong 光照模型交互式渲染实验

郭济铭
202411081107
计算机科学与技术

基于 Taichi 框架实现的 Phong 光照模型交互式渲染器，通过光线投射（Ray Casting）在 GPU 上实时渲染三维场景。

## 效果演示

![演示效果](dDCbbAFn_converted.gif)

## 场景内容

- **红色球体**：圆心 `(-1.2, -0.2, 0)`，半径 `1.2`
- **紫色圆锥**：顶点 `(1.2, 1.2, 0)`，底面高度 `y = -1.4`，底面半径 `1.2`
- **灰色地面**：水平面 `y = -1.4`（用于展示阴影效果）
- **摄像机**：固定在 `(0, 0, 5)`
- **点光源**：位于 `(2, 3, 4)`，纯白光

## 实现功能

### 必做部分

1. **光线求交**：射线分别与球体、圆锥（含底面圆盘）求交，求解一元二次方程获得交点距离 `t`
2. **深度测试**：当射线同时击中多个物体时，选择最小正数 `t` 对应的交点进行着色，保证正确的遮挡关系
3. **Phong 着色器**：在交点处计算三个光照分量并叠加
   - 环境光（Ambient）：$I_{ambient} = K_a \times C_{light} \times C_{object}$
   - 漫反射（Diffuse）：$I_{diffuse} = K_d \times \max(0, \mathbf{N} \cdot \mathbf{L}) \times C_{light} \times C_{object}$
   - 镜面高光（Specular）：$I_{specular} = K_s \times \max(0, \mathbf{R} \cdot \mathbf{V})^n \times C_{light}$
4. **UI 交互面板**：4 个滑动条实时调节材质参数
   - `Ka`（环境光系数）：0.0 ~ 1.0，默认 0.2
   - `Kd`（漫反射系数）：0.0 ~ 1.0，默认 0.7
   - `Ks`（镜面高光系数）：0.0 ~ 1.0，默认 0.5
   - `Shininess`（高光指数）：1.0 ~ 128.0，默认 32.0

### 选做部分

1. **Blinn-Phong 模型**：使用半程向量 $\mathbf{H} = \text{normalize}(\mathbf{L} + \mathbf{V})$ 替代反射向量，通过 checkbox 切换
2. **硬阴影（Hard Shadow）**：从交点向光源发射阴影射线，若被其他几何体遮挡则只计算环境光，通过 checkbox 切换

## 注意事项

代码中已处理以下常见问题：

- **向量归一化**：所有参与点乘的 N、L、V、R、H 均已 `normalize`，避免全黑或乱码
- **负值截断**：漫反射和高光计算均使用 `ti.max(0.0, dot_product)` 截断，避免黑色噪点
- **颜色钳制**：最终颜色使用 `ti.math.clamp(color, 0.0, 1.0)` 限制在合法区间，避免过曝发白

## 环境要求

- Python 3.8+
- Taichi 1.0+

## 运行方式

```bash
# 安装依赖
pip install taichi

# 运行程序
python phong_lighting.py
```

如果使用 uv 管理环境：

```bash
uv add taichi
uv run python phong_lighting.py
```

## 项目结构

```
.
├── README.md
├── dDCbbAFn_converted.gif    # 演示动图
└── src/
    └── work4/
        └── phong_lighting.py  # 主程序
```
