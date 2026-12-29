"""Definitions of the 6 core experimental curve families for ExpPlot-AI."""

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class CurveSpec:
    idx: int
    key: str
    name_zh: str
    name_en: str
    formula_latex: str
    formula_plain: str
    typical_labs: str
    chart_strategy: str


CURVE_SPECS: List[CurveSpec] = [
    CurveSpec(
        idx=0,
        key="linear",
        name_zh="线性关系",
        name_en="Linear",
        formula_latex=r"$y = a x + b$",
        formula_plain="y = a*x + b",
        typical_labs="欧姆定律伏安特性、霍尔/应变片线性标定、线性回归验证",
        chart_strategy="散点 + 线性最小二乘拟合线 + 95%置信带 + 残差子图",
    ),
    CurveSpec(
        idx=1,
        key="exponential_decay",
        name_zh="指数瞬态响应",
        name_en="Exponential Transient",
        formula_latex=r"$y = A e^{-x / \tau} + c$",
        formula_plain="y = A * exp(-x / tau) + c",
        typical_labs="RC电路充放电、热电偶降温曲线、放射性/荧光衰减",
        chart_strategy="瞬态曲线 + 指数拟合 + 自动标注时间常数 τ 与稳态值",
    ),
    CurveSpec(
        idx=2,
        key="damped_oscillation",
        name_zh="欠阻尼振荡",
        name_en="Damped Oscillation",
        formula_latex=r"$y = A e^{-\alpha x}\cos(2\pi f x + \phi) + c$",
        formula_plain="y = A * exp(-alpha*x) * cos(2*pi*f*x + phi) + c",
        typical_labs="RLC二阶电路阶跃响应、弹簧振子阻尼振动、控制系统阶跃响应",
        chart_strategy="阻尼波形 + 包络线叠加 + 自动提取衰减系数 α 与振荡频率 f",
    ),
    CurveSpec(
        idx=3,
        key="periodic_sinusoid",
        name_zh="周期正弦信号",
        name_en="Periodic Sinusoid",
        formula_latex=r"$y = A \sin(2\pi f x + \phi) + c$",
        formula_plain="y = A * sin(2*pi*f*x + phi) + c",
        typical_labs="交流信号采集、滤波器输出波形、声学/振动单频信号测试",
        chart_strategy="时域波形拟合 + 底部附带 FFT 频谱与主频标注",
    ),
    CurveSpec(
        idx=4,
        key="resonance_peak",
        name_zh="谐振/单峰响应",
        name_en="Resonance Peak",
        formula_latex=r"$y = \frac{A}{1 + ((x - x_0)/\gamma)^2} + c$",
        formula_plain="y = A / (1 + ((x - x0)/gamma)^2) + c (Lorentzian/Gaussian)",
        typical_labs="RLC串联谐振幅频特性、带通滤波器扫频、光学衍射/吸收峰",
        chart_strategy="扫频响应曲线 + 自动标注中心频率 x0、半高宽 FWHM 与品质因数 Q",
    ),
    CurveSpec(
        idx=5,
        key="sigmoid_saturation",
        name_zh="饱和/S型过渡",
        name_en="Sigmoid Saturation",
        formula_latex=r"$y = \frac{L}{1 + e^{-k(x - x_0)}} + c$",
        formula_plain="y = L / (1 + exp(-k*(x - x0))) + c",
        typical_labs="放大器饱和传输特性、ADC/传感器非线性过渡、逻辑斯蒂增长",
        chart_strategy="过渡曲线 + 拟合曲线 + 自动标注拐点 x0 与上下饱和渐近线",
    ),
]

CURVE_BY_IDX: Dict[int, CurveSpec] = {spec.idx: spec for spec in CURVE_SPECS}
CURVE_BY_KEY: Dict[str, CurveSpec] = {spec.key: spec for spec in CURVE_SPECS}
NUM_CLASSES: int = len(CURVE_SPECS)
SEQ_LEN: int = 128
