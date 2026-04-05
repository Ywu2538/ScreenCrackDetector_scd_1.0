import numpy as np
from shortwave_signal_tool import ShortwaveSignalTool

# 创建工具实例
tool = ShortwaveSignalTool()

# 测试参数
sampling_rate = 1000  # 1kHz采样率
duration = 1.0  # 1秒信号

print("测试1: 生成正弦波信号")
t, sine_signal = tool.generate_sine_wave(50, sampling_rate, duration, amplitude=1.0)
print(f"  信号长度: {len(sine_signal)}")
print(f"  信号范围: {np.min(sine_signal):.2f} to {np.max(sine_signal):.2f}")
print(f"  信号均值: {np.mean(sine_signal):.2f}")

print("\n测试2: 生成方波信号")
t, square_signal = tool.generate_square_wave(10, sampling_rate, duration, amplitude=1.0)
print(f"  信号长度: {len(square_signal)}")
print(f"  信号范围: {np.min(square_signal):.2f} to {np.max(square_signal):.2f}")
print(f"  信号均值: {np.mean(square_signal):.2f}")

print("\n测试3: 生成噪声信号")
t, noise_signal = tool.generate_noise(sampling_rate, duration, amplitude=0.5)
print(f"  信号长度: {len(noise_signal)}")
print(f"  信号范围: {np.min(noise_signal):.2f} to {np.max(noise_signal):.2f}")
print(f"  信号均值: {np.mean(noise_signal):.2f}")

print("\n测试4: 组合信号")
combined_signal = sine_signal + square_signal + noise_signal
print(f"  信号长度: {len(combined_signal)}")
print(f"  信号范围: {np.min(combined_signal):.2f} to {np.max(combined_signal):.2f}")
print(f"  信号均值: {np.mean(combined_signal):.2f}")

print("\n测试5: FFT变换")
freq, spectrum = tool.fft_transform(combined_signal, sampling_rate)
print(f"  频率点数量: {len(freq)}")
print(f"  频率范围: {freq[0]:.2f} to {freq[-1]:.2f} Hz")
print(f"  最大频谱幅度: {np.max(spectrum):.2f}")

print("\n测试6: 小波变换")
coeffs = tool.wavelet_transform(combined_signal)
print(f"  变换级别: {len(coeffs) - 1}")
for i, coeff in enumerate(coeffs):
    if i == 0:
        label = 'Approximation'
    else:
        label = f'Detail {len(coeffs) - i}'
    print(f"  {label} 系数长度: {len(coeff)}")

print("\n测试7: 希尔伯特变换")
try:
    analytic_signal, envelope, instantaneous_phase, instantaneous_frequency = tool.hilbert_transform(combined_signal)
    print(f"  解析信号长度: {len(analytic_signal)}")
    print(f"  包络长度: {len(envelope)}")
    print(f"  瞬时相位长度: {len(instantaneous_phase)}")
    print(f"  瞬时频率长度: {len(instantaneous_frequency)}")
except Exception as e:
    print(f"  希尔伯特变换测试失败: {e}")

print("\n测试8: 低通滤波")
filtered_signal = tool.filter_signal(combined_signal, sampling_rate, 100, filter_type='low')
print(f"  滤波后信号长度: {len(filtered_signal)}")
print(f"  滤波后信号范围: {np.min(filtered_signal):.2f} to {np.max(filtered_signal):.2f}")
print(f"  滤波后信号均值: {np.mean(filtered_signal):.2f}")

print("\n测试9: 高通滤波")
filtered_signal = tool.filter_signal(combined_signal, sampling_rate, 50, filter_type='high')
print(f"  滤波后信号长度: {len(filtered_signal)}")
print(f"  滤波后信号范围: {np.min(filtered_signal):.2f} to {np.max(filtered_signal):.2f}")
print(f"  滤波后信号均值: {np.mean(filtered_signal):.2f}")

print("\n测试10: 带通滤波")
filtered_signal = tool.filter_signal(combined_signal, sampling_rate, (20, 80), filter_type='band')
print(f"  滤波后信号长度: {len(filtered_signal)}")
print(f"  滤波后信号范围: {np.min(filtered_signal):.2f} to {np.max(filtered_signal):.2f}")
print(f"  滤波后信号均值: {np.mean(filtered_signal):.2f}")

print("\n所有测试完成!")
