import matplotlib.pyplot as plt
import numpy as np
import matplotlib.cm as cm
import matplotlib.colors as mcolors

# ==========================================
# 1. 数据准备
# ==========================================

# Baselines (添加Proportional Fair)
baselines = {
    'Max Weight':        {'th': 2.688, 'th_err': 0.05, 'jfi': 0.385, 'jfi_err': 0.01},
    'Round Robin':       {'th': 1.547, 'th_err': 0.03, 'jfi': 0.993, 'jfi_err': 0.001},
    'Proportional Fair': {'th': 2.100, 'th_err': 0.04, 'jfi': 0.750, 'jfi_err': 0.015},  # 需要实际运行后更新
    'Slotted ALOHA':     {'th': 1.364, 'th_err': 0.09, 'jfi': 0.689, 'jfi_err': 0.02},
}

epsilon_values = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.8, 1]
llm_th =         [2.804, 2.746, 2.720, 2.650, 2.037, 1.876, 1.650, 1.495]
llm_jfi =        [0.287, 0.301, 0.334, 0.403, 0.756, 0.886, 0.902, 1.000]

llm_th_err =     [0.005, 0.030, 0.035, 0.040, 0.035, 0.025, 0.010, 0.005]
llm_jfi_err =    [0.002, 0.012, 0.015, 0.015, 0.010, 0.005, 0.002, 0.001]

# ==========================================
# ==========================================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.size'] = 14
plt.rcParams['axes.linewidth'] = 1.5
plt.rcParams['xtick.major.width'] = 1.5
plt.rcParams['ytick.major.width'] = 1.5

fig, ax = plt.subplots(figsize=(9, 6.5)) #稍微宽一点以容纳colorbar

# ==========================================
# 3. 绘制 Baselines (灰色系或冷色系，作为背景对比)
# ==========================================
markers = ['^', 's', 'o', 'D']  # 添加一个圆形标记给Proportional Fair
# 使用深灰色/蓝色作为基线，不抢主体风头
baseline_colors = ['#555555', '#4477AA', '#CC6677', '#228833']  # 添加一个暖色调给PF 

for i, (name, data) in enumerate(baselines.items()):
    ax.errorbar(data['jfi'], data['th'], 
                xerr=data['jfi_err'], yerr=data['th_err'], 
                fmt=markers[i], color=baseline_colors[i], 
                markersize=9, capsize=4, elinewidth=1.5, markeredgewidth=1.5,
                label=name, zorder=3, alpha=0.9)

# ==========================================
# 4. 绘制 Ours (LLM) - 渐变色连线
# ==========================================

# 4.1 绘制连线 (灰色虚线，表示轨迹)
ax.plot(llm_jfi, llm_th, color='gray', linestyle='--', linewidth=1.5, zorder=2, alpha=0.6)

# 4.2 准备渐变色映射 (根据 epsilon 值)
# 使用 LogNorm 因为 epsilon 跨度较大 (0 到 10)，线性映射会导致 0-1 之间的点颜色太接近
# 为了处理 0，我们将 0 替换为一个极小值 (如 0.01) 用于颜色映射
norm = mcolors.SymLogNorm(linthresh=0.1, linscale=1.0, vmin=0, vmax=10)
cmap = cm.get_cmap('autumn_r') # 使用 autumn_r (红->黄) 或者 'plasma'

sc = ax.scatter(llm_jfi, llm_th, c=epsilon_values, cmap=cmap, norm=norm, 
                s=120, zorder=5, edgecolor='black', linewidth=1.0, label='Ours (LLM)')

# 4.3 绘制 Error Bars (颜色随点)
for i in range(len(epsilon_values)):
    color = cmap(norm(epsilon_values[i]))
    ax.errorbar(llm_jfi[i], llm_th[i], 
                xerr=llm_jfi_err[i], yerr=llm_th_err[i],
                fmt='none', ecolor=color, capsize=0, elinewidth=1.5, zorder=4)

# ==========================================
# 5. 标注关键 epsilon 点
# ==========================================
# 挑选几个关键点进行标注，避免拥挤
annotate_indices = [0, 2, 3, 6] # index corresponds to [0, 0.4, 1, 10]
for i in annotate_indices:
    eps = epsilon_values[i]
    txt = r'$\varepsilon={}$'.format(eps)
    
    # 动态调整标注位置
    xytext = (10, 10)
    ha = 'left'
    if eps == 10:
        xytext = (-10, -25)
        ha = 'center'
    elif eps == 0:
        xytext = (-20, -20)
        ha = 'right'
        
    ax.annotate(txt, (llm_jfi[i], llm_th[i]), 
                xytext=xytext, textcoords='offset points',
                fontsize=11, color='#880000', ha=ha,
                arrowprops=dict(arrowstyle="-", color='#880000', lw=0.5))

# ==========================================
# 6. 装饰与 Colorbar
# ==========================================
ax.set_xlabel('Fairness Index (Jain\'s Fairness Index)', fontsize=16)
ax.set_ylabel('System Throughput (Mbps)', fontsize=16)
ax.grid(True, linestyle=':', alpha=0.6)
ax.set_xlim(0.2, 1.1)
ax.set_ylim(1.0, 3.2)

# 添加 Colorbar
cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label(r'Weight factor $\varepsilon$', rotation=270, labelpad=20, fontsize=14)
# 手动设置 Colorbar 的刻度，使其显示原始的 epsilon 值
cbar.set_ticks([0, 0.3, 1, 4, 10])
cbar.set_ticklabels(['0', '0.3', '1', '4', '10'])

# Legend
ax.legend(loc='lower left', fontsize=12, framealpha=0.9, edgecolor='gray')

plt.tight_layout()
plt.savefig('tradeoff.png', dpi=600, bbox_inches='tight')
