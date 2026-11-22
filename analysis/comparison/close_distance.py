import matplotlib.pyplot as plt

# Data
positive_ideal_distance = [1.033, 0.231, 0.319, 0.607, 1.028, 0.514, 0.715, 0.132, 0.522, 0.446, 0.444, 0.157, 1.03, 0.81, 0.289, 0.467, 0.541, 0.367, 1.015, 1.512]
negative_ideal_distance = [2.049, 2.271, 2.305, 2.047, 2.068, 2.018, 2.047, 2.352, 2.135, 2.089, 2.154, 2.293, 2.101, 1.964, 2.257, 2.147, 2.173, 2.175, 2.119, 1.581]
closeness_coefficient   = [0.665, 0.908, 0.878, 0.771, 0.668, 0.797, 0.741, 0.947, 0.804, 0.824, 0.829, 0.936, 0.671, 0.708, 0.886, 0.821, 0.801, 0.856, 0.676, 0.511]
TODIM_MULTIMOORA        = [0.010, 0.015, 0.057, -0.001, -0.018, 0.000, -0.021, 0.069, 0.017, -0.008, -0.023, 0.046, 0.022, -0.011, 0.038, 0.026, 0.017, 0.019, 0.032, -0.034]

# 注意：原数据有 21 个点，x 轴原来只给了 20 个刻度，这里统一按数据长度生成
n = len(positive_ideal_distance)
x_values = list(range(1, n + 1))

fig, ax = plt.subplots(figsize=(12, 6.5))

ax.plot(x_values, positive_ideal_distance, label="Positive Ideal Distance", marker='o', linestyle='-')
ax.plot(x_values, negative_ideal_distance, label="Negative Ideal Distance", marker='s', linestyle='--')
ax.plot(x_values, closeness_coefficient, label="Closeness Coefficient", marker='^', linestyle='-.')
ax.plot(x_values, TODIM_MULTIMOORA, label="TODIM_MULTIMOORA", marker='*', linestyle=':')

# Annotating values —— 用 offset points 给每条曲线不同的垂直错开量，避免标签互相压住
for x, p, ne, c, o in zip(x_values, positive_ideal_distance, negative_ideal_distance,
                          closeness_coefficient, TODIM_MULTIMOORA):
    ax.annotate(f"{p:.2f}", (x, p), textcoords="offset points", xytext=(0, 8),
                fontsize=9, ha='center', va='bottom', color='red')
    ax.annotate(f"{ne:.2f}", (x, ne), textcoords="offset points", xytext=(0, 8),
                fontsize=9, ha='center', va='bottom', color='blue')
    ax.annotate(f"{c:.2f}", (x, c), textcoords="offset points", xytext=(0, -12),
                fontsize=9, ha='center', va='top', color='black')
    ax.annotate(f"{o:.2f}", (x, o), textcoords="offset points", xytext=(0, -12),
                fontsize=9, ha='center', va='top', color='orange')

ax.set_xlabel("Stud", fontsize=12)
ax.set_ylabel("Value", fontsize=12)
ax.set_xticks(x_values)
ax.set_ylim(min(TODIM_MULTIMOORA) - 0.15, max(negative_ideal_distance) + 0.25)  # 给顶部标签留空间

# 图例移到图外上方，横排，不再遮挡任何标签
ax.legend(fontsize=11, loc="lower center", bbox_to_anchor=(0.5, 1.01),
          ncol=4, frameon=False)

ax.grid(True, linestyle="--", alpha=0.4)
fig.tight_layout()

plt.show()