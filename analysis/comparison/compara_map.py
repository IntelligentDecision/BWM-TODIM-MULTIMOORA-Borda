import matplotlib.pyplot as plt
import matplotlib as mpl
import pandas as pd
import re

# =============================
# 全局字体设置
# =============================
plt.rcParams['font.family'] = 'Times New Roman'  # 英文统一为新罗马
plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号

# 如果有中文，提供中文备用字体
plt.rcParams['font.sans-serif'] = ['SimSun', 'Times New Roman']

# 全局字号设置
mpl.rcParams['axes.titlesize'] = 18
mpl.rcParams['axes.labelsize'] = 16
mpl.rcParams['xtick.labelsize'] = 15
mpl.rcParams['ytick.labelsize'] = 14
mpl.rcParams['legend.fontsize'] = 14
mpl.rcParams['figure.titlesize'] = 24

# =============================
# 原始数据
# =============================
data_1 = data = {
    "KB7": [('Stud8', 0.0693)],
    "KB6": [('Stud3', 0.0566)],
    "KB5": [('Stud12', 0.0461)],
    "KB4": [('Stud15', 0.0384), ('Stud19', 0.0317)],
    "KB3": [('Stud13', 0.0216), ('Stud16', 0.0264)],
    "KB2": [('Stud1', 0.0102), ('Stud2', 0.0151), ('Stud9', 0.0172), ('Stud17', 0.0171), ('Stud18', 0.0185)],
    "KB1": [('Stud4', -0.0014), ('Stud5', -0.0183), ('Stud6', 0.0003), ('Stud7', -0.0209), ('Stud10', -0.0082), ('Stud11', -0.0228), ('Stud14', -0.0111), ('Stud20', -0.0343)],
}

data_2 = {
    "KB7": [('Stud2', 0.908), ('Stud3', 0.878), ('Stud8', 0.947), ('Stud12', 0.936), ('Stud15', 0.886)],
    "KB6": [('Stud4', 0.771), ('Stud6', 0.797), ('Stud7', 0.741), ('Stud9', 0.804), ('Stud10', 0.824), ('Stud11', 0.829), ('Stud16', 0.821), ('Stud17', 0.801), ('Stud18', 0.856)],
    "KB5": [('Stud1', 0.665), ('Stud5', 0.668), ('Stud13', 0.671), ('Stud14', 0.708), ('Stud19', 0.676)],
    "KB4": [('Stud20', 0.511)],
    "KB3": [],
    "KB2": [],
    "KB1": [],
}

data_5 = {
    "KB7": [],
    "KB6": [],
    "KB5": [('Stud20', 1.512)],
    "KB4": [],
    "KB3": [('Stud1', 1.033), ('Stud5', 1.028), ('Stud7', 0.715), ('Stud13', 1.03), ('Stud14', 0.81), ('Stud19', 1.015)],
    "KB2": [('Stud4', 0.607), ('Stud6', 0.514), ('Stud9', 0.522), ('Stud10', 0.446), ('Stud11', 0.444), ('Stud16', 0.467), ('Stud17', 0.541), ('Stud18', 0.367)],
    "KB1": [('Stud2', 0.231), ('Stud3', 0.319), ('Stud8', 0.132), ('Stud12', 0.157), ('Stud15', 0.289)],
}

data_10 = {
    "KB7": [('Stud2', 2.271), ('Stud3', 2.305), ('Stud8', 2.352), ('Stud9', 2.135), ('Stud11', 2.154), ('Stud12', 2.293), ('Stud13', 2.101), ('Stud15', 2.257), ('Stud16', 2.147), ('Stud17', 2.173), ('Stud18', 2.175), ('Stud19', 2.119)],
    "KB6": [('Stud1', 2.049), ('Stud4', 2.047), ('Stud5', 2.068), ('Stud6', 2.018), ('Stud7', 2.047), ('Stud10', 2.089), ('Stud14', 1.964)],
    "KB5": [('Stud20', 1.581)],
    "KB4": [],
    "KB3": [],
    "KB2": [],
    "KB1": [],
}

classfy_1 = [0.0099, 0.0198, 0.0297, 0.0396, 0.0495, 0.0594, 0.0693]
classfy_2 = [0.143, 0.286, 0.429, 0.571, 0.714, 0.857, 1]
classfy_5 = [0.35, 0.7, 1.05, 1.399, 1.749, 2.099, 2.449]
classfy_10 = [0.35, 0.7, 1.05, 1.399, 1.749, 2.099, 2.449]


# =============================
# 工具函数
# =============================
def dict_to_df(data):
    """将字典转换为 DataFrame"""
    rows = []
    for category, stu_list in data.items():
        for stu, value in stu_list:
            rows.append([stu, category, value])
    return pd.DataFrame(rows, columns=['Student', 'Category', 'Value'])


def student_sort_key(student_name):
    """按 Stud1, Stud2, ... Stud20 排序"""
    return int(re.findall(r'\d+', student_name)[0])


def plot_classification(ax, data, boundaries, title):
    """绘制分类矩阵散点图"""
    df = dict_to_df(data)

    categories = ['KB1', 'KB2', 'KB3', 'KB4', 'KB5', 'KB6', 'KB7']
    students = sorted(df['Student'].unique(), key=student_sort_key)

    x_map = {c: i for i, c in enumerate(categories)}
    y_map = {s: i for i, s in enumerate(students)}

    df['x'] = df['Category'].map(x_map)
    df['y'] = df['Student'].map(y_map)

    # 散点图
    sc = ax.scatter(
        df['x'],
        df['y'],
        s=280,  # 点的大小增大
        c=df['Value'],
        cmap='viridis',
        edgecolors='black',
        linewidths=0.8
    )

    # 数值标注
    for _, row in df.iterrows():
        ax.text(
            row['x'] + 0.10,
            row['y'],
            f"{row['Value']:.3f}",
            fontsize=13,
            va='center',
            ha='left',
            fontname='Times New Roman'
        )

    # 坐标轴
    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels(categories, fontsize=16, fontname='Times New Roman')

    ax.set_yticks(range(len(students)))
    ax.set_yticklabels(students, fontsize=14, fontname='Times New Roman')

    ax.set_xlim(-0.5, len(categories) - 0.3)
    ax.set_ylim(-0.5, len(students) - 0.5)

    # 网格
    ax.grid(True, linestyle='--', alpha=0.4)

    # 坐标轴标签
    ax.set_xlabel("Category", fontsize=16, fontname='Times New Roman')
    ax.set_ylabel("Student", fontsize=16, fontname='Times New Roman')

    # 标题
    ax.set_title(
        f"{title}\nProfile boundaries = {boundaries}",
        fontsize=17,
        fontname='Times New Roman',
        pad=12
    )

    # 颜色条
    cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Value", fontsize=15, fontname='Times New Roman')
    cbar.ax.tick_params(labelsize=13)

    for label in cbar.ax.get_yticklabels():
        label.set_fontname('Times New Roman')


# =============================
# 开始绘图
# =============================
fig, axes = plt.subplots(2, 2, figsize=(20, 15), dpi=300)

plot_classification(axes[0, 0], data_1, classfy_1, '(a)')
plot_classification(axes[0, 1], data_2, classfy_2, '(b)')
plot_classification(axes[1, 0], data_5, classfy_5, '(c)')
plot_classification(axes[1, 1], data_10, classfy_10, '(d)')

# 总标题
# fig.suptitle(
#     "Classification Results Visualization\nDate: January 10, 2025",
#     fontsize=24,
#     fontname='Times New Roman',
#     y=0.98
# )

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()
