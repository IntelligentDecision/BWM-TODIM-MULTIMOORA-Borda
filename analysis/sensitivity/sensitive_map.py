"""
分类结果绘图
date: 2025年1月10日
修改版：使用棒棒糖分类图，避免可视化结果重叠
"""

import matplotlib.pyplot as plt
import re

# =========================
# 定义数据
# =========================

data_01 = {
    "KB7": [('Stud8', 0.0705)],
    "KB6": [('Stud3', 0.0548), ('Stud12', 0.0529)],
    "KB5": [('Stud15', 0.0410)],
    "KB4": [],
    "KB3": [('Stud2', 0.0216), ('Stud16', 0.0269), ('Stud19', 0.0258)],
    "KB2": [('Stud1', 0.0133), ('Stud9', 0.0159), ('Stud17', 0.0148), ('Stud18', 0.0194)],
    "KB1": [('Stud4', -0.0036), ('Stud5', -0.0174), ('Stud6', 0.0011), ('Stud7', -0.0193), ('Stud10', -0.0025),
            ('Stud11', -0.0233), ('Stud13', 0.0101), ('Stud14', -0.0136), ('Stud20', -0.0345)],
}

data_2 = {
    "KB7": [('Stud8', 0.0693)],
    "KB6": [('Stud3', 0.0566)],
    "KB5": [('Stud12', 0.0461)],
    "KB4": [('Stud15', 0.0384), ('Stud19', 0.0317)],
    "KB3": [('Stud13', 0.0216), ('Stud16', 0.0264)],
    "KB2": [('Stud1', 0.0102), ('Stud2', 0.0151), ('Stud9', 0.0172), ('Stud17', 0.0171), ('Stud18', 0.0185)],
    "KB1": [('Stud4', -0.0014), ('Stud5', -0.0183), ('Stud6', 0.0003), ('Stud7', -0.0209), ('Stud10', -0.0082),
            ('Stud11', -0.0228), ('Stud14', -0.0111), ('Stud20', -0.0343)],
}

data_05 = {
    "KB7": [('Stud8', 0.0698)],
    "KB6": [('Stud3', 0.0546), ('Stud12', 0.0519)],
    "KB5": [('Stud15', 0.0404)],
    "KB4": [],
    "KB3": [('Stud16', 0.0267), ('Stud19', 0.0282)],
    "KB2": [('Stud1', 0.0148), ('Stud2', 0.0195), ('Stud9', 0.0152), ('Stud13', 0.0129), ('Stud17', 0.0151),
            ('Stud18', 0.0191)],
    "KB1": [('Stud4', -0.0041), ('Stud5', -0.0176), ('Stud6', 0.0010), ('Stud7', -0.0202), ('Stud10', -0.0040),
            ('Stud11', -0.0234), ('Stud14', -0.0122), ('Stud20', -0.0345)],
}

data_1 = {
    "KB7": [('Stud8', 0.0695)],
    "KB6": [('Stud3', 0.0547), ('Stud12', 0.0511)],
    "KB5": [('Stud15', 0.0399)],
    "KB4": [],
    "KB3": [('Stud16', 0.0266), ('Stud19', 0.0287)],
    "KB2": [('Stud1', 0.0137), ('Stud2', 0.0174), ('Stud9', 0.0155), ('Stud13', 0.0178), ('Stud17', 0.0156),
            ('Stud18', 0.0189)],
    "KB1": [('Stud4', -0.0028), ('Stud5', -0.0178), ('Stud6', 0.0002), ('Stud7', -0.0198), ('Stud10', -0.0074),
            ('Stud11', -0.0235), ('Stud14', -0.0115), ('Stud20', -0.0344)],
}

data_02 = {
    "KB7": [('Stud8', 0.0702)],
    "KB6": [('Stud3', 0.0546), ('Stud12', 0.0526)],
    "KB5": [('Stud15', 0.0408)],
    "KB4": [],
    "KB3": [('Stud2', 0.0213), ('Stud16', 0.0268), ('Stud19', 0.0264)],
    "KB2": [('Stud1', 0.0146), ('Stud9', 0.0160), ('Stud13', 0.0112), ('Stud17', 0.0138), ('Stud18', 0.0193)],
    "KB1": [('Stud4', -0.0035), ('Stud5', -0.0174), ('Stud6', 0.0011), ('Stud7', -0.0200), ('Stud10', -0.0026),
            ('Stud11', -0.0233), ('Stud14', -0.0136), ('Stud20', -0.0345)],
}

data_5 = {
    "KB7": [('Stud8', 0.0690)],
    "KB6": [('Stud3', 0.0580)],
    "KB5": [('Stud12', 0.0408)],
    "KB4": [('Stud15', 0.0347), ('Stud19', 0.0344)],
    "KB3": [('Stud9', 0.0220), ('Stud13', 0.0256), ('Stud16', 0.0250)],
    "KB2": [('Stud2', 0.0132), ('Stud17', 0.0168), ('Stud18', 0.0171)],
    "KB1": [('Stud1', 0.0093), ('Stud4', 0.0006), ('Stud5', -0.0191), ('Stud6', 0.0019), ('Stud7', -0.0208),
            ('Stud10', -0.0121), ('Stud11', -0.0228), ('Stud14', -0.0093), ('Stud20', -0.0340)],
}

data_10 = {
    "KB7": [('Stud8', 0.0690)],
    "KB6": [('Stud3', 0.0588)],
    "KB5": [],
    "KB4": [('Stud12', 0.0383), ('Stud15', 0.0297), ('Stud19', 0.0360)],
    "KB3": [('Stud9', 0.0244), ('Stud13', 0.0280), ('Stud16', 0.0261), ('Stud17', 0.0207)],
    "KB2": [('Stud18', 0.0148)],
    "KB1": [('Stud1', 0.0086), ('Stud2', 0.0096), ('Stud4', 0.0020), ('Stud5', -0.0209), ('Stud6', 0.0033),
            ('Stud7', -0.0212), ('Stud10', -0.0129), ('Stud11', -0.0227), ('Stud14', -0.0079), ('Stud20', -0.0337)],
}

# =========================
# 分类边界
# =========================

classfy_01 = [0.0101, 0.0201, 0.0302, 0.0403, 0.0504, 0.0604, 0.0705]
classfy_02 = [0.0100, 0.0201, 0.0301, 0.0401, 0.0501, 0.0602, 0.0702]
classfy_05 = [0.0100, 0.0199, 0.0299, 0.0399, 0.0499, 0.0598, 0.0698]
classfy_1 = [0.0099, 0.0199, 0.0298, 0.0397, 0.0497, 0.0596, 0.0695]
classfy_2 = [0.0099, 0.0198, 0.0297, 0.0396, 0.0495, 0.0594, 0.0693]
classfy_5 = [0.0099, 0.0197, 0.0296, 0.0394, 0.0493, 0.0591, 0.0690]
classfy_10 = [0.0099, 0.0197, 0.0296, 0.0394, 0.0493, 0.0591, 0.0690]

# =========================
# 汇总数据
# =========================

datasets = [
    ("θ = 0.1", data_01, classfy_01),
    ("θ = 0.5", data_05, classfy_05),
    ("θ = 1", data_1, classfy_1),
    ("θ = 2", data_2, classfy_2),
    ("θ = 5", data_5, classfy_5),
    ("θ = 10", data_10, classfy_10)
]

# =========================
# 可视化参数
# =========================

students = [f"Stud{i}" for i in range(1, 21)]
student_to_y = {stu: i for i, stu in enumerate(students)}

class_colors = {
    "KB1": "#4C78A8",
    "KB2": "#F58518",
    "KB3": "#54A24B",
    "KB4": "#E45756",
    "KB5": "#72B7B2",
    "KB6": "#B279A2",
    "KB7": "#9D755D"
}


# =========================
# 工具函数
# =========================

def stud_sort_key(stu):
    """
    按 Stud 后面的数字排序
    """
    return int(re.findall(r"\d+", stu)[0])


def flatten_data(data):
    """
    将字典格式数据展开成列表格式
    """
    rows = []

    for cls, items in data.items():
        for stu, score in items:
            rows.append({
                "student": stu,
                "score": score,
                "class": cls
            })

    return rows


# =========================
# 绘图函数
# =========================

def plot_classification_results(datasets):
    """
    绘制 2 × 3 分类结果图
    每个学生固定一行，避免节点和文字重叠
    """

    fig, axes = plt.subplots(2, 3, figsize=(20, 10), dpi=600, sharey=True)

    axes = axes.flatten()

    # 统一 x 轴范围，方便比较不同 θ 下的结果
    all_scores = []

    for _, data, _ in datasets:
        rows = flatten_data(data)
        for row in rows:
            all_scores.append(row["score"])

    x_min = min(all_scores) - 0.015
    x_max = max(all_scores) + 0.015

    for ax, (title, data, boundaries) in zip(axes, datasets):
        rows = flatten_data(data)
        rows = sorted(rows, key=lambda x: stud_sort_key(x["student"]))

        for row in rows:
            stu = row["student"]
            score = row["score"]
            cls = row["class"]
            y = student_to_y[stu]

            # 棒棒糖横线：从 0 到该学生的 score
            ax.plot([0, score], [y, y], color=class_colors[cls], linewidth=2.2, alpha=0.85)

            # 分类点
            ax.scatter(score, y, s=85, color=class_colors[cls], edgecolor="black", linewidth=0.6, zorder=3)

            # 类别标签，使用 offset points 避免贴在点上
            if score >= 0:
                xytext = (6, 0)
                ha = "left"
            else:
                xytext = (-6, 0)
                ha = "right"

            ax.annotate(cls, xy=(score, y), xytext=xytext, textcoords="offset points", ha=ha, va="center", fontsize=10)

        # 0 参考线
        ax.axvline(0, color="black", linewidth=1.1, linestyle="-", alpha=0.75)

        # 分类边界线
        for b in boundaries:
            ax.axvline(b, color="gray", linewidth=0.8, linestyle="--", alpha=0.35)

        # 子图标题
        ax.set_title(f"{title}\nPB = {boundaries}", fontsize=12, fontweight="bold", pad=10)

        ax.set_xlim(x_min, x_max)
        ax.set_xlabel("Score", fontsize=14)

        ax.set_yticks(range(len(students)))
        ax.set_yticklabels(students, fontsize=12)

        # 让 Stud1 显示在最上方
        ax.invert_yaxis()

        # 网格线
        ax.grid(axis="y", linestyle="--", alpha=0.25)

        ax.grid(axis="x", linestyle=":", alpha=0.25)

        # 去掉上、右边框，让图更清爽
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # y 轴标题
    # ax.set_yticks(range(len(students)))
    # if ax in (axes[0], axes[3]):
    #     ax.set_yticklabels(students, fontsize=12)
    # else:
    #     ax.set_yticklabels([])
    axes[0].set_ylabel("Students", fontsize=12)
    axes[3].set_ylabel("Students", fontsize=12)

    # 统一图例
    legend_handles = []

    for cls, color in class_colors.items():
        handle = plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            label=cls,
            markerfacecolor=color,
            markeredgecolor="black",
            markersize=8
        )
        legend_handles.append(handle)

    fig.legend(
        handles=legend_handles,
        title="Class",
        loc="lower center",
        ncol=7,
        fontsize=12,
        title_fontsize=11,
        frameon=False
    )

    # fig.suptitle(
    #     "Classification Results under Different θ Values",
    #     fontsize=16,
    #     fontweight="bold",
    #     y=0.995
    # )

    plt.tight_layout(rect=[0, 0.06, 1, 0.96])

    # 如需保存图片，取消下面这一行注释
    plt.savefig("classification_results_no_overlap.png", dpi=300, bbox_inches="tight")

    plt.show()


# =========================
# 执行绘图
# =========================

plot_classification_results(datasets)
