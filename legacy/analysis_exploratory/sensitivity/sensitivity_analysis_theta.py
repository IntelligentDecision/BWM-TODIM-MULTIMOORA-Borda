"""
基于TODIM-MULTMOOA对所有学习者进行评价
author：CTBU_XuBJ
date：2025年1月6日
"""
import numpy as np

dm = [
    [('s_3', -0.28), ('s_0', 0.23), ('s_2', 0.27), ('s_5', 0.44), ('s_3', 0.45), ('s_5', 0.28)],
    [('s_2', 0.31), ('s_0', 0.43), ('s_4', 0.37), ('s_5', -0.43), ('s_6', 0), ('s_5', 0.39)],
    [('s_5', 0.25), ('s_4', 0.42), ('s_6', 0), ('s_6', 0), ('s_0', 0.44), ('s_4', 0.29)],
    [('s_5', 0.21), ('s_1', 0.22), ('s_3', 0.18), ('s_0', 0.29), ('s_1', 0.13), ('s_2', 0.19)],
    [('s_1', 0.48), ('s_5', -0.16), ('s_5', 0.34), ('s_0', 0.22), ('s_2', 0.27), ('s_4', 0.19)],
    [('s_4', 0.15), ('s_0', 0.38), ('s_2', 0.27), ('s_4', -0.24), ('s_1', 0.18), ('s_0', 0.43)],
    [('s_1', 0.31), ('s_5', 0.37), ('s_0', 0.4), ('s_6', 0), ('s_2', 0.32), ('s_1', 0.45)],
    [('s_6', 0), ('s_4', -0.25), ('s_4', 0.46), ('s_4', 0.44), ('s_6', 0), ('s_3', 0.25)],
    [('s_6', 0), ('s_1', 0.21), ('s_5', 0.2), ('s_5', 0.24), ('s_0', 0.43), ('s_0', 0.41)],
    [('s_2', 0.44), ('s_0', 0.26), ('s_6', 0), ('s_1', 0.39), ('s_3', 0.31), ('s_1', 0.28)],
    [('s_0', 0.44), ('s_2', 0.12), ('s_3', 0.4), ('s_2', 0.47), ('s_3', 0.49), ('s_6', 0)],
    [('s_4', 0.38), ('s_1', 0.21), ('s_5', -0.28), ('s_4', 0.43), ('s_3', 0.19), ('s_3', 0.46)],
    [('s_6', 0), ('s_1', 0.22), ('s_2', 0.2), ('s_5', 0.4), ('s_6', 0), ('s_0', 0.16)],
    [('s_4', 0.44), ('s_1', 0.34), ('s_1', 0.28), ('s_0', 0.23), ('s_5', 0.3), ('s_1', 0.2)],
    [('s_3', 0.29), ('s_0', 0.43), ('s_2', 0.23), ('s_6', 0), ('s_5', 0.47), ('s_5', 0.46)],
    [('s_6', 0), ('s_2', 0.26), ('s_1', 0.22), ('s_3', 0.3), ('s_4', 0.5), ('s_1', 0.21)],
    [('s_5', 0.39), ('s_4', 0.46), ('s_2', 0.46), ('s_0', 0.33), ('s_3', 0.17), ('s_6', 0)],
    [('s_5', 0.19), ('s_1', 0.24), ('s_5', 0.3), ('s_1', 0.25), ('s_1', 0.14), ('s_2', 0.4)],
    [('s_5', 0.23), ('s_5', 0.31), ('s_6', 0), ('s_3', 0.44), ('s_0', 0.31), ('s_2', 0.42)],
    [('s_0', 0.21), ('s_1', 0.38), ('s_0', 0.3), ('s_0', 0.39), ('s_1', 0.12), ('s_1', 0.3)]
]

S = {'s_0': 0, 's_1': 1, 's_2': 2, 's_3': 3, 's_4': 4, 's_5': 5, 's_6': 6}
wjr = [1, 0.1622, 0.3964, 0.5946, 0.2973, 0.5135]
theta = 10


def NS(S, s, theta):
    '''
    Definition 2.3 ([44]). Let 𝑆 be a linguistic terem set. The 2−tuplenumerical scale
    𝑁𝑆 ∶ 𝑆 × [−0.5, 0.5) → R is defined as:
    :param S:定义的二元语言属于集
    :param s:语言评价值
    :param theta:二元语言属于评价值
    :return:NS值
    '''
    # 计算公式
    # print('s',s)
    # print(f"s_{int(s.split('_')[1]) + 1}")
    if theta >= 0 and f"s_{int(s.split('_')[1]) + 1}" in S:
        ns = S[s] + theta * (S[f"s_{int(s.split('_')[1]) + 1}"] - S[s])
    else:
        ns = S[s] + theta * (S[s] - S[f"s_{int(s.split('_')[1]) - 1}"])
    return ns


# 计算TODIM中的相对重要度
pha = []
# 计算任意两个学习者在第j个评价指标下的评价值之间的相对占优度。
for j in range(len(dm[0])):  # 第j个评价指标
    phaj_ia = []  # 第j个评价指标下方案i相对于方案a的相对占优度
    for item1 in dm:  # 取出第i个评价指标
        result_ia = []  # 方案i相对于方案a的相对占优度
        for item2 in dm:  # 取出第a个评价指标
            # 计算公式
            if NS(S, item1[j][0], item1[j][1]) > NS(S, item2[j][0], item2[j][1]):
                res = ((wjr[j] / sum(wjr)) * (NS(S, item1[j][0], item1[j][1]) - NS(S, item2[j][0], item2[j][1]))) ** (
                    0.5)
            elif NS(S, item1[j][0], item1[j][1]) == NS(S, item2[j][0], item2[j][1]):
                res = 0
            else:
                res = -(1 / theta) * ((sum(wjr) / wjr[j]) * (
                        NS(S, item2[j][0], item2[j][1]) - NS(S, item1[j][0], item1[j][1]))) ** (
                          0.5)
            result_ia.append(res)
        phaj_ia.append(result_ia)
    pha.append(phaj_ia)

# 计算总体相对占优度，得到一个MXN的矩阵
Q_ij = []
for itemj in pha:
    Ai = []
    for itemA in itemj:
        A = sum(itemA)
        Ai.append(round(A, 3))
    Q_ij.append(Ai)

d = np.asarray(Q_ij).T.tolist()
cw = [0.3374, 0.0547, 0.1337, 0.2006, 0.1003, 0.1733]


# print(np.asarray(d))

# step3.2 计算比率系统的结果
def ratio_system(d, cw, p):
    '''
    计算比率系统下的决策结果和排序
    :param d: 标准化的决策似然矩阵
    :param cw: 综合权重
    :param p: 成本型准则的开始位置
    :return: 决策结果及排序值
    '''
    rs = []
    rs1 = []
    for r in range(len(d)):  # 从标准化的决策矩阵中取出第r个方案
        wdv = []
        for dv, w in zip(d[r], cw):  # 取出第r个方案的每个评价值及其对应权重
            wdv.append(dv * w)
        result = sum(wdv[:p]) - sum(wdv[p:])
        rs.append(('I' + str(r + 1), round(result, 3)))
        rs1.append(round(result, 3))
    sorted_rs = sorted(rs, key=lambda x: x[1], reverse=True)  # 对评价结果排序
    return rs1, rs, sorted_rs


rs1, rs, srs = ratio_system(d, cw, 7)
print('比率系统方法下的决策结果和排序：\n', srs)
print("rs：\n", rs1)


# step3.3 计算参考点方法的结果
def ref_point(d, cw, p):
    '''
    计算参考点方法的结果
    :param d: 标准化后的似然决策矩阵
    :param cw: 综合权重
    :param p: 成本型准则的位置
    :return: 参考点方法下的决策值和排序结果
    '''
    rp = []
    # 计算参考点
    for i in range(len(np.asarray(d).T.tolist())):
        if i < p:
            rp.append(max(np.asarray(d).T.tolist()[i]))
        else:
            rp.append(min(np.asarray(d).T.tolist()[i]))
    # 计算距离
    u = []
    u1 = []
    for i in range(len(d)):
        dis = []
        for j in range(len(d[i])):
            dis.append(abs(cw[j] * rp[j] - cw[j] * d[i][j]))
        u.append(('I' + str(i + 1), round(max(dis), 3)))
        u1.append(round(max(dis), 3))
    sorted_u = sorted(u, key=lambda x: x[1])  # 对评价结果排序
    return u1, u, sorted_u


u1, u, su = ref_point(d, cw, 7)
print('参考点方法下的决策结果与排序：\n', su)
print("u：\n", u1)


# step3.4 计算完全乘方法的结果
def full_multiplicative(d, cw, p):
    '''
    计算比率系统下的决策结果和排序
    :param d: 标准化的决策似然矩阵
    :param cw: 综合权重
    :param p: 成本型准则的开始位置
    :return: 决策结果及排序值
    '''
    # 获取参考点
    dmin = []
    for item in np.asarray(d).T.tolist():
        dmin.append(min(item))
    # print(dmin)
    # 进行完全乘排序
    fm = []
    fm1 = []
    for r in range(len(d)):  # 从标准化的决策矩阵中取出第r个方案
        wdv = []
        for dv, dmi, w in zip(d[r], dmin, cw):  # 取出第r个方案的每个评价值及其对应权重
            wdv.append((dv - dmi + 1) ** w)
            # wdv.append((dv - dmi + 0.000001) ** w)
        b = 1
        for item in wdv[:p]:
            b *= item
        # print("b", b)
        c = 1
        for item in wdv[p:]:
            c *= item
        result = b / c
        # print("c", c)
        # print("a",result)
        fm.append(('I' + str(r + 1), round(result, 3)))
        fm1.append(round(result, 3))
    sorted_fm = sorted(fm, key=lambda x: x[1], reverse=True)  # 对评价结果排序
    return fm1, fm, sorted_fm


f1, f, sf = full_multiplicative(d, cw, 7)
print('完全乘方法下的决策结果与排序：\n', sf)
print("f：\n", f1)


def rank_result(data, type):
    '''
    排名方法
    :param data:结果列表
    :param type: 排序类型，1表示降序，0表示升序
    :return:排名列表
    '''
    import pandas as pd
    # 创建DataFrame
    df = pd.DataFrame({'Value': data})
    # 按降序排名
    if type == 1:
        df['Rank'] = df['Value'].rank(ascending=False).astype(int)
    # 按升序排名
    elif type == 0:
        df['Rank'] = df['Value'].rank(ascending=True).astype(int)
    # 提取排名列表
    ranked_list = df['Rank'].tolist()
    return ranked_list


# Borda规则计算
rankrs = rank_result(rs1, 1)
ranku = rank_result(u1, 0)
rankf = rank_result(f1, 1)

dv = [rs1, u1, f1]
rank = [rankrs, ranku, rankf]


def stand(param):
    '''
    对三个方法下的评价值进行标准化
    :param param: 每个方法下的决策值，一维列表
    :return: 标准化的决策值，一维列表
    '''
    sum2 = 0
    for item in param:
        sum2 += item ** 2
    standr = []
    for item in param:
        standr.append(item / (sum2 ** (1 / 2)))
    return standr



def stand1(param):
    '''
    对评价值先按最小值平移，再做欧式归一化（与 src/todim_multimoora/borda.py 一致）
    :param param: 每个方法下的决策值，一维列表
    :return: 标准化的决策值，一维列表
    '''
    minimum = min(param)
    sum2 = 0
    for item in param:
        sum2 += (item - minimum) ** 2
    standr = []
    for item in param:
        standr.append((item - minimum) / (sum2 ** (1 / 2)))
    return standr
def borda(dv: list, rank: list):
    '''
    计算基于Borda规则综合得到的综合评价值
    :param dv: 决策值，列表
    :param rank: 排名列表
    :return: borda综合结果，列表
    '''
    rs = stand1(dv[0])
    u = stand(dv[1])
    f = stand(dv[2])
    IBM = []
    IBM1 = []
    for l in range(len(rs)):
        result = rs[l] * (len(rs) - rank[0][l] + 1) / (len(rs) * (len(rs) + 1) / 2) - u[l] * (rank[1][l]) / (
                len(u) * (len(u) + 1) / 2) + f[l] * (len(f) - rank[2][l] + 1) / (len(f) * (len(f) + 1) / 2)
        IBM1.append(round(result, 3))
        IBM.append(('I' + str(l + 1), round(result, 3)))
    sorted_B = sorted(IBM, key=lambda x: x[1], reverse=True)  # 对评价结果排序
    return IBM1, IBM, sorted_B


b1, b, sb = borda(dv, rank)

print('Brda综合评价结果：\n', sb)
print('Brda值：\n', b1)
print("方案排名：\n", rank_result(b1, 1))


def classify_sate(cls, clp):
    '''
    根据方案的贴近度和边界的贴近度对方案进行分类
    :param cld: 方案评估值，一维列表
    :param clp: 分类基数，一维列表
    :return: 排序和分类结果
    '''
    # 对方案贴近度进行预处理，将方案与贴近度进行一一对应
    pre_cls = []
    for i in range(len(cls)):
        pre_cls.append(('Stud' + str(i + 1), cls[i]))
    # 这里假设 clp 的值作为分类标准
    clp_thresholds = clp
    # 这里假设根据 clp 的值分成多个类别
    classified_schemes = {'S' + str(len(clp_thresholds) - i): [] for i in range(len(clp_thresholds))}
    for i in range(len(pre_cls)):
        for j, threshold in enumerate(clp_thresholds, 1):
            if pre_cls[i][1] <= threshold:
                # print('S' + str(j))
                classified_schemes['S' + str(j)].append(pre_cls[i])
                break
    # 返回排序和分类结果
    return classified_schemes


def classfy_rule01(l, result):
    '''
    分类规则1，基于类别数的分类
    :param l:类别数，int类型
    :return:分类边界，一维列表
    '''
    cb = []
    for i in range(l):
        if i + 1 < l:
            cb.append(round(((l - (i + 1)) / l) * result, 3))
        else:
            continue
    return cb


def ClassifyFunction(l, evaluresult):
    '''
    基于类的分类方法
    :param l: 分的类别数
    :param evaluresult: 评价值，一维列表
    :return: 分类结果
    '''
    clp = classfy_rule01(l, max(evaluresult))
    pcld = sorted(clp, reverse=False)
    pcld.append(max(evaluresult))
    classfy = classify_sate(evaluresult, pcld)
    print('rule1', pcld)
    print(classfy)


ClassifyFunction(7, b1)


