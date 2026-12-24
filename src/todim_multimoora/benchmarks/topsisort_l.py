"""TOPSISort-L benchmark helpers used by the standalone manuscript protocol.

This module contains the three rules from the supplied TOPSISort-L implementation.
Its historical standalone example works from the normalized dominance matrix and
keeps the original three-decimal stage rounding.  That protocol is what the
manuscript's Figures 8-9 and comparative paragraph use; it is intentionally
separate from the core TODIM-MULTIMOORA pipeline.
"""

import copy
import numpy as np


def data_prepare(R, minR: list):
    '''
    进行标准化处理
    :param R: 标准化矩阵
    :param minR: 负向指标的位置，以列表的形式传入
    :return:标准化后的矩阵
    '''
    n, m = R.shape
    MinMaxR = np.zeros_like(R)
    for i in range(n):
        for j in range(m):
            if j in minR:
                MinMaxR[i, j] = round((np.max(R[:, j]) - R[i, j]) / (np.max(R[:, j]) - np.min(R[:, j])), 3)
            else:
                MinMaxR[i, j] = round((R[i, j] - np.min(R[:, j])) / (np.max(R[:, j]) - np.min(R[:, j])), 3)
    return MinMaxR


def weighted_dm(dm, w):
    '''
    计算加权后的标准化评价矩阵
    :param ndm: 标准化后的评价矩阵，四维矩阵
    :param w: 权重，一维列表
    :return: 加权后的标准化评价矩阵
    '''
    wndm = []  # 用于存储加权后的标准化决策矩阵
    for solution in dm:  # 取出每一个待评估方案
        nsolu = []
        for i in range(len(solution)):  # 重每一个待评估方案中取出第i个准则下的评估值
            d = solution[i] * w[i]
            nsolu.append(round(d, 3))
        wndm.append(nsolu)
    return wndm


def Determination_ideal_solutions(Ldm):
    '''
    确定正负理想解
    :param Ldm:用似然值表示的似然矩阵
    :return: 正负理想解列表
    '''
    TLdm = np.asarray(Ldm).T.tolist()  # 将似然评估矩阵转为矩阵，然后再转为列表方便后续求各评估准则下的正负理想解
    pis = []
    nis = []
    for item in TLdm:
        pis.append(max(item))
        nis.append(min(item))
    return pis, nis


def Distance_to_ideal_solutions(ldm, pis, nis):
    '''
    计算各方案到正负理想解的距离
    :param ldm: 使用似然值表示的似然矩阵，二维列表（可转换为矩阵）
    :param pis: 正理想解，一维列表
    :param nis: 负理想解，一维列表
    :return: 正负理想解下的距离，两个一维列表
    '''
    dpis = []  # 正理想解欧氏距离列表
    dnis = []  # 负理想解欧氏距离列表
    for solu in ldm:  # 取出每一个方案下的所有似然值
        dp = 0  # 初始化正理想解距离
        dn = 0  # 初始化负理想解距离
        for i in range(len(solu)):
            dp += (solu[i] - pis[i]) ** 2  # 距离计算公式
            dn += (solu[i] - nis[i]) ** 2
        dpis.append(round((dp ** (1 / 2)), 3))
        dnis.append(round(dn ** (1 / 2), 3))
    return dpis, dnis


def split_list_at(input_list, split_position):
    '''
    将一个列表按照制定位置进行分割
    :param input_list: 待分割列表，一维列表
    :param split_position: 分割位置，int类型
    :return: 分割后的两个列表，均为一维列表
    '''
    # 切片操作将前split_position个元素作为第一个列表，后面的元素作为第二个列表
    list1 = input_list[:split_position]
    list2 = input_list[split_position:]
    return list1, list2


def calculate_closeness_index(dpis, dnis):
    '''
    计算贴近度指数
    :param dpis:正理想解下的距离
    :param dnis: 负理想解下的距离
    :return: 贴近度指数，一维列表
    '''
    cli = []
    for i in range(len(dpis)):
        cli.append(round(dnis[i] / (dpis[i] + dnis[i]), 3))
    return cli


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


def classfy_rule01(l):
    '''
    分类规则1，基于类别数的分类
    :param l:类别数，int类型
    :return:分类边界，一维列表
    '''
    cb = []
    for i in range(l):
        if i + 1 < l:
            cb.append(round(((l - (i + 1)) / l), 3))
        else:
            continue
    return cb


def classfy_rule02(pis, nis, l):
    '''
    分类规则2，基于正负理想解之间的距离分类
    :param pis: 正理想解，一维列表
    :param nis: 负理想解，一维列表
    :param l: 分类数
    :return: 分类边界，一维列表，l-1个元素
    '''
    dpn = 0  # 初始化距离
    for i in range(len(pis)):
        dpn += (pis[i] - nis[i]) ** 2
    dpn = round((dpn ** (1 / 2)), 3)
    # print('dpn', dpn)
    cb = []
    for i in range(l):
        if i + 1 < l:
            cb.append(round((i + 1) * dpn / l, 3))
        else:
            continue
    return cb, dpn


def classfy_rule03(pis, nis, l):
    '''
    分类规则3，基于正负理想解之间的距离分类,但是分类规则有别与规则2
    :param pis: 正理想解，一维列表
    :param nis: 负理想解，一维列表
    :param l: 分类数
    :return: 分类边界，一维列表，l-1个元素
    '''
    dpn = 0  # 初始化距离
    for i in range(len(pis)):
        dpn += (pis[i] - nis[i]) ** 2
    dpn = round((dpn ** (1 / 2)), 3)
    # print('dpn', dpn)
    cb = []
    for i in range(l):
        if i + 1 < l:
            cb.append(round((l - i - 1) * dpn / l, 3))
        else:
            continue
    return cb, dpn


def TOPSISort_L(dm, w, l):
    '''
    TOPSISort-L: An extended likelihood-based interval-valued intuitionistic
     fuzzy TOPSIS-sort method and its application to multi-criteria group decision-making
    :param hdm: 所有专家组成的评估矩阵
    :param pdm: 分类边界矩阵
    :param w: 每个准则的权重
    :param pos: 利益型准则所处的位置
    :param split_position: 分割一维列表的分割位置
    :param l: 分的类别
    :return: 暂时没有
    '''
    # Step 2. Establishing decision matrix
    wdm = weighted_dm(dm, w)
    # Step 5. Determination of ideal solutions
    pis, nis = Determination_ideal_solutions(wdm)
    # Step 6. Distance to ideal solutions
    dp, dn = Distance_to_ideal_solutions(wdm, pis, nis)
    print('正理想解距离：\n', dp)
    print('负理想解距离：\n', dn)
    # Step 7. Calculation of closeness index and final ranking
    cl = calculate_closeness_index(dp, dn)
    print('close_degree=', cl)
    # Step 8. Classification of alternatives
    # ② based on class k
    clp = classfy_rule01(l)
    pcld = sorted(clp, reverse=False)
    pcld.append(1)
    classfy = classify_sate(cl, pcld)
    print('rule1', pcld)
    print(classfy)
    # ③ based on class k and d(p,n)
    clp, dpn = classfy_rule02(pis, nis, l)
    pcld = sorted(clp, reverse=False)
    pcld.append(dpn)
    classfy = classify_sate(dp, pcld)
    print('dp=', dp)
    print('rule2', pcld)
    print(classfy)
    # ④ based on class k and d(p,n)
    clp, dpn = classfy_rule03(pis, nis, l)
    pcld = sorted(clp, reverse=False)
    pcld.append(dpn)
    print('dn=', dn)
    classfy = classify_sate(dn, pcld)
    print('rule3', pcld)
    print(classfy)



STANDALONE_DOMINANCE = [
    [-13.191, -51.304, -22.613, 8.639, -9.174, 8.133],
    [-16.628, -45.452, -4.210, 1.631, 9.735, 9.227],
    [7.275, 0.249, 10.324, 12.981, -44.214, 1.872],
    [6.513, -28.780, -14.234, -32.656, -34.617, -14.604],
    [-22.292, 3.857, 5.223, -33.871, -22.864, 0.919],
    [-3.099, -47.131, -22.613, -5.450, -33.576, -32.738],
    [-23.699, 7.752, -43.526, 12.981, -22.064, -20.918],
    [14.240, -5.846, -3.110, 0.317, 9.735, -5.941],
    [14.240, -29.441, 3.484, 6.574, -44.501, -33.118],
    [-15.422, -50.296, 10.324, -23.256, -10.944, -23.031],
    [-29.200, -18.160, -12.112, -15.852, -8.580, 13.321],
    [-0.990, -29.441, -0.685, 0.098, -12.594, -4.151],
    [14.240, -28.780, -24.234, 8.136, 9.735, -36.097],
    [-0.288, -26.188, -34.422, -33.616, 3.681, -24.461],
    [-9.171, -45.452, -23.550, 12.981, 5.218, 9.932],
    [14.240, -26.188, -35.315, -9.568, -1.864, -24.193],
    [8.807, 0.923, -20.421, -32.014, -13.049, 13.321],
    [6.117, -28.131, 4.686, -24.585, -34.307, -12.370],
    [6.905, 7.092, 10.324, -8.157, -46.664, -12.028],
    [-30.881, -25.391, -44.823, -31.220, -34.975, -22.635],
]


def run_standalone(dominance=None, weights=None, levels=7):
    """Run the standalone TOPSISort-L rules; return distances, closeness and groups."""
    import numpy as np
    dm = np.asarray(STANDALONE_DOMINANCE if dominance is None else dominance, dtype=float)
    w = [0.3374, 0.0547, 0.1337, 0.2006, 0.1003, 0.1733] if weights is None else list(weights)
    normalized = data_prepare(dm, [7])
    weighted = weighted_dm(normalized, w)
    pis, nis = Determination_ideal_solutions(weighted)
    dp, dn = Distance_to_ideal_solutions(weighted, pis, nis)
    closeness = calculate_closeness_index(dp, dn)
    cuts_c = sorted(classfy_rule01(levels)) + [1.0]
    cuts_p, upper_p = classfy_rule02(pis, nis, levels)
    cuts_n, upper_n = classfy_rule03(pis, nis, levels)
    groups = {
        "closeness": classify_sate(closeness, cuts_c),
        "dtpis": classify_sate(dp, sorted(cuts_p) + [upper_p]),
        "dtnis": classify_sate(dn, sorted(cuts_n) + [upper_n]),
    }
    return {"dp": dp, "dn": dn, "closeness": closeness, "groups": groups}
