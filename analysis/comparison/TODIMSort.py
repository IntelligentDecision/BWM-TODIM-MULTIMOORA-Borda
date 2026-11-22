import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Union, Optional
import warnings


class TODIMSort:
    """
    TODIMSort: 基于TODIM方法的多标准决策排序方法

    该方法考虑了决策者的心理行为，基于前景理论，用于将备选方案分配到预定义的有序类别中。

    参数:
    --------
    criteria_weights : list或array-like
        标准权重向量
    theta : float, 默认1.0
        损失厌恶系数，θ > 0
        θ < 1: 风险厌恶
        θ = 1: 风险中性
        θ > 1: 风险寻求
    profile_type : str, 默认'limiting'
        轮廓类型，'limiting'(限制轮廓)或'central'(中心轮廓)
    criterion_types : list, 默认None
        标准类型列表，'benefit'(受益型)或'cost'(成本型)
        如果为None，默认所有标准都是受益型
    """

    def __init__(self, criteria_weights: List[float], theta: float = 1.0,
                 profile_type: str = 'limiting', criterion_types: Optional[List[str]] = None):
        self.criteria_weights = np.array(criteria_weights)
        self.theta = theta
        self.profile_type = profile_type.lower()
        self.n_criteria = len(criteria_weights)

        # 验证输入
        if not np.isclose(sum(criteria_weights), 1.0, rtol=1e-10):
            warnings.warn("标准权重总和不等于1，将进行归一化处理")
            self.criteria_weights = self.criteria_weights / sum(self.criteria_weights)

        if theta <= 0:
            raise ValueError("theta必须大于0")

        if self.profile_type not in ['limiting', 'central']:
            raise ValueError("profile_type必须是'limiting'或'central'")

        # 设置标准类型
        if criterion_types is None:
            self.criterion_types = ['benefit'] * self.n_criteria
        else:
            if len(criterion_types) != self.n_criteria:
                raise ValueError("criterion_types长度必须与criteria_weights相同")
            self.criterion_types = criterion_types

        # 计算相对权重
        self.reference_criterion = np.argmax(self.criteria_weights)
        self.relative_weights = self.criteria_weights / self.criteria_weights[self.reference_criterion]

    def normalize_matrix(self, matrix: np.ndarray) -> np.ndarray:
        """
        标准化决策矩阵

        参数:
        --------
        matrix : numpy.ndarray
            决策矩阵，形状为(n_alternatives, n_criteria)

        返回:
        --------
        numpy.ndarray : 标准化后的矩阵
        """
        normalized = np.zeros_like(matrix)

        for j in range(matrix.shape[1]):
            max_val = np.max(matrix[:, j])
            if max_val != 0:
                normalized[:, j] = matrix[:, j] / max_val
            else:
                normalized[:, j] = matrix[:, j]

        return normalized

    def calculate_local_dominance(self, alternative_i: np.ndarray,
                                  alternative_k: np.ndarray,
                                  criterion_idx: int) -> float:
        """
        计算局部支配度

        参数:
        --------
        alternative_i : numpy.ndarray
            备选方案i的标准化评分
        alternative_k : numpy.ndarray
            备选方案k的标准化评分
        criterion_idx : int
            标准索引

        返回:
        --------
        float : 局部支配度
        """
        diff = alternative_i[criterion_idx] - alternative_k[criterion_idx]
        wnr = self.relative_weights[criterion_idx]
        sum_wnr = np.sum(self.relative_weights)
        criterion_type = self.criterion_types[criterion_idx]

        if criterion_type == 'benefit':
            if diff >= 0:
                return np.sqrt(diff * wnr / sum_wnr)
            else:
                return -1 / self.theta * np.sqrt((-diff) * sum_wnr / wnr)
        else:  # cost criterion
            if diff < 0:
                return np.sqrt((-diff) * wnr / sum_wnr)
            else:
                return -1 / self.theta * np.sqrt(diff * sum_wnr / wnr)

    def calculate_dominance_degree(self, alternative_i: np.ndarray,
                                   alternative_k: np.ndarray) -> float:
        """
        计算支配度

        参数:
        --------
        alternative_i : numpy.ndarray
            备选方案i的标准化评分
        alternative_k : numpy.ndarray
            备选方案k的标准化评分

        返回:
        --------
        float : 支配度
        """
        dominance = 0.0
        for j in range(self.n_criteria):
            dominance += self.calculate_local_dominance(alternative_i, alternative_k, j)
        return dominance

    def calculate_global_dominance(self, normalized_alternatives: np.ndarray,
                                   normalized_profiles: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算全局支配度

        参数:
        --------
        normalized_alternatives : numpy.ndarray
            标准化的备选方案矩阵
        normalized_profiles : numpy.ndarray
            标准化的轮廓矩阵

        返回:
        --------
        tuple : (备选方案的全局支配度, 轮廓的全局支配度)
        """
        n_alternatives = normalized_alternatives.shape[0]
        n_profiles = normalized_profiles.shape[0]

        # 计算备选方案对其他备选方案和轮廓的支配度
        alt_dominances = np.zeros(n_alternatives)

        for i in range(n_alternatives):
            total_dominance = 0.0

            # 对其他备选方案的支配度
            for k in range(n_alternatives):
                if i != k:
                    total_dominance += self.calculate_dominance_degree(
                        normalized_alternatives[i], normalized_alternatives[k])

            # 对轮廓的支配度
            for p in range(n_profiles):
                total_dominance += self.calculate_dominance_degree(
                    normalized_alternatives[i], normalized_profiles[p])

            alt_dominances[i] = total_dominance

        # 计算轮廓对备选方案的支配度
        profile_dominances = np.zeros(n_profiles)

        for p in range(n_profiles):
            total_dominance = 0.0

            for i in range(n_alternatives):
                total_dominance += self.calculate_dominance_degree(
                    normalized_profiles[p], normalized_alternatives[i])

            profile_dominances[p] = total_dominance

        # 归一化到[0,1]范围
        if len(alt_dominances) > 0:
            min_alt = np.min(alt_dominances)
            max_alt = np.max(alt_dominances)
            if max_alt != min_alt:
                alt_dominances = (alt_dominances - min_alt) / (max_alt - min_alt)
            else:
                alt_dominances = np.ones_like(alt_dominances) * 0.5

        if len(profile_dominances) > 0:
            min_prof = np.min(profile_dominances)
            max_prof = np.max(profile_dominances)
            if max_prof != min_prof:
                profile_dominances = (profile_dominances - min_prof) / (max_prof - min_prof)
            else:
                profile_dominances = np.ones_like(profile_dominances) * 0.5

        return alt_dominances, profile_dominances

    def assign_to_classes_limiting(self, alt_dominances: np.ndarray,
                                   profile_dominances: np.ndarray) -> np.ndarray:
        """
        使用限制轮廓进行类别分配

        参数:
        --------
        alt_dominances : numpy.ndarray
            备选方案的全局支配度
        profile_dominances : numpy.ndarray
            轮廓的全局支配度

        返回:
        --------
        numpy.ndarray : 类别分配结果（从1开始）
        """
        n_alternatives = len(alt_dominances)
        n_classes = len(profile_dominances) + 1
        assignments = np.zeros(n_alternatives, dtype=int)

        # 对轮廓按支配度降序排序
        sorted_profiles = np.sort(profile_dominances)[::-1]

        for i in range(n_alternatives):
            eta_i = alt_dominances[i]
            assigned = False

            # 检查是否属于最好的类别
            if len(sorted_profiles) > 0 and eta_i >= sorted_profiles[0]:
                assignments[i] = 1
                assigned = True

            # 检查中间类别
            if not assigned:
                for c in range(1, len(sorted_profiles)):
                    if eta_i >= sorted_profiles[c]:
                        assignments[i] = c + 1
                        assigned = True
                        break

            # 分配到最差的类别
            if not assigned:
                assignments[i] = n_classes

        return assignments

    def assign_to_classes_central(self, alt_dominances: np.ndarray,
                                  profile_dominances: np.ndarray) -> np.ndarray:
        """
        使用中心轮廓进行类别分配

        参数:
        --------
        alt_dominances : numpy.ndarray
            备选方案的全局支配度
        profile_dominances : numpy.ndarray
            轮廓的全局支配度

        返回:
        --------
        numpy.ndarray : 类别分配结果（从1开始）
        """
        n_alternatives = len(alt_dominances)
        n_classes = len(profile_dominances)
        assignments = np.zeros(n_alternatives, dtype=int)

        for i in range(n_alternatives):
            eta_i = alt_dominances[i]

            # 找到距离最近的轮廓
            distances = np.abs(profile_dominances - eta_i)
            closest_profile = np.argmin(distances)

            assignments[i] = closest_profile + 1

        return assignments

    def sort_alternatives(self, alternatives: np.ndarray,
                          profiles: np.ndarray) -> Dict:
        """
        对备选方案进行排序分类

        参数:
        --------
        alternatives : numpy.ndarray
            备选方案矩阵，形状为(n_alternatives, n_criteria)
        profiles : numpy.ndarray
            轮廓矩阵，形状为(n_profiles, n_criteria)

        返回:
        --------
        dict : 包含排序结果的字典
        """
        # 验证输入维度
        if alternatives.shape[1] != self.n_criteria:
            raise ValueError(f"备选方案矩阵的列数({alternatives.shape[1]})与标准数量({self.n_criteria})不匹配")

        if profiles.shape[1] != self.n_criteria:
            raise ValueError(f"轮廓矩阵的列数({profiles.shape[1]})与标准数量({self.n_criteria})不匹配")

        # 标准化
        combined_matrix = np.vstack([alternatives, profiles])
        normalized_combined = self.normalize_matrix(combined_matrix)

        n_alternatives = alternatives.shape[0]
        normalized_alternatives = normalized_combined[:n_alternatives]
        normalized_profiles = normalized_combined[n_alternatives:]

        # 计算全局支配度
        alt_dominances, profile_dominances = self.calculate_global_dominance(
            normalized_alternatives, normalized_profiles)

        # 进行类别分配
        if self.profile_type == 'limiting':
            assignments = self.assign_to_classes_limiting(alt_dominances, profile_dominances)
        else:  # central
            assignments = self.assign_to_classes_central(alt_dominances, profile_dominances)

        # 创建结果字典
        results = {
            'assignments': assignments,
            'alternative_dominances': alt_dominances,
            'profile_dominances': profile_dominances,
            'normalized_alternatives': normalized_alternatives,
            'normalized_profiles': normalized_profiles,
            # 每个方案的名次（rank 1 = 支配度最高）。argsort 返回的是排序后的
            # 下标顺序，需反转映射回原始方案顺序，否则排名列是错的。
            'ranking': np.empty(len(alt_dominances), dtype=int)
        }
        _order = np.argsort(-alt_dominances)
        results['ranking'][_order] = np.arange(1, len(alt_dominances) + 1)

        return results

    def sensitivity_analysis(self, alternatives: np.ndarray, profiles: np.ndarray,
                             theta_values: List[float] = [0.01, 0.1, 1.0, 10.0, 100.0]) -> Dict:
        """
        敏感性分析：分析不同θ值对结果的影响

        参数:
        --------
        alternatives : numpy.ndarray
            备选方案矩阵
        profiles : numpy.ndarray
            轮廓矩阵
        theta_values : list
            要测试的θ值列表

        返回:
        --------
        dict : 敏感性分析结果
        """
        original_theta = self.theta
        sensitivity_results = {}

        for theta in theta_values:
            self.theta = theta
            result = self.sort_alternatives(alternatives, profiles)
            sensitivity_results[theta] = result

        # 恢复原始θ值
        self.theta = original_theta

        return sensitivity_results


# # 示例使用和测试函数
# def example_usage():
#     """
#     示例：使用TODIMSort方法进行排序分类
#     """
#     print("=== TODIMSort方法示例 ===\n")
#
#     # 设置随机种子以获得可重现的结果
#     np.random.seed(42)
#
#     # 定义标准权重
#     criteria_weights = [0.3374, 0.0547, 0.1337, 0.2006, 0.1003, 0.1733]  # 6个标准
#
#     # 创建TODIMSort实例
#     todimsort = TODIMSort(
#         criteria_weights=criteria_weights,
#         theta=1.0,  # 风险中性
#         profile_type='limiting'
#     )
#
#     # 生成示例数据：10个备选方案
#     n_alternatives = 10
#     n_criteria = len(criteria_weights)
#     alternatives = np.random.rand(n_alternatives, n_criteria) * 100
#
#     # 定义限制轮廓（2个轮廓，对应3个类别）
#     profiles = np.array([
#         [61.6, 60.0, 60.1, 60.6, 60.1, 60.6],  # 轮廓1（Class 1和Class 2之间）
#         [39.5, 38.85, 39.0, 38.8, 40.0, 37.5]  # 轮廓2（Class 2和Class 3之间）
#     ])
#
#     print("标准权重:", criteria_weights)
#     print("损失厌恶系数 θ:", todimsort.theta)
#     print("轮廓类型:", todimsort.profile_type)
#     print()
#
#     # 进行排序分类
#     results = todimsort.sort_alternatives(alternatives, profiles)
#
#     print("=== 排序结果 ===")
#     for i in range(len(results['assignments'])):
#         print(f"备选方案 {i + 1}: 类别 {results['assignments'][i]}, "
#               f"支配度 {results['alternative_dominances'][i]:.4f}, "
#               f"排名 {results['ranking'][i]}")
#
#     print(f"\n轮廓支配度: {results['profile_dominances']}")
#
#     # 统计各类别的备选方案数量
#     unique_classes, counts = np.unique(results['assignments'], return_counts=True)
#     print(f"\n各类别分布:")
#     for cls, count in zip(unique_classes, counts):
#         print(f"类别 {cls}: {count} 个备选方案")
#
#     # 敏感性分析
#     print("\n=== 敏感性分析 ===")
#     sensitivity_results = todimsort.sensitivity_analysis(alternatives, profiles)
#
#     for theta, result in sensitivity_results.items():
#         unique_classes, counts = np.unique(result['assignments'], return_counts=True)
#         print(f"θ = {theta}: 类别分布 {dict(zip(unique_classes, counts))}")
#
#
# def test_with_paper_example():
#     """
#     使用论文中的国家风险分类示例进行测试
#     """
#     print("\n=== 论文示例：国家风险分类 ===\n")
#
#     # 论文中的标准权重
#     criteria_weights = [0.2000, 0.2500, 0.2000, 0.1000, 0.1500, 0.1000]
#
#     # 创建TODIMSort实例
#     todimsort = TODIMSort(
#         criteria_weights=criteria_weights,
#         theta=1.0,
#         profile_type='limiting'
#     )
#
#     # 论文中的限制轮廓
#     limiting_profiles = np.array([
#         [61.60, 60.00, 60.10, 60.60, 60.10, 60.60],  # lp1
#         [39.50, 38.85, 39.00, 38.80, 40.00, 37.50]  # lp2
#     ])
#
#     # 一些示例国家数据（简化版）
#     countries = np.array([
#         [95.0, 90.0, 95.0, 90.0, 95.0, 90.0],  # 高风险等级国家
#         [75.0, 70.0, 75.0, 70.0, 75.0, 70.0],  # 中等风险等级国家
#         [50.0, 50.0, 50.0, 50.0, 50.0, 50.0],  # 中等风险等级国家
#         [25.0, 25.0, 25.0, 25.0, 25.0, 25.0],  # 低风险等级国家
#         [10.0, 10.0, 10.0, 10.0, 10.0, 10.0],  # 低风险等级国家
#     ])
#
#     country_names = ["Country A", "Country B", "Country C", "Country D", "Country E"]
#
#     # 进行分类
#     results = todimsort.sort_alternatives(countries, limiting_profiles)
#
#     print("国家风险分类结果:")
#     class_labels = {1: "低风险", 2: "中等风险", 3: "高风险"}
#
#     for i, name in enumerate(country_names):
#         class_num = results['assignments'][i]
#         class_label = class_labels.get(class_num, f"类别{class_num}")
#         print(f"{name}: {class_label} (支配度: {results['alternative_dominances'][i]:.4f})")
#
#     # 测试不同θ值的影响
#     print(f"\n不同θ值对分类结果的影响:")
#     theta_values = [0.01, 0.1, 1.0, 10.0, 100.0]
#
#     for theta in theta_values:
#         todimsort.theta = theta
#         result = todimsort.sort_alternatives(countries, limiting_profiles)
#         assignments = result['assignments']
#
#         risk_distribution = {}
#         for assignment in assignments:
#             label = class_labels.get(assignment, f"类别{assignment}")
#             risk_distribution[label] = risk_distribution.get(label, 0) + 1
#
#         print(f"θ = {theta}: {risk_distribution}")


if __name__ == "__main__":
    # 运行示例
    # example_usage()
    # test_with_paper_example()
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


    DM = []
    for item in dm:
        itemM = []
        for item2 in item:
            itemM.append(NS(S, item2[0], item2[1]))
        DM.append(itemM)
    print(DM)
    criteria_weights = [0.3374, 0.0547, 0.1337, 0.2006, 0.1003, 0.1733]
    todimsort = TODIMSort(
        criteria_weights=criteria_weights,
        theta=2.0,  # 风险中性
        profile_type='limiting'
    )
    limiting_profiles = np.array([
        [0.9, 0.9, 0.9, 0.9, 0.9, 0.9],  # lp1
        [0.75, 0.75, 0.75, 0.75, 0.75, 0.75],  # lp2
        [0.6, 0.6, 0.6, 0.6, 0.6, 0.6],  # lp3
        [0.45, 0.45, 0.45, 0.45, 0.45, 0.45],  # lp4
        [0.3, 0.3, 0.3, 0.3, 0.3, 0.3],  # lp5
        [0.15, 0.15, 0.15, 0.15, 0.15, 0.15],  # lp6
        [0, 0, 0, 0, 0, 0]  # lp7
    ])
    results = todimsort.sort_alternatives(np.array(DM), limiting_profiles)
    print("=== 排序结果 ===")
    for i in range(len(results['assignments'])):
        print(f"备选方案 {i + 1}: 类别 {results['assignments'][i]}, "
              f"支配度 {results['alternative_dominances'][i]:.4f}, "
              f"排名 {results['ranking'][i]}")
    print(f"\n轮廓支配度: {results['profile_dominances']}")
