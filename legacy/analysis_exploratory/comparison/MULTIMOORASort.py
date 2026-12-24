import numpy as np
import pandas as pd
from typing import List, Dict, Optional


class MultimooraSort:
    """
    MULTIMOORA Sort method implementation.

    注意：
    - profile_limits 仍然参与 MULTIMOORA Sort 的分类判断；
    - 但最终输出表格中的 RR / RefR / MulR / FR 只显示方案内部排名；
    - 因此如果有 20 个方案，输出排名不会超过 20。
    """

    def __init__(
            self,
            decision_matrix: np.ndarray,
            criteria_types: List[str],
            profile_limits: np.ndarray,
            criteria_weights: Optional[List[float]] = None,
            alternative_names: List[str] = None,
            criteria_names: List[str] = None
    ):
        self.decision_matrix = np.array(decision_matrix, dtype=float)
        self.criteria_types = criteria_types
        self.profile_limits = np.array(profile_limits, dtype=float)

        # Optional criteria weights for a common-input comparison.  The
        # original unweighted behavior is preserved by default.
        if criteria_weights is None:
            self.criteria_weights = np.ones(self.decision_matrix.shape[1]) / self.decision_matrix.shape[1]
        else:
            self.criteria_weights = np.asarray(criteria_weights, dtype=float)
            if self.criteria_weights.shape != (self.decision_matrix.shape[1],):
                raise ValueError("criteria_weights must have one value per criterion")
            if np.any(self.criteria_weights < 0) or not np.any(self.criteria_weights > 0):
                raise ValueError("criteria_weights must be non-negative and not all zero")
            self.criteria_weights = self.criteria_weights / self.criteria_weights.sum()

        self.n_alternatives = self.decision_matrix.shape[0]
        self.n_criteria = self.decision_matrix.shape[1]
        self.n_profiles = self.profile_limits.shape[0]

        self.alternative_names = alternative_names or [
            f"Alt_{i + 1}" for i in range(self.n_alternatives)
        ]
        self.criteria_names = criteria_names or [
            f"Crit_{i + 1}" for i in range(self.n_criteria)
        ]

        self._validate_inputs()

        self.normalized_matrix = None
        self.normalized_profiles = None

        self.ratio_scores = None
        self.ratio_profile_scores = None
        self.ratio_ranking = None

        self.reference_scores = None
        self.reference_profile_scores = None
        self.reference_ranking = None

        self.multiplicative_scores = None
        self.multiplicative_profile_scores = None
        self.multiplicative_ranking = None

        self.final_ranking = None
        self.category_assignments = None

    def _validate_inputs(self):
        """Validate input parameters."""
        if self.decision_matrix.ndim != 2:
            raise ValueError("Decision matrix must be a 2D array")

        if self.profile_limits.ndim != 2:
            raise ValueError("Profile limits must be a 2D array")

        if len(self.criteria_types) != self.n_criteria:
            raise ValueError("Number of criteria types must match number of criteria")

        if self.profile_limits.shape[1] != self.n_criteria:
            raise ValueError(
                "Profile limits must have the same number of criteria as decision matrix"
            )

        if not all(ct in ["max", "min"] for ct in self.criteria_types):
            raise ValueError("Criteria types must be 'max' or 'min'")

        if self.criteria_weights.shape != (self.n_criteria,):
            raise ValueError("criteria_weights must have one value per criterion")

        if len(self.alternative_names) != self.n_alternatives:
            raise ValueError(
                "Number of alternative names must match number of alternatives"
            )

        if len(self.criteria_names) != self.n_criteria:
            raise ValueError(
                "Number of criteria names must match number of criteria"
            )

    @staticmethod
    def _rank_values(values: np.ndarray, higher_is_better: bool = True) -> np.ndarray:
        """
        Convert scores to ranks.

        Rank 1 means best.

        并列名次采用 competition ranking：
        例如：1, 2, 2, 4
        """
        values = np.asarray(values, dtype=float)

        if higher_is_better:
            order = np.argsort(-values, kind="mergesort")
        else:
            order = np.argsort(values, kind="mergesort")

        ranks = np.empty(len(values), dtype=int)
        current_rank = 1

        for position, idx in enumerate(order):
            if position > 0:
                previous_idx = order[position - 1]

                if values[idx] != values[previous_idx]:
                    current_rank = position + 1

            ranks[idx] = current_rank

        return ranks

    def normalize_matrix(self) -> np.ndarray:
        """
        Normalize decision matrix and profile limits together.

        Formula:
        X*ij = Xij / sqrt(sum(Xij^2))
        """
        combined_matrix = np.vstack([
            self.decision_matrix,
            self.profile_limits
        ])

        denominators = np.sqrt(np.sum(combined_matrix ** 2, axis=0))
        denominators[denominators == 0] = 1

        normalized_combined = combined_matrix / denominators

        self.normalized_matrix = normalized_combined[:self.n_alternatives]
        self.normalized_profiles = normalized_combined[self.n_alternatives:]

        return self.normalized_matrix

    def ratio_method(self) -> np.ndarray:
        """
        Ratio method of MOORA.

        max criteria: add
        min criteria: subtract
        """
        if self.normalized_matrix is None:
            self.normalize_matrix()

        all_normalized = np.vstack([
            self.normalized_matrix,
            self.normalized_profiles
        ])

        weighted_normalized = all_normalized * self.criteria_weights
        scores = np.zeros(len(all_normalized))

        for j, criteria_type in enumerate(self.criteria_types):
            if criteria_type == "max":
                scores += weighted_normalized[:, j]
            else:
                scores -= weighted_normalized[:, j]

        ranking = self._rank_values(scores, higher_is_better=True)

        self.ratio_scores = scores[:self.n_alternatives]
        self.ratio_profile_scores = scores[self.n_alternatives:]
        self.ratio_ranking = ranking

        return scores

    def reference_point_method(self) -> np.ndarray:
        """
        Reference point method of MOORA.

        Formula:
        min max |Rj - X*ij|

        max criteria: Rj = max value
        min criteria: Rj = min value
        """
        if self.normalized_matrix is None:
            self.normalize_matrix()

        all_normalized = np.vstack([
            self.normalized_matrix,
            self.normalized_profiles
        ])

        reference_points = np.zeros(self.n_criteria)

        for j, criteria_type in enumerate(self.criteria_types):
            if criteria_type == "max":
                reference_points[j] = np.max(all_normalized[:, j])
            else:
                reference_points[j] = np.min(all_normalized[:, j])

        deviations = np.abs(all_normalized - reference_points) * self.criteria_weights
        max_deviations = np.max(deviations, axis=1)

        ranking = self._rank_values(max_deviations, higher_is_better=False)

        self.reference_scores = max_deviations[:self.n_alternatives]
        self.reference_profile_scores = max_deviations[self.n_alternatives:]
        self.reference_ranking = ranking

        return max_deviations

    def multiplicative_method(self) -> np.ndarray:
        """
        Full multiplicative form of MOORA.

        Ui = Ai / Bi

        Ai = product of max criteria
        Bi = product of min criteria
        """
        if self.normalized_matrix is None:
            self.normalize_matrix()

        all_normalized = np.vstack([
            self.normalized_matrix,
            self.normalized_profiles
        ])

        all_normalized_safe = np.clip(all_normalized, 1e-10, None)

        max_product = np.ones(len(all_normalized_safe))
        min_product = np.ones(len(all_normalized_safe))

        for j, criteria_type in enumerate(self.criteria_types):
            if criteria_type == "max":
                max_product *= all_normalized_safe[:, j] ** self.criteria_weights[j]
            else:
                min_product *= all_normalized_safe[:, j] ** self.criteria_weights[j]

        scores = max_product / min_product

        ranking = self._rank_values(scores, higher_is_better=True)

        self.multiplicative_scores = scores[:self.n_alternatives]
        self.multiplicative_profile_scores = scores[self.n_alternatives:]
        self.multiplicative_ranking = ranking

        return scores

    def dominance_theory(self) -> np.ndarray:
        """
        Aggregate the three rankings using dominance theory.

        如果 i 在三个方法中至少两个方法优于 j，
        则认为 i 支配 j。
        """
        if self.ratio_ranking is None:
            self.ratio_method()

        if self.reference_ranking is None:
            self.reference_point_method()

        if self.multiplicative_ranking is None:
            self.multiplicative_method()

        ratio_ranks = self.ratio_ranking
        reference_ranks = self.reference_ranking
        multiplicative_ranks = self.multiplicative_ranking

        n_total = len(ratio_ranks)
        dominance_count = np.zeros(n_total)

        for i in range(n_total):
            for j in range(n_total):
                if i == j:
                    continue

                wins = 0

                if ratio_ranks[i] < ratio_ranks[j]:
                    wins += 1

                if reference_ranks[i] < reference_ranks[j]:
                    wins += 1

                if multiplicative_ranks[i] < multiplicative_ranks[j]:
                    wins += 1

                if wins >= 2:
                    dominance_count[i] += 1

        final_ranking = self._rank_values(
            dominance_count,
            higher_is_better=True
        )

        self.final_ranking = final_ranking

        return final_ranking

    def assign_to_categories(self) -> List[int]:
        """
        Assign alternatives to categories based on profile limits.

        类别数字越大，表示类别越高。
        """
        if self.final_ranking is None:
            raise ValueError("Must run complete MULTIMOORA method first")

        alt_rankings = self.final_ranking[:self.n_alternatives]
        profile_rankings = self.final_ranking[self.n_alternatives:]

        n_categories = self.n_profiles + 1
        sorted_profile_ranks = np.sort(profile_rankings)

        categories = []

        for alt_rank in alt_rankings:
            category = 1

            for profile_rank in sorted_profile_ranks:
                if alt_rank <= profile_rank:
                    category += 1

            categories.append(min(category, n_categories))

        self.category_assignments = categories

        return categories

    def run_multimoora_sort(self) -> Dict:
        """
        Run complete MULTIMOORA Sort.
        """
        self.normalize_matrix()

        self.ratio_method()
        self.reference_point_method()
        self.multiplicative_method()

        self.dominance_theory()
        self.assign_to_categories()

        results = {
            "alt": self.alternative_names,
            "rs": self.ratio_scores,
            "refs": self.reference_scores,
            "ms": self.multiplicative_scores,
            "rranking_total": self.ratio_ranking[:self.n_alternatives],
            "refranking_total": self.reference_ranking[:self.n_alternatives],
            "mulranking_total": self.multiplicative_ranking[:self.n_alternatives],
            "franking_total": self.final_ranking[:self.n_alternatives],
            "class": self.category_assignments,
            "profile_rankings": self.final_ranking[self.n_alternatives:]
        }

        return results

    def get_results_dataframe(self) -> pd.DataFrame:
        """
        Get results as DataFrame.

        输出中的 RR / RefR / MulR / FR 是 20 个方案内部排名，
        不包括 profile limits。
        """
        if self.category_assignments is None:
            self.run_multimoora_sort()

        # Ratio Method：RS 越大越好
        alt_ratio_rank = self._rank_values(
            self.ratio_scores,
            higher_is_better=True
        )

        # Reference Point Method：RefS 越小越好
        alt_reference_rank = self._rank_values(
            self.reference_scores,
            higher_is_better=False
        )

        # Multiplicative Method：MulS 越大越好
        alt_multiplicative_rank = self._rank_values(
            self.multiplicative_scores,
            higher_is_better=True
        )

        # Final Ranking：原 final_ranking 越小越好
        # 这里重新映射成 20 个方案内部排名
        alt_final_rank = self._rank_values(
            self.final_ranking[:self.n_alternatives],
            higher_is_better=False
        )

        df = pd.DataFrame({
            "Alt": self.alternative_names,
            "RS": self.ratio_scores,
            "RefS": self.reference_scores,
            "MulS": self.multiplicative_scores,
            "RR": alt_ratio_rank,
            "RefR": alt_reference_rank,
            "MulR": alt_multiplicative_rank,
            "FR": alt_final_rank,
            "Cl": self.category_assignments
        })

        return df.sort_values(
            ["FR", "RR", "RefR", "MulR", "Alt"]
        ).reset_index(drop=True)


def create_example_data():
    """
    Example data.
    """
    decision_matrix = np.array([[2.7199999999999998, 0.23, 2.27, 5.44, 3.45, 5.28], [2.31, 0.43, 4.37, 4.57, 6, 5.39],
                                [5.25, 4.42, 6, 6, 0.44, 4.29], [5.21, 1.22, 3.18, 0.29, 1.13, 2.19],
                                [1.48, 4.84, 5.34, 0.22, 2.27, 4.19], [4.15, 0.38, 2.27, 3.76, 1.18, 0.43],
                                [1.31, 5.37, 0.4, 6, 2.32, 1.45], [6, 3.75, 4.46, 4.44, 6, 3.25],
                                [6, 1.21, 5.2, 5.24, 0.43, 0.41], [2.44, 0.26, 6, 1.3900000000000001, 3.31, 1.28],
                                [0.44, 2.12, 3.4, 2.4699999999999998, 3.49, 6], [4.38, 1.21, 4.72, 4.43, 3.19, 3.46],
                                [6, 1.22, 2.2, 5.4, 6, 0.16], [4.44, 1.34, 1.28, 0.23, 5.3, 1.2],
                                [3.29, 0.43, 2.23, 6, 5.47, 5.46], [6, 2.26, 1.22, 3.3, 4.5, 1.21],
                                [5.39, 4.46, 2.46, 0.33, 3.17, 6], [5.19, 1.24, 5.3, 1.25, 1.1400000000000001, 2.4],
                                [5.23, 5.31, 6, 3.44, 0.31, 2.42], [0.21, 1.38, 0.3, 0.39, 1.12, 1.3]]
                               )

    # 这里我保留你当前的设置：6 个指标全部为 max。
    # 如果 Energy_Use、CO2_Emissions 是成本型指标，应该把最后两个改成 "min"。
    criteria_types = [
        "max",
        "max",
        "max",
        "max",
        "max",
        "max"
    ]

    profile_limits = np.array([
        [0.9, 0.9, 0.9, 0.9, 0.9, 0.9],
        [0.75, 0.75, 0.75, 0.75, 0.75, 0.75],
        [0.6, 0.6, 0.6, 0.6, 0.6, 0.6],
        [0.45, 0.45, 0.45, 0.45, 0.45, 0.45],
        [0.3, 0.3, 0.3, 0.3, 0.3, 0.3],
        [0.15, 0.15, 0.15, 0.15, 0.15, 0.15]
    ])

    company_names = [
        f"Com{i + 1}" for i in range(len(decision_matrix))
    ]

    criteria_names = [
        "Cash_Flow",
        "Net_Sales_GDP",
        "Donations",
        "Tax_Ratio",
        "Energy_Use",
        "CO2_Emissions"
    ]

    return (
        decision_matrix,
        criteria_types,
        profile_limits,
        company_names,
        criteria_names
    )


if __name__ == "__main__":
    decision_matrix, criteria_types, profile_limits, company_names, criteria_names = (
        create_example_data()
    )

    multimoora_sort = MultimooraSort(
        decision_matrix=decision_matrix,
        criteria_types=criteria_types,
        profile_limits=profile_limits,
        alternative_names=company_names,
        criteria_names=criteria_names
    )

    multimoora_sort.run_multimoora_sort()

    print("MULTIMOORA Sort Results")
    print("=" * 50)

    results_df = multimoora_sort.get_results_dataframe()

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 160)

    print(results_df)

    print("\nCategory Distribution:")
    for category in sorted(set(multimoora_sort.category_assignments)):
        count = multimoora_sort.category_assignments.count(category)
        companies = [
            multimoora_sort.alternative_names[i]
            for i, c in enumerate(multimoora_sort.category_assignments)
            if c == category
        ]

        print(
            f"Category {category}: {count} companies - {', '.join(companies)}"
        )
