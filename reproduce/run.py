"""셀 105, 118 발췌. 실제 사용자 순서 대신 공개 전이표의 빈도를 사용한다."""
import numpy as np
import pandas as pd
from statsmodels.discrete.discrete_model import Logit
from statsmodels.tools.tools import add_constant


def fit_retention(user_compare08):
    # 비공개 원자료용 함수. 한 행은 2주 차 투표자 한 명이다.
    logit_df08 = user_compare08.copy()
    logit_df08["log_votes"] = np.log1p(logit_df08["week2_votes"])
    for col in ["log_votes", "week2_days"]:

        logit_df08[f"z_{col}"] = (
            logit_df08[col] - logit_df08[col].mean()
        ) / logit_df08[col].std()

    # ============================================================
    # 4. 다변량 로지스틱 회귀
    # ============================================================

    features_logit08 = [
        "z_log_votes",
        "z_week2_days"
    ]

    X08 = add_constant(
        logit_df08[features_logit08]
    )

    y08 = logit_df08["week3_participated"]

    model08 = Logit(
        y08,
        X08
    ).fit(disp=False)

    # ============================================================
    # 5. 오즈비, 95% 신뢰구간, p값 계산
    # ============================================================

    return np.exp(model08.params)

# (2주 차, 3주 차) 참여 여부별 빈도. 행 순서는 임의이며 ID는 만들지 않는다.
pairs = np.repeat([[1, 1], [1, 0], [0, 1], [0, 0]], [1053, 498, 19, 71], axis=0)
target_week_matrix07 = pd.DataFrame(pairs, columns=[2, 3])
paired07 = target_week_matrix07[[2, 3]].copy()

assert len(paired07) == 1641
assert paired07.notna().all().all()

week2 = paired07[2].to_numpy(dtype=int)
week3 = paired07[3].to_numpy(dtype=int)

# 2. 관측 참여율과 감소폭
week2_rate = week2.mean()
week3_rate = week3.mean()

drop_pp = (week2_rate - week3_rate) * 100

# 3. 동일 사용자를 쌍으로 재추출하는 부트스트랩
rng = np.random.default_rng(42)
n_boot = 5000
n_users = len(paired07)

# 사용자별 참여율 차이
paired_difference = week2 - week3

boot_drops = np.empty(n_boot)

for i in range(n_boot):
    sampled_idx = rng.integers(
        0, n_users, size=n_users
    )

    boot_drops[i] = (
        paired_difference[sampled_idx].mean() * 100
    )

ci_lower, ci_upper = np.percentile(
    boot_drops, [2.5, 97.5]
)


assert round(drop_pp, 2) == 29.19
print(f"순감 {sum(week2)-sum(week3)}명 / 감소 {drop_pp:.2f}%p")
print(f"재표집 95% 구간 {ci_lower:.2f}~{ci_upper:.2f}%p")
title = "공개 전이표 재계산 · 주간 투표 참여율 (%)"
rows = [("2주 차", week2_rate*100), ("3주 차", week3_rate*100)]

# 이 실행에서 계산한 두 값만 같은 축에 표시한다.
from pathlib import Path

out = Path(__file__).parent
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="190" viewBox="0 0 760 190">',
       '<rect width="760" height="190" fill="#F1F6FB"/>',
       f'<g font-family="sans-serif" font-size="18" fill="#163454"><text x="24" y="36">{title}</text>']
for i, (label, value) in enumerate(rows):
    y = 62 + 56 * i
    width = 370 * value / max(v for _, v in rows)
    print(f"{label}: {value:,.2f}")
    svg.append(f'<text x="24" y="{y+22}">{label}</text>'
               f'<rect x="194" y="{y}" width="{width:.2f}" height="30" rx="4" fill="{["#567092", "#007A71"][i]}"/>'
               f'<text x="{210+width:.2f}" y="{y+22}">{value:,.2f}</text>')
(out / "comparison.svg").write_text("\n".join(svg + ["</g></svg>"]), encoding="utf-8")
