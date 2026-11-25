import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency, spearmanr

def na_share_by_group(df, col, group, min_count=30, ax=None, top=25):
    """Доля пропусков в `col` по значениям `group` + тест хи-квадрат.

    Группы меньше min_count не участвуют ни в тесте, ни на графике.
    Возвращает таблицу (share, n), p-value
    """
    d = df[[col, group]].dropna(subset=[group]).copy()
    d["_na"] = d[col].isna()
    stat = d.groupby(group, observed=True)["_na"].agg(share="mean", n="size")
    stat = stat[stat.n >= min_count]
    d = d[d[group].isin(stat.index)]

    ct = pd.crosstab(d[group], d["_na"])
    if ct.shape[1] < 2 or ct.shape[0] < 2:
        raise ValueError("Нужно хотя бы 2 группы и наличие и пропусков, и значений")
    p = chi2_contingency(ct)[1]
    overall = d["_na"].mean()

    shown = stat.sort_values("share").tail(top) if len(stat) > top else stat.sort_values("share")
    if ax is None:
        _, ax = plt.subplots(figsize=(7, max(3, 0.3 * len(shown))))
    ax.barh(shown.index.astype(str), shown.share, color="#4c78a8")
    ax.axvline(overall, color="crimson", ls="--", label=f"в среднем {overall:.1%}")
    for y, (s, n) in enumerate(zip(shown.share, shown.n)):
        ax.text(s, y, f" n={n}", va="center", fontsize=8)
    ax.set_xlabel(f"доля пропусков в {col}")
    ax.set_title(f"{col} по {group}\nхи²: p={p:.3g}")
    ax.legend(loc="lower right")
    return stat, p


def na_overlap(df, a, b):
    na_a, na_b = df[a].isna(), df[b].isna()
    ct = pd.crosstab(na_a.rename(f"{a}_NaN"), na_b.rename(f"{b}_NaN"))
    phi = np.corrcoef(na_a.astype(int), na_b.astype(int))[0, 1]
    return ct, float(phi)


def numeric_by_group(df, col, group, max_groups=15):
    """Как `col` (числовая, с пропусками) связана с `group` (например, rooms).

    Рисует: распределение по группам, долю пропусков по группам, и сравнивает
    ошибку заполнения глобальной медианой и медианой по группе.
    """
    d = df[[col, group]].dropna(subset=[group])
    groups = d[group].value_counts().head(max_groups).index
    d = d[d[group].isin(groups)]
    order = sorted(groups)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    known = d.dropna(subset=[col])
    axes[0].boxplot([known.loc[known[group] == g, col] for g in order],
                    tick_labels=[str(g) for g in order], showmeans=True)
    axes[0].set(title=f"{col} по {group} (без пропусков)", xlabel=group, ylabel=col)

    share = d.assign(_na=d[col].isna()).groupby(group)["_na"].agg(["mean", "size"]).loc[order]
    axes[1].bar([str(g) for g in order], share["mean"], color="#4c78a8")
    for i, (s, n) in enumerate(zip(share["mean"], share["size"])):
        axes[1].text(i, s, f"n={n}", ha="center", va="bottom", fontsize=8)
    axes[1].set(title=f"доля пропусков {col} по {group}", xlabel=group)

    ct = pd.crosstab(known[group], known[col], normalize="index")
    im = axes[2].imshow(ct.values, aspect="auto", cmap="Blues")
    axes[2].set_xticks(range(ct.shape[1]), [str(c) for c in ct.columns], rotation=90)
    axes[2].set_yticks(range(ct.shape[0]), [str(i) for i in ct.index])
    axes[2].set(title=f"доли значений {col} внутри {group}", xlabel=col, ylabel=group)
    fig.colorbar(im, ax=axes[2])
    plt.tight_layout()

    rho, p_rho = spearmanr(known[group], known[col])
    glob = known[col].median()
    grp = known.groupby(group)[col].transform("median")
    mae_glob = (known[col] - glob).abs().mean()
    mae_grp = (known[col] - grp).abs().mean()
    summary = pd.Series({
        "spearman_rho": rho, "spearman_p": p_rho,
        "MAE_глобальная_медиана": mae_glob,
        "MAE_медиана_по_группе": mae_grp,
        "выигрыш_от_группы": 1 - mae_grp / mae_glob if mae_glob else np.nan,
    })
    return summary