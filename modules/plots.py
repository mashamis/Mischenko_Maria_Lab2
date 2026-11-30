import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency, spearmanr

def na_share_by_group(df, col, group_col, min_count=30, ax=None, top=25):
    data = df[[col, group_col]].dropna(subset=[group_col]).copy()
    data["is_na"] = data[col].isna()

    group_counts = data[group_col].value_counts()
    valid_groups = group_counts[group_counts >= min_count].index
    data = data[data[group_col].isin(valid_groups)]

    # проверка хи-квадрат
    crosstab = pd.crosstab(data[group_col], data["is_na"])
    if crosstab.shape[0] < 2 or crosstab.shape[1] < 2:
        raise ValueError("Нужно минимум 2 группы и наличие пропусков и заполненных значений")
    
    p_value = chi2_contingency(crosstab)[1]
    overall = data["is_na"].mean()

    stats = (
        data.groupby(group_col, observed=True)["is_na"]
        .agg(na_share="mean", count="size")
        .sort_values("na_share")
    )
    overall_na_share = data["is_na"].mean()

    plot_data = stats.tail(top)
    if ax is None:
        fig_height = max(3, 0.35 * len(plot_data))
        _, ax = plt.subplots(figsize=(7, fig_height))

    bars = ax.barh(plot_data.index.astype(str), plot_data["na_share"], color="steelblue")
    ax.axvline(
        overall_na_share, 
        color="crimson", 
        linestyle="--", 
        label=f"В среднем: {overall_na_share:.1%}"
    )
    for bar, count in zip(bars, plot_data["count"]):
        ax.text(
            bar.get_width(), 
            bar.get_y() + bar.get_height() / 2, 
            f" n={count}", 
            va="center", 
            fontsize=8
        )

    ax.set_xlabel(f"Доля пропусков в '{col}'")
    ax.set_title(f"Пропуски в '{col}' по группам '{group_col}'\n(хи-квадрат test: p-value = {p_value:.3g})")
    ax.legend(loc="lower right")
    
    return stats, p_value


def na_overlap(df, a, b):
    na_a, na_b = df[a].isna(), df[b].isna()
    ct = pd.crosstab(na_a.rename(f"{a}_NaN"), na_b.rename(f"{b}_NaN"))
    phi = np.corrcoef(na_a.astype(int), na_b.astype(int))[0, 1]
    return ct, float(phi)


def numeric_by_group(df, col, group, max_groups=15):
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
    axes[1].bar([str(g) for g in order], share["mean"])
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