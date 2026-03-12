# Group-level dashboard for multiple Iowa Gambling Task CSV files
# Saves the analysis as a PDF in:
# IGT_results/group_analysis/

import glob
import os
import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from matplotlib.backends.backend_pdf import PdfPages

# ------------------------------------------------------------
# GLOBAL STYLE
# ------------------------------------------------------------

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 16,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.alpha": 0.3
})

DECK_COLORS = {
    "A": "#d62728",
    "B": "#ff7f0e",
    "C": "#2ca02c",
    "D": "#1f77b4"
}

# ------------------------------------------------------------
# CREATE RESULT FOLDERS
# ------------------------------------------------------------

BASE_RESULTS_DIR = "IGT_results"
GROUP_RESULTS_DIR = os.path.join(BASE_RESULTS_DIR, "group_analysis")

os.makedirs(GROUP_RESULTS_DIR, exist_ok=True)

# ------------------------------------------------------------
# LOAD ALL CSV FILES
# ------------------------------------------------------------

files = glob.glob("igt_events_*.csv")

if not files:
    raise FileNotFoundError("No experiment CSV files found.")

print(f"Found {len(files)} experiment file(s):")
for f in files:
    print(f" - {f}")

# ------------------------------------------------------------
# LOAD AND PREPARE DATA
# ------------------------------------------------------------

all_draw_dfs = []
all_question_dfs = []
deck_count_rows = []

deck_to_value = {"A": 0, "B": 1, "C": 2, "D": 3}

for file in files:
    df = pd.read_csv(file)

    draw_df = df[df["event_type"].isin(["card_draw", "manual_card_draw"])].copy()
    question_df = df[df["event_type"] == "question_answer"].copy()

    if draw_df.empty:
        print(f"[WARNING] No draw events found in {file}. Skipping file.")
        continue

    participant = os.path.basename(file)

    draw_df["participant"] = participant
    draw_df["trial"] = range(1, len(draw_df) + 1)
    draw_df["deck_y"] = draw_df["deck"].map(deck_to_value)
    draw_df["advantageous"] = draw_df["deck"].isin(["C", "D"]).astype(int)
    draw_df["disadvantageous"] = draw_df["deck"].isin(["A", "B"]).astype(int)
    draw_df["balance"] = pd.to_numeric(draw_df["balance"], errors="coerce")

    all_draw_dfs.append(draw_df)

    counts = draw_df["deck"].value_counts()
    deck_count_rows.append({
        "participant": participant,
        "A": counts.get("A", 0),
        "B": counts.get("B", 0),
        "C": counts.get("C", 0),
        "D": counts.get("D", 0)
    })

    if not question_df.empty:
        question_df["participant"] = participant
        question_df["reaction_time_s"] = pd.to_numeric(
            question_df["reaction_time_s"], errors="coerce"
        )
        question_df["total_draw_count"] = pd.to_numeric(
            question_df["total_draw_count"], errors="coerce"
        )
        question_df["answer_y"] = question_df["question_response"].map({
            "Yes": 1,
            "No": 0
        })

        all_question_dfs.append(question_df)

if not all_draw_dfs:
    raise ValueError("No usable draw data found in the available CSV files.")

draw_all = pd.concat(all_draw_dfs, ignore_index=True)
deck_counts_df = pd.DataFrame(deck_count_rows)

if all_question_dfs:
    question_all = pd.concat(all_question_dfs, ignore_index=True)
else:
    question_all = pd.DataFrame()

# ------------------------------------------------------------
# GROUP AGGREGATIONS
# ------------------------------------------------------------

def mean_se(df, value_col, group_col):
    grouped = df.groupby(group_col)[value_col]
    stats = grouped.agg(["mean", "std", "count"]).reset_index()
    stats["se"] = stats["std"] / np.sqrt(stats["count"])
    return stats

deck_mean_by_trial = mean_se(draw_all, "deck_y", "trial")
balance_mean_by_trial = mean_se(draw_all, "balance", "trial")
adv_rate_by_trial = mean_se(draw_all, "advantageous", "trial")
disadv_rate_by_trial = mean_se(draw_all, "disadvantageous", "trial")

learning_curve = adv_rate_by_trial[["trial", "mean"]].copy()
learning_curve = learning_curve.rename(columns={"mean": "advantageous_mean"})
learning_curve["disadvantageous_mean"] = disadv_rate_by_trial["mean"].values
learning_curve["advantage_diff"] = (
    learning_curve["advantageous_mean"] - learning_curve["disadvantageous_mean"]
)

if not question_all.empty:
    question_mean = mean_se(question_all, "answer_y", "total_draw_count")
    reaction_time_mean = mean_se(question_all, "reaction_time_s", "total_draw_count")

    question_summary = (
        question_all.groupby("total_draw_count", as_index=False)
        .agg(
            yes_rate=("answer_y", "mean"),
            mean_reaction_time_s=("reaction_time_s", "mean"),
            n_responses=("answer_y", "count")
        )
        .sort_values("total_draw_count")
    )
else:
    question_mean = pd.DataFrame()
    reaction_time_mean = pd.DataFrame()
    question_summary = pd.DataFrame()

print("\nDeck Selection Counts per File:")
print(deck_counts_df.to_string(index=False))

print("\nQuestion Response Summary Across Files:")
if not question_summary.empty:
    print(question_summary.to_string(index=False))
else:
    print("No question response data found.")

# ------------------------------------------------------------
# PDF EXPORT SETUP
# ------------------------------------------------------------

pdf_path = os.path.join(GROUP_RESULTS_DIR, "IGT_group_analysis.pdf")

# ------------------------------------------------------------
# FIGURE + STATIC NAVIGATION
# ------------------------------------------------------------

fig = plt.figure(figsize=(11, 8))
fig.subplots_adjust(bottom=0.18, top=0.88, hspace=0.65)

current_page = 0
total_pages = 3

ax_prev_btn = fig.add_axes([0.30, 0.05, 0.15, 0.07])
ax_next_btn = fig.add_axes([0.55, 0.05, 0.15, 0.07])

btn_prev = Button(ax_prev_btn, "Previous")
btn_next = Button(ax_next_btn, "Next")

page_text = fig.text(0.5, 0.02, "", ha="center")
content_axes = []


def clear_content_axes():
    global content_axes
    for ax in content_axes:
        ax.remove()
    content_axes = []


def draw_page(page):
    global content_axes
    clear_content_axes()

    if page == 0:
        fig.suptitle(
            f"Group Analysis — Deck Behaviour\nN = {len(deck_counts_df)} file(s)",
            fontsize=14
        )

        ax1 = fig.add_subplot(2, 1, 1)
        ax2 = fig.add_subplot(2, 1, 2)
        content_axes = [ax1, ax2]

        ax1.plot(deck_mean_by_trial["trial"], deck_mean_by_trial["mean"], linewidth=2.5, color="black")
        ax1.fill_between(
            deck_mean_by_trial["trial"],
            deck_mean_by_trial["mean"] - deck_mean_by_trial["se"],
            deck_mean_by_trial["mean"] + deck_mean_by_trial["se"],
            alpha=0.2,
            color="gray"
        )
        ax1.set_yticks([0, 1, 2, 3])
        ax1.set_yticklabels(["A", "B", "C", "D"])
        ax1.set_xlabel("Trial")
        ax1.set_ylabel("Average Deck")
        ax1.set_title("Average Deck Choices Over Time")
        ax1.grid(True)

        boxplot_data = [
            deck_counts_df["A"],
            deck_counts_df["B"],
            deck_counts_df["C"],
            deck_counts_df["D"]
        ]
        bp = ax2.boxplot(boxplot_data, labels=["A", "B", "C", "D"], patch_artist=True)

        for patch, deck in zip(bp["boxes"], ["A", "B", "C", "D"]):
            patch.set_facecolor(DECK_COLORS[deck])
            patch.set_alpha(0.6)

        ax2.set_title("Distribution of Deck Selections Across Participants")
        ax2.set_xlabel("Deck")
        ax2.set_ylabel("Selections")
        ax2.grid(axis="y")

    elif page == 1:
        fig.suptitle(
            f"Group Analysis — Learning\nN = {len(deck_counts_df)} file(s)",
            fontsize=14
        )

        ax3 = fig.add_subplot(2, 1, 1)
        ax4 = fig.add_subplot(2, 1, 2)
        content_axes = [ax3, ax4]

        ax3.plot(balance_mean_by_trial["trial"], balance_mean_by_trial["mean"], linewidth=2.5, color="#1f77b4")
        ax3.fill_between(
            balance_mean_by_trial["trial"],
            balance_mean_by_trial["mean"] - balance_mean_by_trial["se"],
            balance_mean_by_trial["mean"] + balance_mean_by_trial["se"],
            alpha=0.2,
            color="#1f77b4"
        )
        ax3.axhline(2000, linestyle="--", alpha=0.5, color="gray")
        ax3.set_title("Average Balance Over Time")
        ax3.set_xlabel("Trial")
        ax3.set_ylabel("Balance ($)")
        ax3.grid(True)

        ax4.plot(
            adv_rate_by_trial["trial"],
            adv_rate_by_trial["mean"],
            linewidth=2.2,
            color="#2ca02c",
            label="Advantageous (C/D)"
        )
        ax4.plot(
            disadv_rate_by_trial["trial"],
            disadv_rate_by_trial["mean"],
            linewidth=2.2,
            color="#d62728",
            label="Disadvantageous (A/B)"
        )
        ax4.plot(
            learning_curve["trial"],
            learning_curve["advantage_diff"],
            linewidth=2.5,
            color="black",
            linestyle="--",
            label="Difference (Adv − Disadv)"
        )
        ax4.axhline(0, linestyle=":", alpha=0.6, color="gray")
        ax4.set_title("Learning Curve")
        ax4.set_xlabel("Trial")
        ax4.set_ylabel("Choice Rate / Difference")
        ax4.legend(loc="best", fontsize=9)
        ax4.grid(True)

    elif page == 2:
        fig.suptitle(
            f"Group Analysis — Questions\nN = {len(deck_counts_df)} file(s)",
            fontsize=14
        )

        ax5 = fig.add_subplot(2, 1, 1)
        ax6 = fig.add_subplot(2, 1, 2)
        content_axes = [ax5, ax6]

        if not question_mean.empty:
            ax5.plot(
                question_mean["total_draw_count"],
                question_mean["mean"],
                linewidth=2.5,
                color="black"
            )
            ax5.fill_between(
                question_mean["total_draw_count"],
                question_mean["mean"] - question_mean["se"],
                question_mean["mean"] + question_mean["se"],
                alpha=0.2,
                color="gray"
            )
            ax5.scatter(
                question_mean["total_draw_count"],
                question_mean["mean"],
                s=60,
                color="#2ca02c"
            )
            ax5.set_yticks([0, 1])
            ax5.set_yticklabels(["No", "Yes"])
            ax5.set_title("Average Question Responses")
            ax5.set_xlabel("Total Draw Count")
            ax5.set_ylabel("Mean Response")
            ax5.grid(True)

            for _, row in question_mean.iterrows():
                ax5.annotate(
                    f"{row['mean']:.2f}",
                    (row["total_draw_count"], row["mean"]),
                    textcoords="offset points",
                    xytext=(5, 5),
                    fontsize=9
                )

            ax6.plot(
                reaction_time_mean["total_draw_count"],
                reaction_time_mean["mean"],
                linewidth=2.5,
                color="#9467bd"
            )
            ax6.fill_between(
                reaction_time_mean["total_draw_count"],
                reaction_time_mean["mean"] - reaction_time_mean["se"],
                reaction_time_mean["mean"] + reaction_time_mean["se"],
                alpha=0.2,
                color="#9467bd"
            )
            ax6.scatter(
                reaction_time_mean["total_draw_count"],
                reaction_time_mean["mean"],
                s=60,
                color="#9467bd"
            )
            ax6.set_title("Average Reaction Time for Questions")
            ax6.set_xlabel("Total Draw Count")
            ax6.set_ylabel("Reaction Time (s)")
            ax6.grid(True)

            for _, row in reaction_time_mean.iterrows():
                ax6.annotate(
                    f"{row['mean']:.2f}s",
                    (row["total_draw_count"], row["mean"]),
                    textcoords="offset points",
                    xytext=(5, 5),
                    fontsize=9
                )
        else:
            ax5.text(
                0.5, 0.5,
                "No question response data found.",
                ha="center", va="center",
                transform=ax5.transAxes
            )
            ax5.set_title("Average Question Responses")
            ax5.set_xticks([])
            ax5.set_yticks([])

            ax6.text(
                0.5, 0.5,
                "No reaction time data found.",
                ha="center", va="center",
                transform=ax6.transAxes
            )
            ax6.set_title("Average Reaction Time for Questions")
            ax6.set_xticks([])
            ax6.set_yticks([])

    page_text.set_text(f"Page {page + 1} / {total_pages}")
    fig.canvas.draw_idle()


def export_pdf():
    original_page = current_page
    with PdfPages(pdf_path) as pdf:
        for page in range(total_pages):
            draw_page(page)
            pdf.savefig(fig, bbox_inches="tight")
    draw_page(original_page)
    print(f"PDF saved: {pdf_path}")


def next_page(event):
    global current_page
    current_page = min(current_page + 1, total_pages - 1)
    draw_page(current_page)


def prev_page(event):
    global current_page
    current_page = max(current_page - 1, 0)
    draw_page(current_page)


btn_next.on_clicked(next_page)
btn_prev.on_clicked(prev_page)

draw_page(0)
export_pdf()
plt.show()