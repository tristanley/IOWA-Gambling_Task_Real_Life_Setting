# Single-participant dashboard for the Iowa Gambling Task
# Saves the analysis as a PDF in:
# IGT_results/single_participant/

import glob
import os
import pandas as pd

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
    "A": "#d62728",   # red
    "B": "#ff7f0e",   # orange
    "C": "#2ca02c",   # green
    "D": "#1f77b4"    # blue
}

YES_NO_COLORS = {
    "Yes": "#2ca02c",
    "No": "#d62728"
}

# ------------------------------------------------------------
# CREATE RESULT FOLDERS
# ------------------------------------------------------------

BASE_RESULTS_DIR = "IGT_results"
SINGLE_RESULTS_DIR = os.path.join(BASE_RESULTS_DIR, "single_participant")

os.makedirs(SINGLE_RESULTS_DIR, exist_ok=True)

# ------------------------------------------------------------
# LOAD NEWEST CSV FILE
# ------------------------------------------------------------

files = glob.glob("igt_events_*.csv")

if not files:
    raise FileNotFoundError("No experiment CSV files found.")

latest_file = max(files, key=os.path.getctime)
print(f"Loading newest experiment file: {latest_file}")

df = pd.read_csv(latest_file)

draw_df = df[df["event_type"].isin(["card_draw", "manual_card_draw"])].copy()
question_df = df[df["event_type"] == "question_answer"].copy()

if draw_df.empty:
    raise ValueError("No card draw events found in the CSV file.")

# ------------------------------------------------------------
# PREPARE DATA
# ------------------------------------------------------------

draw_df["trial"] = range(1, len(draw_df) + 1)

deck_to_value = {"A": 0, "B": 1, "C": 2, "D": 3}
draw_df["deck_y"] = draw_df["deck"].map(deck_to_value)

counts = draw_df["deck"].value_counts().reindex(["A", "B", "C", "D"], fill_value=0)

if not question_df.empty:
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

    question_summary = question_df[
        ["total_draw_count", "question_response", "reaction_time_s"]
    ].copy()

    question_summary = question_summary.rename(columns={
        "total_draw_count": "Draw Number",
        "question_response": "Response",
        "reaction_time_s": "Reaction Time (s)"
    }).sort_values("Draw Number")
else:
    question_summary = pd.DataFrame(columns=[
        "Draw Number", "Response", "Reaction Time (s)"
    ])

print("\nQuestion Response Summary:")
print(question_summary.to_string(index=False))

# ------------------------------------------------------------
# PDF EXPORT SETUP
# ------------------------------------------------------------

base_name = os.path.splitext(os.path.basename(latest_file))[0]
pdf_path = os.path.join(SINGLE_RESULTS_DIR, f"{base_name}_analysis.pdf")

# ------------------------------------------------------------
# FIGURE + STATIC NAVIGATION
# ------------------------------------------------------------

fig = plt.figure(figsize=(11, 8))
fig.subplots_adjust(bottom=0.18, top=0.88, hspace=0.65)

current_page = 0
total_pages = 2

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
            f"Single-Participant Analysis — Behaviour\n{os.path.basename(latest_file)}",
            fontsize=14
        )

        ax1 = fig.add_subplot(3, 1, 1)
        ax2 = fig.add_subplot(3, 1, 2)
        ax3 = fig.add_subplot(3, 1, 3)
        content_axes = [ax1, ax2, ax3]

        # Deck choices over time
        ax1.plot(
            draw_df["trial"],
            draw_df["deck_y"],
            linewidth=2,
            color="black",
            alpha=0.55
        )

        for deck in ["A", "B", "C", "D"]:
            subset = draw_df[draw_df["deck"] == deck]
            ax1.scatter(
                subset["trial"],
                subset["deck_y"],
                s=38,
                color=DECK_COLORS[deck],
                label=f"Deck {deck}",
                alpha=0.9
            )

        ax1.set_yticks([0, 1, 2, 3])
        ax1.set_yticklabels(["A", "B", "C", "D"])
        ax1.set_ylabel("Deck")
        ax1.set_xlabel("Trial")
        ax1.set_title("Deck Choices Over Time")
        ax1.grid(True)
        ax1.legend(loc="upper right", ncol=4, fontsize=9)

        # Deck selection frequency
        ax2.bar(
            counts.index,
            counts.values,
            color=[DECK_COLORS[d] for d in counts.index]
        )
        ax2.set_xlabel("Deck")
        ax2.set_ylabel("Selections")
        ax2.set_title("Deck Selection Frequency")
        ax2.grid(axis="y")

        # Balance over time
        ax3.plot(
            draw_df["trial"],
            draw_df["balance"],
            linewidth=2.5,
            color="#1f77b4"
        )
        ax3.axhline(2000, linestyle="--", alpha=0.5, color="gray")
        ax3.set_xlabel("Trial")
        ax3.set_ylabel("Balance ($)")
        ax3.set_title("Balance Over Time")
        ax3.grid(True)

    elif page == 1:
        fig.suptitle(
            f"Single-Participant Analysis — Questions\n{os.path.basename(latest_file)}",
            fontsize=14
        )

        ax4 = fig.add_subplot(2, 1, 1)
        ax5 = fig.add_subplot(2, 1, 2)
        content_axes = [ax4, ax5]

        if not question_df.empty:
            response_colors = question_df["question_response"].map(YES_NO_COLORS)

            # Question responses
            ax4.plot(
                question_df["total_draw_count"],
                question_df["answer_y"],
                linewidth=1.8,
                color="black",
                alpha=0.5
            )
            ax4.scatter(
                question_df["total_draw_count"],
                question_df["answer_y"],
                s=80,
                c=response_colors
            )
            ax4.set_yticks([0, 1])
            ax4.set_yticklabels(["No", "Yes"])
            ax4.set_xlabel("Total Draw Count")
            ax4.set_ylabel("Response")
            ax4.set_title("Question Responses Over Time")
            ax4.grid(True)

            for _, row in question_df.iterrows():
                ax4.annotate(
                    row["question_response"],
                    (row["total_draw_count"], row["answer_y"]),
                    textcoords="offset points",
                    xytext=(5, 5),
                    fontsize=9
                )

            # Reaction times
            ax5.plot(
                question_df["total_draw_count"],
                question_df["reaction_time_s"],
                linewidth=2,
                color="#9467bd"
            )
            ax5.scatter(
                question_df["total_draw_count"],
                question_df["reaction_time_s"],
                s=70,
                color="#9467bd"
            )
            ax5.set_xlabel("Total Draw Count")
            ax5.set_ylabel("Reaction Time (s)")
            ax5.set_title("Reaction Times for Question Responses")
            ax5.grid(True)

            for _, row in question_df.iterrows():
                ax5.annotate(
                    f"{row['reaction_time_s']:.2f}s",
                    (row["total_draw_count"], row["reaction_time_s"]),
                    textcoords="offset points",
                    xytext=(5, 5),
                    fontsize=9
                )
        else:
            ax4.text(
                0.5, 0.5,
                "No question responses found in the CSV file.",
                ha="center", va="center",
                transform=ax4.transAxes
            )
            ax4.set_title("Question Responses Over Time")
            ax4.set_xticks([])
            ax4.set_yticks([])

            ax5.text(
                0.5, 0.5,
                "No reaction time data found in the CSV file.",
                ha="center", va="center",
                transform=ax5.transAxes
            )
            ax5.set_title("Reaction Times for Question Responses")
            ax5.set_xticks([])
            ax5.set_yticks([])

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