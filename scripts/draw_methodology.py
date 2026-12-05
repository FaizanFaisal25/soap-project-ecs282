"""Draw the study workflow as a vector figure at ACL full-column width."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

WIDTH, HEIGHT = 454, 302
INSET = 8
INK, BODY, LINE = "#153349", "#344C5D", "#718B9B"
BLUE, TEAL, BERRY = "#285D7A", "#176661", "#6D526F"


def panel(ax, x, y, width, height, fill, edge):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0,rounding_size=5",
            linewidth=0.75,
            facecolor=fill,
            edgecolor=edge,
            zorder=2,
        )
    )


def text(ax, x, y, value, size=9, color=BODY, bold=False):
    ax.text(
        x,
        y,
        value,
        fontsize=size * 0.855,
        color=color,
        fontweight="bold" if bold else "normal",
        va="top",
        ha="center",
        multialignment="center",
        linespacing=1.24,
        zorder=3,
    )


def connect(ax, points, arrow=False):
    if arrow:
        ax.add_patch(
            FancyArrowPatch(
                points[0],
                points[1],
                arrowstyle="-|>",
                mutation_scale=8,
                shrinkA=0,
                shrinkB=0,
                color=LINE,
                linewidth=1,
                zorder=1,
            )
        )
    else:
        ax.plot(*zip(*points, strict=True), color=LINE, lw=1, zorder=1)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.set_axis_off()

    columns = (4, 158, 312)
    centers = tuple(x + 69 for x in columns)
    for x, center, heading, subheading in zip(
        columns,
        centers,
        ("Conversation + format", "Frozen generator", "Shared first draft"),
        ("Transcript and style example", "Generate an initial note", "Reused across methods"),
        strict=True,
    ):
        panel(ax, x, 3, 138, 30, "#F3F7FA", "#A8BECB")
        text(ax, center, 8, heading, 9.8, BLUE, bold=True)
        text(ax, center, 20, subheading, 8.1)

    connect(ax, ((142, 18), (158, 18)), arrow=True)
    connect(ax, ((296, 18), (312, 18)), arrow=True)
    connect(ax, ((centers[2], 33), (centers[2], 39), (centers[0], 39)))
    for x in centers:
        connect(ax, ((x, 39), (x, 46)), arrow=True)
        connect(ax, ((x, 113), (x, 119)))
    connect(ax, ((centers[0], 119), (centers[2], 119)))
    connect(ax, ((centers[1], 119), (centers[1], 125)), arrow=True)

    methods = (
        (
            "Direct",
            "Keep the first draft.",
            "1 generator output",
            BLUE,
            "#EDF4F8",
            "#A4BAC9",
        ),
        (
            "Feedback + revision",
            "Luna uses transcript and\ndraft spans to suggest edits.\nThe generator revises once.",
            "2 generator outputs",
            TEAL,
            "#EAF5F1",
            "#8EB8AC",
        ),
        (
            "Best-of-N",
            "Sample nested pools of 2,\n4, or 8. Luna picks one per\npool using the transcript.",
            "2, 4, or 8 generator outputs",
            BERRY,
            "#F4EFF5",
            "#C3B0C9",
        ),
    )
    for x, center, (heading, steps, budget, accent, fill, edge) in zip(
        columns, centers, methods, strict=True
    ):
        panel(ax, x, 46, 138, 67, fill, edge)
        text(ax, center, 51, heading, 10.5, accent, bold=True)
        text(ax, center, 65, steps, 8.6)
        ax.hlines(97, x + INSET, x + 138 - INSET, color=edge, lw=0.65, zorder=3)
        text(ax, center, 101, budget, 7.9, accent, bold=True)

    panel(ax, 4, 125, 446, 20, INK, INK)
    text(
        ax,
        227,
        130,
        "Final SOAP notes · One per conversation and condition",
        9.8,
        "white",
        bold=True,
    )

    reference_center, transcript_center = 96, 324.5
    connect(ax, ((reference_center, 145), (reference_center, 154)), arrow=True)
    connect(ax, ((transcript_center, 145), (transcript_center, 154)), arrow=True)
    panel(ax, 4, 154, 184, 84, "#F3F7FA", "#A8BECB")
    text(ax, reference_center, 159, "Reference scoring", 11, BLUE, bold=True)
    text(ax, reference_center, 173, "364 conversations · 9,828 notes", 8.7, INK, bold=True)
    text(ax, reference_center, 185, "Compare each note with its\npaired reference note.", 9.2)
    ax.hlines(212, 4 + INSET, 188 - INSET, color="#A8BECB", lw=0.65, zorder=3)
    text(
        ax, reference_center, 216, "ROUGE, BERTScore, and\nbiomedical entity F1", 9, INK, bold=True
    )

    panel(ax, 199, 154, 251, 84, "#EDF6F3", "#8EB8AC")
    text(ax, transcript_center, 159, "Transcript scoring", 11, TEAL, bold=True)
    text(ax, transcript_center, 173, "50 conversations · shared evidence", 8.7, INK, bold=True)
    text(
        ax,
        transcript_center,
        184,
        "Luna extracts facts and claims.\n"
        "850 main notes · DeepSeek, Luna, and Gemini\n"
        "500 additional notes at 16 · DeepSeek and Luna",
        8.7,
    )
    ax.hlines(212, 199 + INSET, 450 - INSET, color="#8EB8AC", lw=0.65, zorder=3)
    text(
        ax,
        transcript_center,
        216,
        "Unsupported claim rate and completeness",
        8.8,
        INK,
        bold=True,
    )
    text(ax, transcript_center, 227, "Agreement on labels, note scores, and method ranks", 8.1)

    panel(ax, 4, 245, 446, 54, "#F7F6F2", "#C8C2B5")
    ax.vlines(226, 252, 292, color="#C8C2B5", lw=0.75, zorder=3)
    text(ax, 115, 251, "Matched decoding comparison", 10.1, INK, bold=True)
    text(
        ax,
        115,
        265,
        "Qwen3-4B with standard decoding or EAGLE-3\n"
        "Same GPU, limits of 16 and 64 concurrent requests\n"
        "Two token proposals per speculative step",
        8.4,
    )
    text(ax, 338, 251, "Latency and cost per method", 10.1, INK, bold=True)
    text(
        ax,
        338,
        265,
        "Latency follows the request critical path.\n"
        "Cost combines GPU charges with fees\n"
        "for feedback or selection.",
        8.6,
    )

    output = Path(__file__).resolve().parents[1] / "final_paper/figures/methodology.pdf"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
