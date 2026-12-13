"""Plot pre-intervention divergence and the verified A reference estimates."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from validate import HERE, REPRESENTATIVE

DEST = HERE / "figures"


def save(fig, name):
    for extension in ("pdf", "png"):
        fig.savefig(DEST / f"{name}.{extension}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    DEST.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(10, 5), sharex=True, layout="constrained")
    for column, condition in enumerate(sorted(REPRESENTATIVE)):
        for group, style in (("A", "-"), ("B", "--")):
            path = HERE / "validation" / condition / "01" / f"{group}_on" / "t5_step.csv"
            data = pd.read_csv(path).iloc[:30]
            axes[0, column].plot(data.Step, data.population_non_doll, style, label=group)
            axes[1, column].plot(data.Step, data.all_activity_wood, style, label=group)
        axes[0, column].set_title(condition)
        axes[1, column].set_xlabel("Step")
    axes[0, 0].set_ylabel("Non-doll population")
    axes[1, 0].set_ylabel("Fuelwood procured")
    axes[0, 0].legend(title="Procurement rule")
    save(fig, "pre_intervention_gate")

    data = pd.read_csv(HERE / "condition_summary.csv").query("metric == 'all_activity_mean_share'")
    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    ax.errorbar(data.condition, 100 * data["mean"],
                [(data["mean"] - data.lower) * 100, (data.upper - data["mean"]) * 100],
                fmt="o", capsize=4)
    ax.set(ylabel="Activity-based coal share (%)", title="Inherited preference, steps 600–799", ylim=(0, 105))
    save(fig, "verified_reference_A")


if __name__ == "__main__":
    main()
