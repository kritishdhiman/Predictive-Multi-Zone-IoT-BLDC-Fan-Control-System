"""
Dashboard — Comprehensive Visualization
Generates a multi-panel figure with all simulation results.
Uses matplotlib only (no external dependencies beyond standard stack).
Patent Reference: Indian Patent Application No. 202611002051
"""

import matplotlib
matplotlib.use("Agg")   # non-interactive backend for file output

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ZONES = ["bedroom", "living_room", "office"]
ZONE_COLORS = {
    "bedroom":     "#2E86AB",
    "living_room": "#E84855",
    "office":      "#3BB273",
}
ACTIVITY_COLORS = {
    "sleeping":   "#5C6BC0",
    "working":    "#26A69A",
    "exercising": "#EF5350",
    "idle":       "#78909C",
}

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.25,
    "axes.titlesize":    10,
    "axes.labelsize":    9,
    "xtick.labelsize":   8,
    "ytick.labelsize":   8,
    "legend.fontsize":   8,
    "figure.facecolor":  "#F7F9FC",
    "axes.facecolor":    "#FFFFFF",
})


def time_axis(sim_df, zone):
    z = sim_df[sim_df["zone"] == zone].copy()
    z["timestamp"] = pd.to_datetime(z["timestamp"])
    return z["timestamp"].dt.hour + z["timestamp"].dt.minute / 60.0, z


def shade_activities(ax, sim_df):
    """Shade activity periods on a given axes."""
    z = sim_df[sim_df["zone"] == "bedroom"].copy()
    z["timestamp"] = pd.to_datetime(z["timestamp"])
    t = z["timestamp"].dt.hour + z["timestamp"].dt.minute / 60.0

    prev_act = None
    start_t = t.iloc[0]
    for i, (ti, act) in enumerate(zip(t, z["activity"])):
        if act != prev_act:
            if prev_act is not None:
                ax.axvspan(start_t, ti, alpha=0.06,
                           color=ACTIVITY_COLORS.get(prev_act, "#aaa"), zorder=0)
            start_t = ti
            prev_act = act
    ax.axvspan(start_t, t.iloc[-1], alpha=0.06,
               color=ACTIVITY_COLORS.get(prev_act, "#aaa"), zorder=0)


def plot_temperature(ax, sim_df):
    ax.set_title("Zone Temperatures — 24-Hour Profile")
    for zone in ZONES:
        t, z = time_axis(sim_df, zone)
        ax.plot(t, z["temperature_c"], color=ZONE_COLORS[zone],
                linewidth=1.6, label=zone.replace("_", " ").title(), alpha=0.9)
        ax.plot(t, z["predicted_temp_30min"], color=ZONE_COLORS[zone],
                linewidth=1.0, linestyle="--", alpha=0.55)

    shade_activities(ax, sim_df)
    ax.axhline(28.0, color="#999", linewidth=0.8, linestyle=":", label="Comfort ceiling")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Temperature (°C)")
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3))

    solid = [Line2D([0],[0], color=ZONE_COLORS[z], lw=1.6,
                    label=z.replace("_"," ").title()) for z in ZONES]
    dashed = Line2D([0],[0], color="#888", lw=1.0, ls="--", label="30-min prediction")
    ax.legend(handles=solid + [dashed], loc="upper left", framealpha=0.7)


def plot_fan_speeds(ax, sim_df):
    ax.set_title("Fan Speed: Smart vs Naive Controller")
    for zone in ZONES:
        t, z = time_axis(sim_df, zone)
        ax.plot(t, z["smart_fan_speed_pct"], color=ZONE_COLORS[zone],
                linewidth=1.6, label=f"{zone.replace('_',' ').title()} — Smart")
        ax.plot(t, z["naive_fan_speed_pct"], color=ZONE_COLORS[zone],
                linewidth=0.9, linestyle=":", alpha=0.55)

    shade_activities(ax, sim_df)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Fan Speed (%)")
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 105)
    ax.set_xticks(range(0, 25, 3))

    solid = [Line2D([0],[0], color=ZONE_COLORS[z], lw=1.6,
                    label=z.replace("_"," ").title()) for z in ZONES]
    dot = Line2D([0],[0], color="#888", lw=0.9, ls=":", label="Naive baseline")
    ax.legend(handles=solid + [dot], loc="upper right", framealpha=0.7)


def plot_energy_cost(ax, sim_df):
    ax.set_title("Hourly Energy Cost — Smart vs Naive (All Zones)")
    hours = range(24)
    smart_hourly = []
    naive_hourly = []

    for h in hours:
        mask = pd.to_datetime(sim_df["timestamp"]).dt.hour == h
        smart_hourly.append(sim_df[mask]["smart_cost_inr"].sum())
        naive_hourly.append(sim_df[mask]["naive_cost_inr"].sum())

    x = np.arange(24)
    w = 0.4
    bars_n = ax.bar(x - w/2, naive_hourly, width=w, color="#E57373", alpha=0.8, label="Naive")
    bars_s = ax.bar(x + w/2, smart_hourly, width=w, color="#4CAF50", alpha=0.8, label="Smart")

    # Tariff overlay
    tariff = [3,3,3,3,3,3,5,5,6,6,6,6,6,6,6,6,6,8,8,8,8,8,5,4]
    ax2 = ax.twinx()
    ax2.plot(x, tariff, color="#FF9800", linewidth=1.5, linestyle="-.", label="Tariff ₹/kWh")
    ax2.set_ylabel("Tariff (₹/kWh)", color="#FF9800", fontsize=8)
    ax2.tick_params(axis="y", colors="#FF9800", labelsize=7)
    ax2.set_ylim(0, 12)
    ax2.spines["top"].set_visible(False)

    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Cost (₹)")
    ax.set_xlim(-0.7, 23.7)
    ax.set_xticks(range(0, 24, 3))
    ax.legend(loc="upper left", framealpha=0.7)


def plot_savings_summary(ax, savings):
    ax.set_title("Energy & Cost Savings Summary")
    ax.axis("off")

    data = [
        ["Metric", "Naive System", "Smart System", "Saving"],
        ["Total Cost (₹)", f"₹{savings['naive_cost_inr']:.3f}",
         f"₹{savings['smart_cost_inr']:.3f}",
         f"{savings['savings_pct']:.1f}%"],
        ["Energy Used (kWh)", f"{savings['naive_energy_kwh']:.4f}",
         f"{savings['smart_energy_kwh']:.4f}",
         f"{(1 - savings['smart_energy_kwh']/savings['naive_energy_kwh'])*100:.1f}%"],
    ]

    table = ax.table(
        cellText=data[1:],
        colLabels=data[0],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2.2)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#CCCCCC")
        if row == 0:
            cell.set_facecolor("#263238")
            cell.set_text_props(color="white", fontweight="bold")
        elif col == 3:
            cell.set_facecolor("#E8F5E9")
            cell.set_text_props(color="#2E7D32", fontweight="bold")
        else:
            cell.set_facecolor("#FAFAFA" if row % 2 == 0 else "#FFFFFF")


def plot_thermal_predictions(ax, sim_df, mae_results):
    ax.set_title("Thermal Prediction Accuracy — Bedroom (30-min horizon)")
    t, z = time_axis(sim_df, "bedroom")
    ax.plot(t, z["temperature_c"], color="#2E86AB", linewidth=1.8, label="Actual", zorder=3)
    ax.plot(t, z["predicted_temp_30min"], color="#FF7043", linewidth=1.4,
            linestyle="--", label="Predicted (+30 min)", zorder=2)

    # Error band
    err = (z["predicted_temp_30min"] - z["temperature_c"]).abs()
    ax.fill_between(t,
                    z["temperature_c"] - err * 0.5,
                    z["temperature_c"] + err * 0.5,
                    alpha=0.12, color="#FF7043", label="Error band")

    if mae_results and "bedroom" in mae_results and 30 in mae_results["bedroom"]:
        mae = mae_results["bedroom"][30]["mae"]
        ax.text(0.98, 0.97, f"MAE = {mae:.4f} °C", transform=ax.transAxes,
                ha="right", va="top", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF9C4", edgecolor="#F9A825"))

    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Temperature (°C)")
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3))
    ax.legend(loc="upper left", framealpha=0.7)


def plot_occupancy(ax, sim_df):
    ax.set_title("Occupancy Heatmap — All Zones")
    pivot = pd.pivot_table(
        sim_df.assign(hour=pd.to_datetime(sim_df["timestamp"]).dt.hour),
        values="occupancy", index="zone", columns="hour", aggfunc="mean"
    )
    pivot.index = [z.replace("_", " ").title() for z in pivot.index]
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd",
                   vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks(range(24))
    ax.set_xticklabels([str(h) for h in range(24)], fontsize=7)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=8)
    ax.set_xlabel("Hour of day")
    plt.colorbar(im, ax=ax, label="Occupancy Probability", shrink=0.85)
    ax.grid(False)


def plot_federated_learning(ax, fl_results):
    ax.set_title("Federated Learning — MAE Convergence (No Raw Data Shared)")
    rounds = [r["round"] for r in fl_results]
    for zone in ZONES:
        maes = [r[f"mae_{zone}"] for r in fl_results]
        ax.plot(rounds, maes, marker="o", linewidth=1.8, markersize=5,
                color=ZONE_COLORS[zone], label=zone.replace("_", " ").title())

    ax.set_xlabel("Federated Round")
    ax.set_ylabel("MAE (°C)")
    ax.set_xticks(rounds)
    ax.legend(loc="upper right", framealpha=0.7)


def plot_battery(ax, sim_df):
    ax.set_title("Home Battery State — Charge/Discharge Cycle")
    t, z = time_axis(sim_df, "bedroom")
    ax.fill_between(t, z["battery_kwh"], alpha=0.4, color="#42A5F5", label="Battery (kWh)")
    ax.plot(t, z["battery_kwh"], color="#1565C0", linewidth=1.4)
    ax.axhline(2.0, color="#90CAF9", linestyle=":", linewidth=0.8, label="Max capacity")

    tariff = [3,3,3,3,3,3,5,5,6,6,6,6,6,6,6,6,6,8,8,8,8,8,5,4]
    ax2 = ax.twinx()
    ax2.step(range(24), tariff, where="post", color="#FF9800",
             linewidth=1.3, linestyle="-.", alpha=0.7, label="Tariff")
    ax2.set_ylabel("Tariff (₹/kWh)", color="#FF9800", fontsize=8)
    ax2.tick_params(axis="y", colors="#FF9800", labelsize=7)
    ax2.set_ylim(0, 12)
    ax2.spines["top"].set_visible(False)

    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Battery Charge (kWh)")
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 2.4)
    ax.set_xticks(range(0, 25, 3))
    ax.legend(loc="upper right", framealpha=0.7)


def generate_dashboard(sim_df, mae_results, fl_results, savings, output_path):
    fig = plt.figure(figsize=(20, 22), facecolor="#F7F9FC")
    fig.suptitle(
        "Predictive Multi-Zone IoT BLDC Fan Control System\n"
        "Patent Application No. 202611002051  |  ML Energy Optimization Dashboard",
        fontsize=13, fontweight="bold", y=0.995, color="#1A237E"
    )

    gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.42, wspace=0.38,
                           left=0.06, right=0.97, top=0.965, bottom=0.04)

    ax1 = fig.add_subplot(gs[0, :2])
    ax2 = fig.add_subplot(gs[0, 2])
    ax3 = fig.add_subplot(gs[1, :2])
    ax4 = fig.add_subplot(gs[1, 2])
    ax5 = fig.add_subplot(gs[2, :2])
    ax6 = fig.add_subplot(gs[2, 2])
    ax7 = fig.add_subplot(gs[3, :2])
    ax8 = fig.add_subplot(gs[3, 2])

    plot_temperature(ax1, sim_df)
    plot_occupancy(ax2, sim_df)
    plot_fan_speeds(ax3, sim_df)
    plot_thermal_predictions(ax4, sim_df, mae_results)
    plot_energy_cost(ax5, sim_df)
    plot_savings_summary(ax6, savings)
    plot_battery(ax7, sim_df)
    plot_federated_learning(ax8, fl_results)

    # Activity legend strip
    act_patches = [mpatches.Patch(color=ACTIVITY_COLORS[a], alpha=0.5,
                                   label=a.title()) for a in ACTIVITY_COLORS]
    fig.legend(handles=act_patches, loc="lower center", ncol=4,
               title="User Activity States", title_fontsize=8,
               framealpha=0.6, fontsize=8, bbox_to_anchor=(0.5, 0.01))

    fig.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Dashboard saved: {output_path}")
