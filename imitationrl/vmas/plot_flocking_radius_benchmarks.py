import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
import numpy as np
import os
import glob
import argparse

# ---------------------------------------------------------
# Configuration & Styling
# ---------------------------------------------------------
plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

MODEL_COLORS = {
    'MLPR': '#d62728',
    'TR': '#1f77b4',
    'GATR': '#2ca02c',
    'GCNR': '#89a02c',
    'PTNR': '#a02c89'
}

BEST_IN_CLASS_NMAX = {
    'GATR': 16,
    'GCNR': 16,
    'PTNR': 16,
    'TR': 16,
    'MLPR': 16
}

RADIUS_TAG_MAP = {
    '03': 0.3,
    '05': 0.5,
    '075': 0.75,
    '10': 1.0,
    '15': 1.5,
    '20': 2.0,
    '225': 2.25,
    '30': 3.0
}

# Black (0.0) -> Red (0.2) -> Yellow (0.75) -> Green (0.85-1.0)
c_nodes = [0.0, 0.2, 0.75, 0.85, 1.0]
c_colors = ["#1a1a1a", "#d62728", "#ffc107", "#2ca02c", "#1e7a1e"]
PHASE_CMAP = LinearSegmentedColormap.from_list("custom_phase", list(zip(c_nodes, c_colors)))


def filter_best_in_class(df, n_train):
    optimal_dfs = []
    for model, opt_nmax in BEST_IN_CLASS_NMAX.items():
        subset = df[(df['Model'] == model) & (df['N_train'] == n_train) & (df['n_max'] == opt_nmax)]
        optimal_dfs.append(subset)
    if not optimal_dfs:
        return pd.DataFrame()
    return pd.concat(optimal_dfs, ignore_index=True)


def get_rdf_col(df):
    """Finds the dynamic g(r)_Peak_at_*m column if present."""
    for col in df.columns:
        if col.startswith('g(r)_Peak_at_'):
            return col
    return None


# ---------------------------------------------------------
# Data Ingestion (Tag-Tolerant + Radius Parsing)
# ---------------------------------------------------------
def load_and_aggregate_data(data_dir, default_radius=2.0):
    all_dataframes = []
    csv_files = glob.glob(os.path.join(data_dir, "*.csv"))

    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in '{data_dir}'")

    for file_path in csv_files:
        filename = os.path.basename(file_path)

        if filename == "top_configs_summary.csv" or (len(filename) > 1 and filename[0].isdigit() and filename[1] == "_"):
            continue

        try:
            prefix_part = filename.split('__')[0] if '__' in filename else filename.replace('.csv', '')
            parts = prefix_part.split('_')

            if len(parts) < 3:
                print(f"[Skip] '{filename}' does not have enough tags to parse.")
                continue

            model_name = parts[0]
            n_train = int(parts[-2])
            n_max = int(parts[-1])

            radius = default_radius
            for tag in parts[1:-2]:
                if tag in RADIUS_TAG_MAP:
                    radius = RADIUS_TAG_MAP[tag]

        except (ValueError, IndexError):
            print(f"[Skip] '{filename}' failed parameter extraction.")
            continue

        try:
            df = pd.read_csv(file_path)
            df['Model'] = model_name
            df['N_train'] = n_train
            df['n_max'] = n_max
            df['Radius'] = radius
            all_dataframes.append(df)
            print(f"[Load] '{filename}' -> {model_name} (N_train={n_train}, n_max={n_max}, R={radius})")
        except Exception as e:
            print(f"[Error] Failed to read '{filename}': {e}")

    if not all_dataframes:
        raise ValueError("No valid data could be aggregated.")

    return pd.concat(all_dataframes, ignore_index=True)


# ---------------------------------------------------------
# Export Top Configurations
# ---------------------------------------------------------
def export_top_configs(df, eval_ntest, output_dir="plots_flocking"):
    if 'N_test' not in df.columns or 'Mean_Polarization' not in df.columns:
        return
    df_eval = df[df['N_test'] == eval_ntest].copy()
    if df_eval.empty:
        return

    summary = []
    for model in df_eval['Model'].unique():
        model_data = df_eval[df_eval['Model'] == model]
        top_3 = model_data.sort_values(
            by=['Mean_Polarization', 'Mean_Collision_Rate'],
            ascending=[False, True]
        ).head(3)

        for i, (_, row) in enumerate(top_3.iterrows()):
            summary.append({
                'Model': model,
                'Rank': i + 1,
                'N_train': row['N_train'],
                'n_max': row['n_max'],
                'Radius': row['Radius'],
                'Delta (n_max - N_train)': row['n_max'] - row['N_train'],
                'Mean_Polarization': round(row['Mean_Polarization'], 4),
                'Mean_Tracking_Error': round(row.get('Mean_Tracking_Error', np.nan), 4),
                'Mean_Collision_Rate': round(row.get('Mean_Collision_Rate', np.nan), 4)
            })

    if summary:
        summary_df = pd.DataFrame(summary)
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, 'top_configs_summary.csv')
        summary_df.to_csv(out_path, index=False)
        print(f"\n[Success] Exported top hyperparameter configurations to: {out_path}")


# ---------------------------------------------------------
# Graph 1: Zero-Shot Flocking Survival Curves (Polarization)
# ---------------------------------------------------------
def plot_survival_curves(df, n_train, output_dir="plots_flocking"):
    df_base = filter_best_in_class(df, n_train).copy()
    if df_base.empty or 'Mean_Polarization' not in df_base.columns:
        print(f"[Warning] Insufficient data for Graph 1 (N_train={n_train}). Skipping.")
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    current_palette = {k: v for k, v in MODEL_COLORS.items() if k in df_base['Model'].unique()}

    sns.lineplot(
        data=df_base, x='N_test', y='Mean_Polarization',
        hue='Model', palette=current_palette, marker='o', linewidth=2.5, ax=ax
    )

    ax.axhline(0.80, ls='--', color='gray', alpha=0.7, label='0.80 Alignment Threshold')
    ax.set_title(f'Zero-Shot Flocking Alignment (Trained N={n_train}, Best-in-Class n_max)')
    ax.set_xlabel('Test Population Density (N_test)')
    ax.set_ylabel('Mean Polarization (0–1)')
    ax.set_ylim(0, 1.05)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend()

    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, '1_Flocking_Survival_Curves.pdf'))
    plt.close()


# ---------------------------------------------------------
# Graph 2a: Phase Diagram Heatmaps
# ---------------------------------------------------------
def plot_phase_diagrams(df, eval_ntest, output_dir="plots_flocking"):
    if 'N_test' not in df.columns or 'Mean_Polarization' not in df.columns:
        return
    df_eval = df[df['N_test'] == eval_ntest].copy()

    if df_eval.empty or (df_eval['n_max'].nunique() < 2 and df_eval['N_train'].nunique() < 2):
        print("[Warning] Not enough N_train / n_max variations for phase diagrams. Skipping Graph 2a.")
        return

    models = df_eval['Model'].unique()
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 5), sharey=True)
    if len(models) == 1:
        axes = [axes]

    full_n_train = sorted(df_eval['N_train'].unique())
    full_n_max = sorted(df_eval['n_max'].unique())

    for i, model in enumerate(models):
        model_data = df_eval[df_eval['Model'] == model]
        pivot = model_data.pivot_table(index='N_train', columns='n_max', values='Mean_Polarization', aggfunc='mean')
        pivot = pivot.reindex(index=pd.Index(full_n_train, name='N_train'),
                              columns=pd.Index(full_n_max, name='n_max')).fillna(0.0)

        sns.heatmap(
            pivot, ax=axes[i], cmap=PHASE_CMAP, vmin=0.0, vmax=1.0,
            annot=True, fmt=".2f", cbar=(i == len(models) - 1),
            cbar_kws={'label': 'Mean Polarization'}
        )
        axes[i].set_title(f'{model} Flocking Order (N={eval_ntest})')
        axes[i].invert_yaxis()

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, '2a_Flocking_Phase_Diagrams.pdf'))
    plt.close()


# ---------------------------------------------------------
# Graph 2b: Hyperparameter Trend Lines (Delta Shift)
# ---------------------------------------------------------
def plot_hyperparameter_trends(df, eval_ntest, output_dir="plots_flocking"):
    if 'N_test' not in df.columns or 'Mean_Polarization' not in df.columns:
        return
    df_eval = df[df['N_test'] == eval_ntest].copy()
    if df_eval.empty:
        return

    df_eval['Delta (n_max - N_train)'] = df_eval['n_max'] - df_eval['N_train']
    models = df_eval['Model'].unique()

    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 5), sharey=True)
    if len(models) == 1:
        axes = [axes]

    for i, model in enumerate(models):
        model_data = df_eval[df_eval['Model'] == model].copy()
        if len(model_data) > 0:
            sns.lineplot(
                data=model_data, x='Delta (n_max - N_train)', y='Mean_Polarization',
                hue='N_train', palette='tab10', marker='o', ax=axes[i]
            )
            axes[i].set_title(f'{model} Parameter Trends (N={eval_ntest})')
            axes[i].set_ylim(0, 1.05)
            axes[i].axvline(0, color='red', linestyle=':', alpha=0.6, label='Capacity Cliff (Delta = 0)')
            if i == 0:
                axes[i].legend(loc='lower left')
            axes[i].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, '2b_Flocking_Hyperparameter_Trends.pdf'))
    plt.close()


# ---------------------------------------------------------
# Graph 3: Critical Density Behavioral Profile
# ---------------------------------------------------------
def plot_critical_density_bars(df, n_train, n_crit, output_dir="plots_flocking"):
    df_crit = filter_best_in_class(df, n_train)
    if df_crit.empty or 'N_test' not in df_crit.columns:
        return

    df_crit = df_crit[df_crit['N_test'] == n_crit].copy()
    if df_crit.empty:
        print(f"[Warning] No data at N_test={n_crit} for Graph 3. Skipping.")
        return

    rdf_col = get_rdf_col(df_crit)

    # Failure/Disorder indicators on the left; Order/Structure indicators on the right
    failure_metrics = [
        'Mean_Collision_Rate',
        'Mean_Isolation_Rate',
        'Mean_Tracking_Error',
        'Mean_Action_Jitter'
    ]
    order_metrics = ['Mean_Polarization']
    if rdf_col:
        order_metrics.append(rdf_col)

    failure_metrics = [m for m in failure_metrics if m in df_crit.columns]
    order_metrics = [m for m in order_metrics if m in df_crit.columns]
    metrics_to_plot = failure_metrics + order_metrics

    if not metrics_to_plot:
        return

    df_normalized = df_crit.copy()
    for col in metrics_to_plot:
        max_val = df_crit[col].max()
        df_normalized[col] = df_crit[col] / max_val if max_val > 0 else 0.0

    df_melted = pd.melt(
        df_normalized, id_vars=['Model'], value_vars=metrics_to_plot,
        var_name='Metric', value_name='Max-Normalized Score'
    )
    df_melted['Metric'] = df_melted['Metric'].apply(lambda x: str(x).replace('Mean_', '').replace('_', ' '))

    fig, ax = plt.subplots(figsize=(13, 6))
    current_palette = {k: v for k, v in MODEL_COLORS.items() if k in df_melted['Model'].unique()}

    sns.barplot(data=df_melted, x='Metric', y='Max-Normalized Score', hue='Model', palette=current_palette, ax=ax)

    divider_x = len(failure_metrics) - 0.5
    if failure_metrics and order_metrics:
        ax.axvline(divider_x, color='black', linestyle='-', alpha=0.8, linewidth=1.5)
        ax.text((len(failure_metrics) - 1) / 2.0, 1.05, 'Pathological Disorder Indicators',
                ha='center', va='bottom', transform=ax.get_xaxis_transform(), fontweight='bold', fontsize=12)
        ax.text(len(failure_metrics) + (len(order_metrics) - 1) / 2.0, 1.05, 'Emergent Order Indicators',
                ha='center', va='bottom', transform=ax.get_xaxis_transform(), fontweight='bold', fontsize=12)

    ax.set_title(f'Flocking Behavioral Strategies at Critical Density (N={n_crit})', y=1.12)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha='right')
    ax.set_ylabel('Proportion of Maximum Observed Value')
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, f'3_Flocking_Critical_Density_N{n_crit}.pdf'))
    plt.close()


# ---------------------------------------------------------
# Graph 4: Behavioral Breakdowns (2x2 Grid)
# ---------------------------------------------------------
def plot_behavioral_breakdowns(df, n_train, output_dir="plots_flocking"):
    df_base = filter_best_in_class(df, n_train).copy()
    if df_base.empty:
        return

    rdf_col = get_rdf_col(df_base)
    fourth_metric = (rdf_col, 'Lattice Structure g(r) Peak') if rdf_col else ('Mean_Isolation_Rate', 'Isolation Rate')

    metrics = [
        ('Mean_Collision_Rate', 'Mean Collision Rate'),
        ('Mean_Tracking_Error', 'CoM Tracking Error (m)'),
        ('Mean_Cohesion_Spread', 'Cohesion Spread (m)'),
        fourth_metric
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
    axes = axes.flatten()
    current_palette = {k: v for k, v in MODEL_COLORS.items() if k in df_base['Model'].unique()}

    for idx, (metric_col, y_label) in enumerate(metrics):
        ax = axes[idx]
        if metric_col not in df_base.columns:
            ax.set_visible(False)
            continue

        sns.lineplot(
            data=df_base, x='N_test', y=metric_col, hue='Model',
            palette=current_palette, marker='s', ax=ax, legend=(idx == 0)
        )

        # Shade regions where Polarization drops below 0.80
        for model in df_base['Model'].unique():
            if model in MODEL_COLORS and 'Mean_Polarization' in df_base.columns:
                color = MODEL_COLORS[model]
                model_df = df_base[df_base['Model'] == model].sort_values('N_test')
                failing_points = model_df[model_df['Mean_Polarization'] < 0.80]
                if not failing_points.empty:
                    failure_onset_n = failing_points['N_test'].min()
                    ax.axvspan(failure_onset_n, model_df['N_test'].max(), color=color, alpha=0.1)
                    ax.axvline(failure_onset_n, color=color, linestyle=':', alpha=0.8)

        ax.set_title(y_label)
        ax.set_ylabel(y_label)
        ax.grid(True, linestyle='--', alpha=0.5)

    axes[2].set_xlabel('Test Population Density (N_test)')
    axes[3].set_xlabel('Test Population Density (N_test)')

    plt.suptitle(f'Flocking Breakdown Mechanics (Trained N={n_train}, Best-in-Class n_max)', fontsize=16, y=1.02)
    plt.tight_layout()

    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, '4_Flocking_Behavioral_Breakdowns.pdf'))
    plt.close()


# ---------------------------------------------------------
# Graph 5: Context Window Saturation Curve
# ---------------------------------------------------------
def plot_saturation_curve(df, eval_ntest, output_dir="plots_flocking"):
    if 'N_test' not in df.columns or 'Mean_Polarization' not in df.columns:
        return
    df_eval = df[df['N_test'] == eval_ntest].copy()
    if df_eval.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    current_palette = {k: v for k, v in MODEL_COLORS.items() if k in df_eval['Model'].unique()}

    sns.lineplot(
        data=df_eval, x='n_max', y='Mean_Polarization',
        hue='Model', palette=current_palette, marker='o', linewidth=2.5, errorbar=('ci', 95), ax=ax
    )

    ax.axhline(0.95, ls='--', color='gray', alpha=0.7, label='0.95 Saturation Threshold')
    ax.set_title(f'Context Window Saturation (Evaluated at N={eval_ntest})')
    ax.set_xlabel('Context Window Size (n_max)')
    ax.set_ylabel('Mean Polarization Across All N_train')
    ax.set_ylim(0, 1.05)

    ax.set_xticks(sorted(df_eval['n_max'].unique()))
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend()

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, '5_Flocking_Saturation_Curve.pdf'))
    plt.close()


# ---------------------------------------------------------
# Graph 6: Radius & n_max Ablation Curves
# ---------------------------------------------------------
def plot_radius_ablation(df, n_train, eval_ntest, output_dir="plots_flocking"):
    if 'Radius' not in df.columns or 'N_test' not in df.columns or 'Mean_Polarization' not in df.columns:
        return

    df_rad = df[(df['N_train'] == n_train) & (df['N_test'] == eval_ntest)].copy()
    if df_rad.empty:
        return

    models = df_rad['Model'].unique()
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 5), sharey=True)
    if len(models) == 1:
        axes = [axes]

    for i, model in enumerate(models):
        model_data = df_rad[df_rad['Model'] == model]

        sns.lineplot(
            data=model_data, x='Radius', y='Mean_Polarization',
            hue='n_max', palette='tab10', marker='o', linewidth=2.5, ax=axes[i]
        )

        axes[i].set_title(f'{model} Radius & n_max Ablation\n(Trained N={n_train})')
        axes[i].set_xlabel('Sensor Radius (meters)')
        axes[i].set_ylim(0, 1.05)

        if i == 0:
            axes[i].set_ylabel(f'Mean Polarization at N_test={eval_ntest}')
        else:
            axes[i].set_ylabel('')

        radii = sorted(model_data['Radius'].unique())
        if radii:
            axes[i].set_xticks(radii)

        axes[i].grid(True, linestyle='--', alpha=0.5)
        axes[i].legend(title='n_max Capacity')

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, '6_Flocking_Radius_Ablation.pdf'))
    plt.close()


# ---------------------------------------------------------
# Main Execution
# ---------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=".", help="Directory containing flocking CSVs")
    parser.add_argument("--output-dir", type=str, default="plots_flocking", help="Directory for output PDFs")
    parser.add_argument("--n-crit", type=int, default=80, help="Critical density N for Graph 3")
    parser.add_argument("--baseline-ntrain", type=int, default=4, help="N_train value for line graphs")
    parser.add_argument("--eval-ntest", type=int, default=None, help="N_test for Phase/Saturation/Radius plots (defaults to max N_test)")
    parser.add_argument("--default-radius", type=float, default=2.0, help="Fallback radius if no radius tag is in filename")

    args = parser.parse_args()

    print(f"Scanning '{args.data_dir}' for flocking CSV files...\n")
    metrics_df = load_and_aggregate_data(args.data_dir, default_radius=args.default_radius)

    eval_ntest = args.eval_ntest if args.eval_ntest is not None else int(metrics_df['N_test'].max())
    print(f"\nUsing N_test={eval_ntest} for extreme-density benchmarks.")

    export_top_configs(metrics_df, eval_ntest, args.output_dir)

    print("Generating Graph 1: Flocking Survival Curves...")
    plot_survival_curves(metrics_df, args.baseline_ntrain, args.output_dir)

    print("Generating Graph 2a: Flocking Phase Diagrams...")
    plot_phase_diagrams(metrics_df, eval_ntest, args.output_dir)

    print("Generating Graph 2b: Flocking Hyperparameter Trends...")
    plot_hyperparameter_trends(metrics_df, eval_ntest, args.output_dir)

    print(f"Generating Graph 3: Critical Density Comparisons (N={args.n_crit})...")
    plot_critical_density_bars(metrics_df, args.baseline_ntrain, args.n_crit, args.output_dir)

    print("Generating Graph 4: Flocking Behavioral Breakdowns...")
    plot_behavioral_breakdowns(metrics_df, args.baseline_ntrain, args.output_dir)

    print("Generating Graph 5: Context Window Saturation Curve...")
    plot_saturation_curve(metrics_df, eval_ntest, args.output_dir)

    print(f"Generating Graph 6: Radius Ablation (N_train={args.baseline_ntrain})...")
    plot_radius_ablation(metrics_df, args.baseline_ntrain, eval_ntest, args.output_dir)

    print("\n[Success] All flocking benchmark graphs generated and saved.")