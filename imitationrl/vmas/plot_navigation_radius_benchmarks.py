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
    'GCNR': "#89a02c",          
    'PTNR': "#a02c89"          
}

# Updated to match Radius identifiers
BEST_IN_CLASS_NMAX = {
    'GATR': 16,
    'GCNR': 16,
    'PTNR': 16,
    'TR': 16,   
    'MLPR': 16  
}

def filter_best_in_class(df, n_train):
    optimal_dfs = []
    for model, opt_nmax in BEST_IN_CLASS_NMAX.items():
        subset = df[(df['Model'] == model) & (df['N_train'] == n_train) & (df['n_max'] == opt_nmax)]
        optimal_dfs.append(subset)
    if not optimal_dfs:
        return pd.DataFrame()
    return pd.concat(optimal_dfs, ignore_index=True)

c_nodes = [0.0, 0.1, 0.8, 0.9, 1.0]
c_colors = ["#1a1a1a", "#d62728", "#ffc107", "#2ca02c", "#1e7a1e"]
PHASE_CMAP = LinearSegmentedColormap.from_list("custom_phase", list(zip(c_nodes, c_colors)))

# ---------------------------------------------------------
# Bulletproof Data Ingestion (Updated for Radius Tag Parsing)
# ---------------------------------------------------------
def load_and_aggregate_data(data_dir):
    all_dataframes = []
    csv_files = glob.glob(os.path.join(data_dir, "*.csv"))
    
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in '{data_dir}'")
        
    for file_path in csv_files:
        filename = os.path.basename(file_path)
        
        if filename == "top_configs_summary.csv" or filename[0].isdigit() and filename[1] == "_":
            continue
            
        try:
            prefix_part = filename.split('__')[0] if '__' in filename else filename.replace('.csv', '')
            parts = prefix_part.split('_')
            
            if len(parts) < 3:
                continue
                
            model_name = parts[0]
            n_train = int(parts[-2])
            n_max = int(parts[-1])
            
            # Default to 1.5, update if a specific tag is found
            radius = 1.5 
            for tag in parts[1:-2]:
                if tag == '03': radius = 0.3
                elif tag == "075": radius = 0.75
                elif tag == '15': radius = 1.5
                elif tag == '225': radius = 2.25
            
        except (ValueError, IndexError):
            print(f"[Skip] '{filename}' failed parameter extraction.")
            continue
            
        try:
            df = pd.read_csv(file_path)
            rename_map = {
                'S_rate_Mean': 'S_rate (Final Goal Retention Rate %)',
                'T_conv_Mean': 'T_conv (Mean Steps to First Arrival)',
                'Yields_Cooperative_Mean': 'Yields_Cooperative',
                'Yields_Forced_Mean': 'Yields_Forced_Displacement',
                'F_rate_Mean': 'F_rate (Active Deadlock Frequency %)',
                'C_rate_Mean': 'C_rate (Active Collision Frequency %)',
                'd_min_Mean': 'd_min (Active Min Clearance m)',
                'E_active_Mean': 'E_active (Active Mean Energy)',
                'E_settled_max_Mean': 'E_settled_max (Peak Yielding Force)'
            }
            actual_renames = {k: v for k, v in rename_map.items() if k in df.columns}
            df.rename(columns=actual_renames, inplace=True)
            
            df['Model'] = model_name
            df['N_train'] = n_train
            df['n_max'] = n_max
            df['Radius'] = radius
            all_dataframes.append(df)
            
        except Exception as e:
            print(f"[Error] Failed to read '{filename}': {e}")

    if not all_dataframes:
        raise ValueError("No valid data could be aggregated.")
        
    return pd.concat(all_dataframes, ignore_index=True)

# ---------------------------------------------------------
# Export Top Configurations
# ---------------------------------------------------------
def export_top_configs(df, output_dir="plots"):
    if 'N_test' not in df.columns: return
    df_105 = df[df['N_test'] == 105].copy()
    if df_105.empty: return
    
    summary = []
    for model in df_105['Model'].unique():
        model_data = df_105[df_105['Model'] == model]
        if 'S_rate (Final Goal Retention Rate %)' in model_data.columns:
            top_3 = model_data.sort_values(by='S_rate (Final Goal Retention Rate %)', ascending=False).head(3)
            
            for i, (_, row) in enumerate(top_3.iterrows()):
                summary.append({
                    'Model': model,
                    'Rank': i + 1,
                    'N_train': row['N_train'],
                    'n_max': row['n_max'],
                    'Delta (n_max - N_train)': row['n_max'] - row['N_train'],
                    'Success Rate (%)': round(row['S_rate (Final Goal Retention Rate %)'], 2)
                })
                
    if summary:
        summary_df = pd.DataFrame(summary)
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, 'top_configs_summary.csv')
        summary_df.to_csv(out_path, index=False)
        print(f"\n[Success] Exported top hyperparameter configurations to: {out_path}")

# ---------------------------------------------------------
# Graph 1: OOD Survival Curves
# ---------------------------------------------------------
def plot_survival_curves(df, n_train, output_dir="plots"):
    df_base = filter_best_in_class(df, n_train).copy()
    
    if df_base.empty or 'S_rate (Final Goal Retention Rate %)' not in df_base.columns:
        print(f"[Warning] Insufficient data for Graph 1 (N_train={n_train}). Skipping.")
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    current_palette = {k: v for k, v in MODEL_COLORS.items() if k in df_base['Model'].unique()}
    
    sns.lineplot(
        data=df_base, x='N_test', y='S_rate (Final Goal Retention Rate %)', 
        hue='Model', palette=current_palette, marker='o', linewidth=2.5, ax=ax
    )
    
    ax.axhline(80, ls='--', color='gray', alpha=0.7, label='80% Success Threshold')
    ax.set_title(f'Zero-Shot Radius Scaling Survival (Trained N={n_train}, Best-in-Class n_max)')
    ax.set_xlabel('Test Population Density (N_test)')
    ax.set_ylabel('Final Goal Retention Rate (%)')
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend()
    
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, '1_Survival_Curves.pdf'))
    plt.close()

# ---------------------------------------------------------
# Graph 2a: Phase Diagram Heatmaps
# ---------------------------------------------------------
def plot_phase_diagrams(df, output_dir="plots"):
    if 'N_test' not in df.columns: return
    df_105 = df[df['N_test'] == 105].copy()
    
    if df_105.empty or (df_105['n_max'].nunique() < 2 and df_105['N_train'].nunique() < 2):
        print("[Warning] Not enough N_train / n_max variations to plot phase diagrams. Skipping Graph 2a.")
        return
        
    models = df_105['Model'].unique()
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 5), sharey=True)
    if len(models) == 1: axes = [axes]
    
    full_n_train = sorted(df_105['N_train'].unique())
    full_n_max = sorted(df_105['n_max'].unique())
    
    for i, model in enumerate(models):
        model_data = df_105[df_105['Model'] == model]
        if 'S_rate (Final Goal Retention Rate %)' not in model_data.columns: continue
        
        pivot = model_data.pivot_table(index='N_train', columns='n_max', values='S_rate (Final Goal Retention Rate %)', aggfunc='mean')
        idx = pd.Index(full_n_train, name='N_train')
        cols = pd.Index(full_n_max, name='n_max')
        pivot = pivot.reindex(index=idx, columns=cols).fillna(0.0)
        
        if 30 in pivot.index and 15 in pivot.columns:
            pivot.loc[30, 15] = np.nan
        
        sns.heatmap(
            pivot, ax=axes[i], cmap=PHASE_CMAP, vmin=0, vmax=100, 
            annot=True, fmt=".1f", cbar=(i == len(models)-1), cbar_kws={'label': 'Success Rate (%)'}
        )
        axes[i].set_title(f'{model} Robustness (N=105)')
        axes[i].invert_yaxis()
        
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '2a_Phase_Diagrams.pdf'))
    plt.close()

# ---------------------------------------------------------
# Graph 2b: Hyperparameter Trend Lines
# ---------------------------------------------------------
def plot_hyperparameter_trends(df, output_dir="plots"):
    if 'N_test' not in df.columns: return
    df_105 = df[df['N_test'] == 105].copy()
    if df_105.empty: return

    df_105['Delta (n_max - N_train)'] = df_105['n_max'] - df_105['N_train']
    models = df_105['Model'].unique()
    
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 5), sharey=True)
    if len(models) == 1: axes = [axes]

    for i, model in enumerate(models):
        model_data = df_105[df_105['Model'] == model].copy()
        if len(model_data) > 0 and 'S_rate (Final Goal Retention Rate %)' in model_data.columns:
            sns.lineplot(
                data=model_data, x='Delta (n_max - N_train)', y='S_rate (Final Goal Retention Rate %)', 
                hue='N_train', palette='tab10', marker='o', ax=axes[i]
            )
            axes[i].set_title(f'{model} Parameter Trends')
            axes[i].set_ylim(0, 105)
            axes[i].axvline(0, color='red', linestyle=':', alpha=0.6, label='Capacity Cliff (Delta = 0)')
            if i == 0: axes[i].legend(loc='lower left')
            axes[i].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '2b_Hyperparameter_Trends.pdf'))
    plt.close()

# ---------------------------------------------------------
# Graph 3: Critical Density Benchmark
# ---------------------------------------------------------
def plot_critical_density_bars(df, n_train=10, n_crit=50, output_dir="plots"):
    df_crit = filter_best_in_class(df, n_train)
    if df_crit.empty or 'N_test' not in df_crit.columns: return
    
    df_crit = df_crit[df_crit['N_test'] == n_crit].copy()
    if df_crit.empty: return

    req_cols = ['Yields_Cooperative', 'Yields_Forced_Displacement']
    if all(col in df_crit.columns for col in req_cols):
        df_crit['Cooperation Ratio'] = df_crit['Yields_Cooperative'] / (df_crit['Yields_Forced_Displacement'] + 1e-5)
    else:
        df_crit['Cooperation Ratio'] = 0.0
    
    metrics_to_plot = [
        'F_rate (Active Deadlock Frequency %)',
        'C_rate (Active Collision Frequency %)',
        'E_active (Active Mean Energy)',
        'Cooperation Ratio',
        'E_settled_max (Peak Yielding Force)'
    ]
    
    metrics_to_plot = [m for m in metrics_to_plot if m in df_crit.columns]
    if not metrics_to_plot: return

    df_normalized = df_crit.copy()
    for col in metrics_to_plot:
        max_val = df_crit[col].max()
        df_normalized[col] = df_crit[col] / max_val if max_val > 0 else 0.0

    df_melted = pd.melt(df_normalized, id_vars=['Model'], value_vars=metrics_to_plot, var_name='Metric', value_name='Max-Normalized Score')
    # Safely strip strings without index crashing
    df_melted['Metric'] = df_melted['Metric'].apply(lambda x: str(x).split(' (')[0].replace('_', ' '))

    fig, ax = plt.subplots(figsize=(12, 6))
    current_palette = {k: v for k, v in MODEL_COLORS.items() if k in df_melted['Model'].unique()}
    
    sns.barplot(data=df_melted, x='Metric', y='Max-Normalized Score', hue='Model', palette=current_palette, ax=ax)
    
    ax.axvline(2.5, color='black', linestyle='-', alpha=0.8, linewidth=1.5)
    ax.text(1, 1.05, 'Pathological Failure Indicators', ha='center', va='bottom', transform=ax.get_xaxis_transform(), fontweight='bold', fontsize=12)
    ax.text(3.5, 1.05, 'Emergent Success Indicators', ha='center', va='bottom', transform=ax.get_xaxis_transform(), fontweight='bold', fontsize=12)
    
    ax.set_title(f'Behavioral Strategies at Common Critical Density (N={n_crit})', y=1.12)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha='right')
    ax.set_ylabel('Proportion of Maximum Observed Value')
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, f'3_Critical_Density_N{n_crit}.pdf'))
    plt.close()

# ---------------------------------------------------------
# Graph 4: Behavioral Breakdowns
# ---------------------------------------------------------
def plot_behavioral_breakdowns(df, n_train, output_dir="plots"):
    df_base = filter_best_in_class(df, n_train).copy()
    if df_base.empty: return

    metrics = [
        ('C_rate (Active Collision Frequency %)', 'Collision Rate (%)'),
        ('F_rate (Active Deadlock Frequency %)', 'Deadlock / Freeze Rate (%)'),
        ('T_conv (Mean Steps to First Arrival)', 'Steps to First Arrival'),
        ('Yields_Cooperative', 'Total Cooperative Yields')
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
            palette=current_palette, marker='s', ax=ax, legend=(idx==0)
        )
        
        for model in df_base['Model'].unique():
            if model in MODEL_COLORS:
                color = MODEL_COLORS[model]
                model_df = df_base[df_base['Model'] == model].sort_values('N_test')
                if 'S_rate (Final Goal Retention Rate %)' in model_df.columns:
                    failing_points = model_df[model_df['S_rate (Final Goal Retention Rate %)'] < 80]
                    
                    if not failing_points.empty:
                        failure_onset_n = failing_points['N_test'].min()
                        ax.axvspan(failure_onset_n, model_df['N_test'].max(), color=color, alpha=0.1)
                        ax.axvline(failure_onset_n, color=color, linestyle=':', alpha=0.8)

        ax.set_title(y_label)
        ax.set_ylabel(y_label)
        ax.grid(True, linestyle='--', alpha=0.5)
        
    axes[2].set_xlabel('Test Population Density (N_test)')
    axes[3].set_xlabel('Test Population Density (N_test)')
    
    plt.suptitle(f'Pathological Breakdown Mechanics (Trained N={n_train}, Best-in-Class n_max)', fontsize=16, y=1.02)
    plt.tight_layout()
    
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, '4_Behavioral_Breakdowns.pdf'))
    plt.close()

# ---------------------------------------------------------
# Graph 5: Saturation Curve
# ---------------------------------------------------------
def plot_saturation_curve(df, output_dir="plots"):
    if 'N_test' not in df.columns: return
    df_105 = df[df['N_test'] == 105].copy()
    if df_105.empty or 'S_rate (Final Goal Retention Rate %)' not in df_105.columns: return

    fig, ax = plt.subplots(figsize=(8, 6))
    current_palette = {k: v for k, v in MODEL_COLORS.items() if k in df_105['Model'].unique()}
    
    sns.lineplot(
        data=df_105, x='n_max', y='S_rate (Final Goal Retention Rate %)', 
        hue='Model', palette=current_palette, marker='o', linewidth=2.5, errorbar=('ci', 95), ax=ax
    )
    
    ax.axhline(95, ls='--', color='gray', alpha=0.7, label='95% Saturation Threshold')
    ax.set_title('Context Window Saturation (Evaluated at N=105)')
    ax.set_xlabel('Context Window Size (n_max)')
    ax.set_ylabel('Mean Success Rate (%) Across All N_train')
    ax.set_ylim(0, 105)
    
    ax.set_xticks(sorted(df_105['n_max'].unique()))
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend()
    
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, '5_Saturation_Curve.pdf'))
    plt.close()

# ---------------------------------------------------------
# Graph 6: Radius Ablation Curve
# ---------------------------------------------------------
def plot_radius_ablation(df, n_train, output_dir="plots"):
    if 'Radius' not in df.columns or 'N_test' not in df.columns: return
    
    # Filter for the baseline N_train and max density stress test (N=105)
    # We DO NOT filter by best-in-class n_max here so we can plot them all as lines
    df_rad = df[(df['N_train'] == n_train) & (df['N_test'] == 105)].copy()
    if df_rad.empty: return
    
    models = df_rad['Model'].unique()
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 5), sharey=True)
    if len(models) == 1: axes = [axes]
    
    for i, model in enumerate(models):
        model_data = df_rad[df_rad['Model'] == model]
        
        # Plot lines hued by n_max
        sns.lineplot(
            data=model_data, x='Radius', y='S_rate (Final Goal Retention Rate %)', 
            hue='n_max', palette='tab10', marker='o', linewidth=2.5, ax=axes[i]
        )
        
        axes[i].set_title(f'{model} Radius & n_max Ablation\n(Trained N={n_train})')
        axes[i].set_xlabel('Sensor Radius (meters)')
        axes[i].set_ylim(0, 105)
        
        if i == 0:
            axes[i].set_ylabel('Success Rate at N_test=105 (%)')
        else:
            axes[i].set_ylabel('')
            
        radii = sorted(model_data['Radius'].unique())
        if radii:
            axes[i].set_xticks(radii)
            
        axes[i].grid(True, linestyle='--', alpha=0.5)
        axes[i].legend(title='n_max Capacity')
        
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, '6_Radius_Ablation.pdf'))
    plt.close()

# ---------------------------------------------------------
# Main Execution
# ---------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=".", help="Directory containing CSVs")
    parser.add_argument("--output-dir", type=str, default="plots", help="Directory for PDFs")
    parser.add_argument("--n-crit", type=int, default=80, help="Critical density N for Graph 3")
    parser.add_argument("--baseline-ntrain", type=int, default=4, help="N_train value for line graphs")
    
    args = parser.parse_args()
    
    print(f"Scanning '{args.data_dir}' for CSV files...\n")
    metrics_df = load_and_aggregate_data(args.data_dir)
    
    export_top_configs(metrics_df, args.output_dir)
    
    print("\nGenerating Graph 1: Survival Curves...")
    plot_survival_curves(metrics_df, args.baseline_ntrain, args.output_dir)
    
    print("Generating Graph 2a: Phase Diagrams...")
    plot_phase_diagrams(metrics_df, args.output_dir)
    
    print("Generating Graph 2b: Hyperparameter Trends...")
    plot_hyperparameter_trends(metrics_df, args.output_dir)
    
    print(f"Generating Graph 3: Critical Density Comparisons (N={args.n_crit})...")
    plot_critical_density_bars(metrics_df, args.baseline_ntrain, args.n_crit, args.output_dir)
    
    print("Generating Graph 4: Behavioral Breakdown Curves...")
    plot_behavioral_breakdowns(metrics_df, args.baseline_ntrain, args.output_dir)

    print("Generating Graph 5: Saturation Curve...")
    plot_saturation_curve(metrics_df, args.output_dir)
    
    print(f"Generating Graph 6: Radius Ablation (N_train={args.baseline_ntrain})...")
    plot_radius_ablation(metrics_df, args.baseline_ntrain, args.output_dir)
    
    print("\n[Success] All graphs generated and saved.")