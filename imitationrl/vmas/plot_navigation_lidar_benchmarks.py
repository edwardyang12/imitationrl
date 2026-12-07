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

# Adapted for LIDAR model identifiers
MODEL_COLORS = {
    'MAPPOL': '#d62728',         
    'TRL': '#1f77b4', 
    'GATRL': '#2ca02c',          
    'GCNRL': "#89a02c",          
    'PTNL': "#a02c89"          
}

# Default "Best in Class" Rays for evaluation
BEST_IN_CLASS_RAYS = {
    'GATRL': 16,
    'GCNRL': 16,
    'PTNL': 16,
    'TRL': 16,   
    'MAPPOL': 16  
}

def filter_best_in_class(df, n_train):
    optimal_dfs = []
    for model, opt_rays in BEST_IN_CLASS_RAYS.items():
        subset = df[(df['Model'] == model) & (df['N_train'] == n_train) & (df['lidar_rays'] == opt_rays)]
        optimal_dfs.append(subset)
    if not optimal_dfs:
        return pd.DataFrame()
    return pd.concat(optimal_dfs, ignore_index=True)

c_nodes = [0.0, 0.1, 0.8, 0.9, 1.0]
c_colors = ["#1a1a1a", "#d62728", "#ffc107", "#2ca02c", "#1e7a1e"]
PHASE_CMAP = LinearSegmentedColormap.from_list("custom_phase", list(zip(c_nodes, c_colors)))

# ---------------------------------------------------------
# Bulletproof Data Ingestion (Updated for Lidar Tag Parsing)
# ---------------------------------------------------------
def load_and_aggregate_data(data_dir):
    all_dataframes = []
    csv_files = glob.glob(os.path.join(data_dir, "*.csv"))
    
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in '{data_dir}'")
        
    for file_path in csv_files:
        filename = os.path.basename(file_path)
        
        if filename == "top_configs_summary.csv" or (filename[0].isdigit() and filename[1] == "_"):
            continue
            
        try:
            # Parse naming convention: Model_Ntrain_Rays__inference_metrics.csv
            prefix_part = filename.split('__')[0] if '__' in filename else filename.replace('.csv', '')
            parts = prefix_part.split('_')
            
            if len(parts) < 3:
                continue
                
            model_name = parts[0]
            n_train = int(parts[1])
            lidar_rays = int(parts[2])
            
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
            df['lidar_rays'] = lidar_rays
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
    df_max_test = df[df['N_test'] == df['N_test'].max()].copy()
    if df_max_test.empty: return
    
    summary = []
    for model in df_max_test['Model'].unique():
        model_data = df_max_test[df_max_test['Model'] == model]
        if 'S_rate (Final Goal Retention Rate %)' in model_data.columns:
            top_3 = model_data.sort_values(by='S_rate (Final Goal Retention Rate %)', ascending=False).head(3)
            
            for i, (_, row) in enumerate(top_3.iterrows()):
                summary.append({
                    'Model': model,
                    'Rank': i + 1,
                    'N_train': row['N_train'],
                    'Lidar_Rays': row['lidar_rays'],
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
    ax.set_title(f'Zero-Shot Lidar Scaling Survival (Trained N={n_train}, Best-in-Class Rays)')
    ax.set_xlabel('Test Population Density (N_test)')
    ax.set_ylabel('Final Goal Retention Rate (%)')
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend()
    
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, '1_Survival_Curves.pdf'))
    plt.close()

# ---------------------------------------------------------
# Graph 2a: Phase Diagram Heatmaps (N_train vs lidar_rays)
# ---------------------------------------------------------
def plot_phase_diagrams(df, output_dir="plots"):
    if 'N_test' not in df.columns: return
    df_eval = df[df['N_test'] == df['N_test'].max()].copy()
    
    if df_eval.empty or (df_eval['lidar_rays'].nunique() < 2 and df_eval['N_train'].nunique() < 2):
        print("[Warning] Not enough N_train / lidar_rays variations to plot phase diagrams. Skipping Graph 2a.")
        return
        
    models = df_eval['Model'].unique()
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 5), sharey=True)
    if len(models) == 1: axes = [axes]
    
    full_n_train = sorted(df_eval['N_train'].unique())
    full_lidar_rays = sorted(df_eval['lidar_rays'].unique())
    
    for i, model in enumerate(models):
        model_data = df_eval[df_eval['Model'] == model]
        if 'S_rate (Final Goal Retention Rate %)' not in model_data.columns: continue
        
        pivot = model_data.pivot_table(index='N_train', columns='lidar_rays', values='S_rate (Final Goal Retention Rate %)', aggfunc='mean')
        idx = pd.Index(full_n_train, name='N_train')
        cols = pd.Index(full_lidar_rays, name='Lidar Rays')
        pivot = pivot.reindex(index=idx, columns=cols).fillna(0.0)
        
        sns.heatmap(
            pivot, ax=axes[i], cmap=PHASE_CMAP, vmin=0, vmax=100, 
            annot=True, fmt=".1f", cbar=(i == len(models)-1), cbar_kws={'label': 'Success Rate (%)'}
        )
        axes[i].set_title(f'{model} Robustness (N={df_eval["N_test"].max()})')
        axes[i].invert_yaxis()
        
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '2a_Phase_Diagrams.pdf'))
    plt.close()

# ---------------------------------------------------------
# Graph 2b: Hyperparameter Trend Lines
# ---------------------------------------------------------
def plot_hyperparameter_trends(df, output_dir="plots"):
    if 'N_test' not in df.columns: return
    df_eval = df[df['N_test'] == df['N_test'].max()].copy()
    if df_eval.empty: return

    models = df_eval['Model'].unique()
    
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 5), sharey=True)
    if len(models) == 1: axes = [axes]

    for i, model in enumerate(models):
        model_data = df_eval[df_eval['Model'] == model].copy()
        if len(model_data) > 0 and 'S_rate (Final Goal Retention Rate %)' in model_data.columns:
            sns.lineplot(
                data=model_data, x='lidar_rays', y='S_rate (Final Goal Retention Rate %)', 
                hue='N_train', palette='tab10', marker='o', ax=axes[i]
            )
            axes[i].set_title(f'{model} Lidar Resolution Trends')
            axes[i].set_xlabel('Lidar Rays')
            axes[i].set_ylim(0, 105)
            axes[i].set_xticks(sorted(model_data['lidar_rays'].unique()))
            if i == 0: axes[i].legend(loc='lower right', title='N_train')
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
    
    plt.suptitle(f'Pathological Breakdown Mechanics (Trained N={n_train}, Best-in-Class Rays)', fontsize=16, y=1.02)
    plt.tight_layout()
    
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, '4_Behavioral_Breakdowns.pdf'))
    plt.close()

# ---------------------------------------------------------
# Graph 5: Lidar Saturation Curve
# ---------------------------------------------------------
def plot_saturation_curve(df, output_dir="plots"):
    if 'N_test' not in df.columns: return
    df_eval = df[df['N_test'] == df['N_test'].max()].copy()
    if df_eval.empty or 'S_rate (Final Goal Retention Rate %)' not in df_eval.columns: return

    fig, ax = plt.subplots(figsize=(8, 6))
    current_palette = {k: v for k, v in MODEL_COLORS.items() if k in df_eval['Model'].unique()}
    
    sns.lineplot(
        data=df_eval, x='lidar_rays', y='S_rate (Final Goal Retention Rate %)', 
        hue='Model', palette=current_palette, marker='o', linewidth=2.5, errorbar=('ci', 95), ax=ax
    )
    
    ax.axhline(95, ls='--', color='gray', alpha=0.7, label='95% Saturation Threshold')
    ax.set_title(f'Lidar Resolution Saturation (Evaluated at N={df_eval["N_test"].max()})')
    ax.set_xlabel('Lidar Rays')
    ax.set_ylabel('Mean Success Rate (%) Across All N_train')
    ax.set_ylim(0, 105)
    
    ax.set_xticks(sorted(df_eval['lidar_rays'].unique()))
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend()
    
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, '5_Lidar_Saturation_Curve.pdf'))
    plt.close()

# ---------------------------------------------------------
# Graph 6: Ray Ablation Curve (Specific N_Train)
# ---------------------------------------------------------
def plot_ray_ablation(df, n_train, output_dir="plots"):
    if 'lidar_rays' not in df.columns or 'N_test' not in df.columns: return
    
    # Filter for the baseline N_train and max density
    df_ray = filter_best_in_class(df, n_train).copy()
    
    # Wait, filter_best_in_class filters strictly to optimal lidar rays (16). 
    # To plot an ablation over ALL rays, we must grab all rays for this N_train!
    df_ray = df[(df['N_train'] == n_train) & (df['N_test'] == df['N_test'].max())].copy()
    if df_ray.empty: return
    
    fig, ax = plt.subplots(figsize=(8, 6))
    current_palette = {k: v for k, v in MODEL_COLORS.items() if k in df_ray['Model'].unique()}
    
    sns.lineplot(
        data=df_ray, x='lidar_rays', y='S_rate (Final Goal Retention Rate %)', 
        hue='Model', palette=current_palette, marker='o', linewidth=2.5, ax=ax
    )
    
    ax.set_title(f'Sensor Resolution Ablation (Trained N={n_train}, Tested N={df_ray["N_test"].max()})')
    ax.set_xlabel('Number of Lidar Rays')
    ax.set_ylabel('Final Goal Retention Rate (%)')
    ax.set_ylim(0, 105)
    
    rays = sorted(df_ray['lidar_rays'].unique())
    if rays:
        ax.set_xticks(rays)
        
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend()
    
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, '6_Ray_Ablation.pdf'))
    plt.close()

# ---------------------------------------------------------
# Main Execution
# ---------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=".", help="Directory containing CSVs")
    parser.add_argument("--output-dir", type=str, default="plots", help="Directory for PDFs")
    parser.add_argument("--n-crit", type=int, default=80, help="Critical density N for Graph 3")
    parser.add_argument("--baseline-ntrain", type=int, default=10, help="N_train value for line graphs")
    
    args = parser.parse_args()
    
    print(f"Scanning '{args.data_dir}' for CSV files...\n")
    try:
        metrics_df = load_and_aggregate_data(args.data_dir)
    except Exception as e:
        print(f"Error loading data: {e}")
        exit(1)
        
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
    
    print(f"Generating Graph 6: Ray Ablation (N_train={args.baseline_ntrain})...")
    plot_ray_ablation(metrics_df, args.baseline_ntrain, args.output_dir)
    
    print("\n[Success] All graphs generated and saved.")