import matplotlib.pyplot as plt
import numpy as np

# =============================================================================
# Data from the experiment results (final accuracy matrix)
# =============================================================================

task_names = ['Brain AD', 'Chest AD', 'Histopath.', 'Liver AD', 'Retina OCT', 'Retina RESC']

# Accuracy matrices: rows = after training task T, cols = evaluated on task
# LwF
lwf = np.array([
    [83.1,    np.nan, np.nan, np.nan, np.nan, np.nan],
    [60.2,    94.8,   np.nan, np.nan, np.nan, np.nan],
    [47.0,    95.3,   84.3,   np.nan, np.nan, np.nan],
    [47.0,    95.3,   53.0,   95.8,   np.nan, np.nan],
    [47.0,    95.3,   53.0,   91.0,   100.0,  np.nan],
    [47.0,    95.3,   43.2,   89.8,   97.5,   97.4 ],
])

# iCaRL
icarl = np.array([
    [84.3,    np.nan, np.nan, np.nan, np.nan, np.nan],
    [79.5,    95.8,   np.nan, np.nan, np.nan, np.nan],
    [75.9,    95.9,   67.4,   np.nan, np.nan, np.nan],
    [84.3,    95.6,   62.3,   57.2,   np.nan, np.nan],
    [91.6,    95.4,   60.6,   57.8,   97.5,   np.nan],
    [84.3,    95.3,   56.4,   56.6,   97.5,   86.1 ],
])

# DER++
derpp = np.array([
    [86.7,    np.nan, np.nan, np.nan, np.nan, np.nan],
    [88.0,    95.6,   np.nan, np.nan, np.nan, np.nan],
    [55.4,    95.3,   50.4,   np.nan, np.nan, np.nan],
    [80.7,    95.4,   49.6,   89.8,   np.nan, np.nan],
    [75.9,    95.4,   49.6,   80.1,   97.5,   np.nan],
    [72.3,    95.6,   50.0,   57.8,   67.5,   87.8 ],
])

# =============================================================================
# Plot 1: Per-method, per-dataset accuracy evolution
# =============================================================================
methods = [
    ("LwF", lwf, '#E74C3C'),
    ("iCaRL", icarl, '#2ECC71'),
    ("DER++", derpp, '#3498DB'),
]

x_ticks = [f'T{i}\n({name.split()[0]})' for i, name in enumerate(task_names)]

fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), sharey=True)

for ax, (method_name, data, color) in zip(axes, methods):
    for task_idx in range(6):
        # Get accuracy values for this task across all training stages
        vals = data[:, task_idx]
        valid = ~np.isnan(vals)
        stages = np.where(valid)[0]

        if len(stages) > 0:
            marker = 'o'
            ls = '-'
            lw = 2.5
            alpha = 0.85
            if task_idx == 0:
                label = task_names[task_idx]
            else:
                label = task_names[task_idx]

            ax.plot(stages, vals[valid], marker=marker, linestyle=ls,
                    linewidth=lw, alpha=alpha, label=label, color=color)

    ax.set_xticks(range(6))
    ax.set_xticklabels(x_ticks, fontsize=9)
    ax.set_ylim(30, 105)
    ax.set_xlim(-0.3, 5.3)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.set_title(method_name, fontsize=14, fontweight='bold', color=color)
    ax.set_ylabel('Accuracy (%)', fontsize=11)
    ax.set_xlabel('After Training Stage →', fontsize=11)
    ax.legend(fontsize=7.5, loc='lower left', ncol=1,
              framealpha=0.8, edgecolor='gray')

plt.suptitle('Per-Dataset Accuracy During Continual Learning Training',
             fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('../outputs/accuracy_evolution_per_method.png', dpi=200, bbox_inches='tight')
plt.close()
print("Saved: outputs/accuracy_evolution_per_method.png")

# =============================================================================
# Plot 2: Comparison of final accuracy per dataset across methods
# =============================================================================
fig, ax = plt.subplots(figsize=(12, 6))

x = np.arange(len(task_names))
width = 0.25

colors = ['#E74C3C', '#2ECC71', '#3498DB']
labels = ['LwF', 'iCaRL', 'DER++']
data_final = [lwf[-1], icarl[-1], derpp[-1]]

for i, (method_name, final_vals, color) in enumerate(zip(labels, data_final, colors)):
    offset = (i - 1) * width
    bars = ax.bar(x + offset, final_vals, width, label=method_name,
                  color=color, alpha=0.85, edgecolor='white', linewidth=0.5)
    # Add value labels on bars
    for j, (val, bar) in enumerate(zip(final_vals, bars)):
        if not np.isnan(val):
            ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 1.5,
                    f'{val:.1f}', ha='center', va='bottom', fontsize=8.5,
                    fontweight='bold', color=color)

ax.set_xticks(x)
ax.set_xticklabels(task_names, fontsize=10)
ax.set_ylabel('Accuracy (%)', fontsize=12)
ax.set_title('Final Accuracy per Dataset After All 6 Tasks', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.set_ylim(0, 110)
ax.grid(True, axis='y', linestyle='--', alpha=0.4)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('../outputs/final_accuracy_comparison.png', dpi=200, bbox_inches='tight')
plt.close()
print("Saved: outputs/final_accuracy_comparison.png")

# =============================================================================
# Plot 3: AA and BWT comparison
# =============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

methods_names = ['LwF', 'iCaRL', 'DER++']
aa_vals = [78.36, 79.37, 71.84]
bwt_vals = [-17.05, -2.42, -15.38]
bar_colors = ['#E74C3C', '#2ECC71', '#3498DB']

# AA bar chart
bars1 = ax1.bar(methods_names, aa_vals, color=bar_colors, alpha=0.85,
                edgecolor='white', linewidth=0.5, width=0.5)
for bar, val in zip(bars1, aa_vals):
    ax1.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.8,
             f'{val:.2f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
ax1.set_ylabel('Average Accuracy (%)', fontsize=12)
ax1.set_title('Average Accuracy (AA)', fontsize=14, fontweight='bold')
ax1.set_ylim(0, 100)
ax1.grid(True, axis='y', linestyle='--', alpha=0.3)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

# BWT bar chart
colors_bwt = ['#E74C3C', '#2ECC71', '#3498DB']
bars2 = ax2.bar(methods_names, bwt_vals, color=colors_bwt, alpha=0.85,
                edgecolor='white', linewidth=0.5, width=0.5)
for bar, val in zip(bars2, bwt_vals):
    y_pos = bar.get_height() + (0.8 if val > 0 else -2.5)
    ax2.text(bar.get_x() + bar.get_width() / 2., y_pos,
             f'{val:.2f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
ax2.set_ylabel('Backward Transfer (%)', fontsize=12)
ax2.set_title('Backward Transfer (BWT)', fontsize=14, fontweight='bold')
ax2.axhline(y=0, color='gray', linestyle='-', linewidth=0.8)
ax2.set_ylim(-22, 5)
ax2.grid(True, axis='y', linestyle='--', alpha=0.3)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

plt.suptitle('Overall Performance Comparison', fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('../outputs/aa_bwt_comparison.png', dpi=200, bbox_inches='tight')
plt.close()
print("Saved: outputs/aa_bwt_comparison.png")

print("\nAll plots saved to outputs/")
