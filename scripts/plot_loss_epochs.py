import matplotlib.pyplot as plt
import numpy as np

# =============================================================================
# Per-epoch training loss data from cell_output_AD.txt
# =============================================================================

task_names = ['Brain', 'Chest', 'Histo', 'Liver', 'OCT', 'RESC']

# LwF per-epoch losses
lwf_losses = [
    0.3151, 0.1503, 0.0960, 0.0805, 0.0593, 0.0622, 0.0395, 0.0426, 0.0358, 0.0246,
    0.2770, 0.1945, 0.1796, 0.1704, 0.1628, 0.1569, 0.1517, 0.1470, 0.1346, 0.1330,
    0.5580, 0.3316, 0.2421, 0.1877, 0.1767, 0.1544, 0.1198, 0.1261, 0.1061, 0.0909,
    0.6728, 0.3214, 0.2643, 0.2134, 0.1892, 0.1549, 0.1569, 0.1495, 0.1415, 0.1285,
    0.7531, 0.1833, 0.1085, 0.1010, 0.0887, 0.0667, 0.0652, 0.0580, 0.0712, 0.0737,
    0.6464, 0.2180, 0.1739, 0.1419, 0.1284, 0.0992, 0.1363, 0.0913, 0.1123, 0.0806,
]

# iCaRL per-epoch losses
icarl_losses = [
    0.2181, 0.1128, 0.0986, 0.0722, 0.0899, 0.0511, 0.0361, 0.0363, 0.0282, 0.0305,
    0.2099, 0.1541, 0.1162, 0.1341, 0.1042, 0.1033, 0.1164, 0.0907, 0.0866, 0.0834,
    0.4842, 0.3075, 0.2216, 0.1846, 0.1450, 0.1300, 0.1116, 0.1228, 0.0702, 0.0534,
    0.5190, 0.2411, 0.2039, 0.1650, 0.1345, 0.1361, 0.1091, 0.0988, 0.0921, 0.0889,
    0.3806, 0.0975, 0.0693, 0.0449, 0.0518, 0.0351, 0.0463, 0.0277, 0.0206, 0.0288,
    0.3553, 0.1668, 0.1466, 0.1093, 0.0963, 0.0903, 0.0652, 0.0844, 0.0650, 0.0852,
]

# DER++ per-epoch losses
derpp_losses = [
    0.8181, 0.5178, 0.4570, 0.4020, 0.3888, 0.3530, 0.3281, 0.2991, 0.2863, 0.2762,
    0.4645, 0.3796, 0.3461, 0.3236, 0.2999, 0.2918, 0.2815, 0.2756, 0.2614, 0.2628,
    1.0088, 0.9074, 0.8690, 0.8331, 0.7877, 0.7651, 0.7257, 0.6910, 0.6655, 0.6194,
    1.4776, 1.2997, 1.2159, 1.1739, 1.1262, 1.1047, 1.0417, 1.0793, 1.0360, 1.0177,
    1.5044, 1.3127, 1.2367, 1.2451, 1.2216, 1.1889, 1.0907, 1.1237, 1.1016, 1.0668,
    2.1041, 1.8227, 1.7042, 1.6415, 1.5352, 1.5139, 1.4591, 1.4479, 1.4352, 1.4018,
]

epochs = np.arange(0, 60)

# =============================================================================
# Create figure matching the reference style
# =============================================================================
fig, ax = plt.subplots(figsize=(14, 5.5))

# Plot lines
ax.plot(epochs, lwf_losses, color='#1A9E4D', linewidth=2.2, linestyle='-',
        label='LwF', marker='', zorder=3)
ax.plot(epochs, icarl_losses, color='#B8860B', linewidth=2.2, linestyle='--',
        label='iCaRL', marker='', zorder=3)
ax.plot(epochs, derpp_losses, color='#2E75B6', linewidth=2.2, linestyle='-.',
        label='DER++', marker='', zorder=3)

# Add vertical separators and task labels at the top
for i in range(1, 6):
    ax.axvline(x=i * 10 - 0.5, color='gray', linestyle=':', alpha=0.5, linewidth=1.0)

# Task labels at the top
for i, name in enumerate(task_names):
    ax.text(i * 10 + 4.5, ax.get_ylim()[1] * 0.92 if i == 0 else ax.get_ylim()[1] * 0.92,
            name, ha='center', va='bottom', fontsize=12, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='lightgray', alpha=0.3, edgecolor='none'))

# Adjust y-limit to make room for task labels
ax.set_ylim(0, 2.2)

# Re-place task labels at correct position after setting ylim
# Clear previous and re-draw
for i, name in enumerate(task_names):
    ax.text(i * 10 + 4.5, 2.08, name, ha='center', va='bottom', fontsize=12, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='lightgray', alpha=0.4, edgecolor='none'))

ax.set_ylim(0, 2.2)

# Axis labels
ax.set_xlabel('Training Epoch', fontsize=14)
ax.set_ylabel('Loss', fontsize=14)

# X-axis ticks: show epoch numbers and task separators
ax.set_xticks(np.arange(0, 60, 10))
ax.set_xticklabels([f'{i*10}' for i in range(6)], fontsize=10)

# Minor ticks for each epoch
ax.set_xticks(np.arange(0, 60, 1), minor=True)
ax.tick_params(axis='x', which='minor', length=2, color='lightgray')

# Grid
ax.grid(True, linestyle=':', alpha=0.3, linewidth=0.5)
ax.grid(True, which='minor', alpha=0.1, linewidth=0.3)

# Legend
ax.legend(fontsize=12, loc='upper right', framealpha=0.85,
          edgecolor='gray', fancybox=True)

# Title
ax.set_title('Training Loss Comparison Across Continual Learning Methods',
             fontsize=15, fontweight='bold', pad=25)

# Style
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('../outputs/training_loss_epochs.png', dpi=200, bbox_inches='tight')
plt.close()
print("Saved: outputs/training_loss_epochs.png")
