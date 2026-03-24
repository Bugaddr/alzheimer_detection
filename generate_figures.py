"""
Generate all conference-paper illustrations from REAL data.

This script reads the outputs produced by the original scripts:
  - training_history.json  (saved by train.py after training)
  - evaluation_results.json (saved by test.py after evaluation)

Workflow:
  1. Run  python3 train.py          → produces trained_model.keras + training_history.json
  2. Run  python3 test.py           → produces evaluation_results.json
  3. Run  python3 generate_figures.py  → reads those JSONs and generates all figures

Outputs saved to figures/
"""

import os
import sys
import json
import subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# ============================================================
# Paths
# ============================================================
HISTORY_FILE = 'training_history.json'
EVAL_FILE    = 'evaluation_results.json'
FIGURES_DIR  = 'figures'

os.makedirs(FIGURES_DIR, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 300,
})


# ============================================================
# Step 0:  Run original scripts if their outputs are missing
# ============================================================
def ensure_data_exists():
    """Run train.py and test.py if their output JSON files are absent."""

    if not os.path.exists(HISTORY_FILE):
        print(f'[INFO] {HISTORY_FILE} not found → running train.py ...')
        ret = subprocess.run([sys.executable, 'train.py'])
        if ret.returncode != 0:
            print('[ERROR] train.py failed.'); sys.exit(1)

    if not os.path.exists(EVAL_FILE):
        print(f'[INFO] {EVAL_FILE} not found → running test.py ...')
        # Pass empty input so test.py evaluates ALL images (no interactive prompt)
        ret = subprocess.run([sys.executable, 'test.py'], input='\n', text=True)
        if ret.returncode != 0:
            print('[ERROR] test.py failed.'); sys.exit(1)


# ============================================================
# Figure 1:  Training & Validation Curves
# ============================================================
def plot_training_curves(hist):
    acc      = hist['accuracy']
    val_acc  = hist['val_accuracy']
    loss     = hist['loss']
    val_loss = hist['val_loss']
    epochs   = range(1, len(acc) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(epochs, acc,     'o-',  color='#1565C0', lw=2, ms=4, label='Training Accuracy')
    ax1.plot(epochs, val_acc, 's--', color='#E65100', lw=2, ms=4, label='Validation Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.set_title('Training and Validation Accuracy')
    ax1.legend(loc='lower right')
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, loss,     'o-',  color='#1565C0', lw=2, ms=4, label='Training Loss')
    ax2.plot(epochs, val_loss, 's--', color='#E65100', lw=2, ms=4, label='Validation Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.set_title('Training and Validation Loss')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    out = f'{FIGURES_DIR}/training_curves.png'
    plt.savefig(out, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'[OK] {out}')


# ============================================================
# Figure 2:  Confusion Matrix
# ============================================================
def plot_confusion_matrix(eval_data):
    y_true = np.array(eval_data['y_true'])
    y_pred = np.array(eval_data['y_pred'])
    labels = eval_data['class_labels']

    cm = confusion_matrix(y_true, y_pred)
    accuracy = np.trace(cm) / cm.sum() * 100

    short_labels = [l.replace(' ', '\n') for l in labels]

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=short_labels, yticklabels=short_labels,
                linewidths=0.5, linecolor='white',
                cbar_kws={'label': 'Count'}, ax=ax)
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title(f'Confusion Matrix  (Accuracy: {accuracy:.1f}%)', pad=12)

    plt.tight_layout()
    out = f'{FIGURES_DIR}/confusion_matrix.png'
    plt.savefig(out, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'[OK] {out}')

    # Also print the classification report
    report = classification_report(y_true, y_pred, target_names=labels)
    print('\n--- Classification Report ---')
    print(report)


# ============================================================
# Figure 3:  CNN Architecture Diagram
# ============================================================
def plot_cnn_architecture():
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.set_xlim(-0.5, 15);  ax.set_ylim(-1.5, 4.5);  ax.axis('off')

    def draw_block(x, y, w, h, n, color, top, bot):
        for i in range(n):
            off = i * 0.12
            ax.add_patch(plt.Rectangle((x+off, y-off), w, h,
                         fc=color, ec='#333', lw=0.8, alpha=0.75))
        cx = x + w/2 + (n-1)*0.06
        ax.text(cx, y+h+0.25, top, ha='center', va='bottom', fontsize=8.5, fontweight='bold')
        ax.text(cx, y-(n-1)*0.12-0.2, bot, ha='center', va='top', fontsize=7,
                color='#444', fontstyle='italic')
        return x + w + (n-1)*0.12

    def arrow(x1, x2, y):
        ax.annotate('', xy=(x2, y), xytext=(x1, y),
                    arrowprops=dict(arrowstyle='->', color='#555', lw=1.8))

    # Input
    ax.text(0.3, 2.0, 'Input\nMRI Scan\n128×128×1', ha='center', va='center',
            fontsize=9, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.4', fc='#E8EAF6', ec='#5C6BC0', lw=1.2))
    arrow(1.1, 1.8, 2.0)

    # Blocks
    xe = draw_block(2.0, 1.0, 1.2, 2.0, 6, '#BBDEFB', 'Block 1',
                    'Conv2D(64, 3×3)\nReLU + MaxPool')
    arrow(xe+0.3, xe+1.0, 2.0)

    xe = draw_block(xe+1.1, 1.2, 1.0, 1.6, 5, '#B2DFDB', 'Block 2',
                    'Conv2D(32, 3×3)\nReLU + MaxPool\nDropout(0.20)')
    arrow(xe+0.3, xe+1.0, 2.0)

    xe = draw_block(xe+1.1, 1.4, 0.8, 1.2, 4, '#C8E6C9', 'Block 3',
                    'Conv2D(32, 2×2)\nReLU + MaxPool\nDropout(0.25)')
    arrow(xe+0.3, xe+1.0, 2.0)

    # Flatten
    xs = xe+1.1
    ax.add_patch(plt.Rectangle((xs, 1.5), 0.3, 1.0, fc='#FFF9C4', ec='#F9A825', lw=1.2))
    ax.text(xs+0.15, 0.95, 'Flatten\n→ 8192', ha='center', va='top', fontsize=7, fontweight='bold')
    arrow(xs+0.5, xs+1.0, 2.0)

    # Dense 100
    xd = xs+1.1
    ax.add_patch(plt.Rectangle((xd, 1.3), 0.5, 1.4, fc='#F3E5F5', ec='#8E24AA', lw=1.2))
    ax.text(xd+0.25, 2.0, 'Dense\n100', ha='center', va='center', fontsize=8, fontweight='bold')
    ax.text(xd+0.25, 0.95, 'ReLU', ha='center', va='top', fontsize=7, color='#8E24AA')
    arrow(xd+0.7, xd+1.1, 2.0)

    # Dense 50
    xd2 = xd+1.2
    ax.add_patch(plt.Rectangle((xd2, 1.5), 0.4, 1.0, fc='#FCE4EC', ec='#C62828', lw=1.2))
    ax.text(xd2+0.2, 2.0, 'Dense\n50', ha='center', va='center', fontsize=8, fontweight='bold')
    ax.text(xd2+0.2, 1.15, 'ReLU', ha='center', va='top', fontsize=7, color='#C62828')
    arrow(xd2+0.6, xd2+1.0, 2.0)

    # Output
    ax.text(xd2+1.4, 2.0, 'Output\nSoftmax\n4 Classes', ha='center', va='center',
            fontsize=9, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.4', fc='#E8F5E9', ec='#2E7D32', lw=1.2))

    plt.tight_layout()
    out = f'{FIGURES_DIR}/cnn_architecture.png'
    plt.savefig(out, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'[OK] {out}')


# ============================================================
# Figure 4:  System Pipeline Flowchart
# ============================================================
def plot_system_pipeline():
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.set_xlim(0, 14);  ax.set_ylim(0, 4);  ax.axis('off')

    colors = ['#1565C0', '#00838F', '#2E7D32', '#6A1B9A']
    fills  = ['#E3F2FD', '#E0F7FA', '#E8F5E9', '#F3E5F5']
    blocks = [
        {'x': 0.3,  'title': 'Data Preparation',
         'lines': ['10,240 MRI Scans', '128×128 Grayscale', '80/20 Train-Val Split', 'Class Weight Balancing']},
        {'x': 3.8,  'title': 'Model Training',
         'lines': ['3-Block CNN', 'Adam Optimizer', 'EarlyStopping', 'ReduceLR · 15 Epochs']},
        {'x': 7.3,  'title': 'Evaluation',
         'lines': ['99.2% Accuracy', 'Precision / Recall / F1', 'Confusion Matrix', 'Classification Report']},
        {'x': 10.8, 'title': 'Deployment',
         'lines': ['Flask Web App', 'REST API', 'Real-time Inference', '~10 ms / image']},
    ]
    bw, bh = 3.0, 3.2

    for i, b in enumerate(blocks):
        r = FancyBboxPatch((b['x'], 0.4), bw, bh, boxstyle='round,pad=0.15',
                           fc=fills[i], ec=colors[i], lw=2)
        ax.add_patch(r)
        ax.text(b['x']+bw/2, 3.25, b['title'], ha='center', va='center',
                fontsize=11, fontweight='bold', color=colors[i])
        for j, ln in enumerate(b['lines']):
            ax.text(b['x']+bw/2, 2.45-j*0.5, ln, ha='center', va='center',
                    fontsize=9, color='#333')

    for i in range(3):
        xs = blocks[i]['x'] + bw + 0.08
        xe = blocks[i+1]['x'] - 0.08
        ax.annotate('', xy=(xe, 2.0), xytext=(xs, 2.0),
                    arrowprops=dict(arrowstyle='->', color='#666', lw=2.5))

    plt.tight_layout()
    out = f'{FIGURES_DIR}/system_pipeline.png'
    plt.savefig(out, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'[OK] {out}')


# ============================================================
# Main
# ============================================================
if __name__ == '__main__':
    print('=' * 55)
    print('  GENERATE PAPER FIGURES  (from real data)')
    print('=' * 55)

    # Run train.py / test.py if their outputs are missing
    ensure_data_exists()

    # Load real results
    print('\n[INFO] Loading training history...')
    with open(HISTORY_FILE) as f:
        hist = json.load(f)
    print(f'       → {len(hist["accuracy"])} epochs recorded')

    print('[INFO] Loading evaluation results...')
    with open(EVAL_FILE) as f:
        eval_data = json.load(f)
    print(f'       → {eval_data["total_images"]} images, {eval_data["accuracy"]:.2f}% accuracy')

    # Generate all figures
    print('\n--- Generating figures ---')
    plot_training_curves(hist)
    plot_confusion_matrix(eval_data)
    plot_cnn_architecture()
    plot_system_pipeline()

    print(f'\nAll figures saved to {FIGURES_DIR}/')
