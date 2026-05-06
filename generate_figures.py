import os
import re
import sys
import json
import subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support, accuracy_score

# ============================================================
# Paths
# ============================================================
HISTORY_FILE  = 'data/training_history.json'
EVAL_FILE     = 'data/evaluation_results.json'
FIGURES_DIR   = 'figures'
DATASET_DIR   = 'mri_images'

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
    if not os.path.exists(HISTORY_FILE):
        print(f'[INFO] {HISTORY_FILE} not found -> running train.py ...')
        ret = subprocess.run([sys.executable, 'train.py'])
        if ret.returncode != 0:
            print('[ERROR] train.py failed.'); sys.exit(1)

    if not os.path.exists(EVAL_FILE):
        print(f'[INFO] {EVAL_FILE} not found -> running test.py ...')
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

    ax.text(0.3, 2.0, 'Input\nMRI Scan\n128×128×1', ha='center', va='center',
            fontsize=9, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.4', fc='#E8EAF6', ec='#5C6BC0', lw=1.2))
    arrow(1.1, 1.8, 2.0)

    xe = draw_block(2.0, 1.0, 1.2, 2.0, 6, '#BBDEFB', 'Block 1',
                    'Conv2D(64, 3×3)\nReLU + MaxPool')
    arrow(xe+0.3, xe+1.0, 2.0)

    xe = draw_block(xe+1.1, 1.2, 1.0, 1.6, 5, '#B2DFDB', 'Block 2',
                    'Conv2D(32, 3×3)\nReLU + MaxPool\nDropout(0.20)')
    arrow(xe+0.3, xe+1.0, 2.0)

    xe = draw_block(xe+1.1, 1.4, 0.8, 1.2, 4, '#C8E6C9', 'Block 3',
                    'Conv2D(32, 2×2)\nReLU + MaxPool\nDropout(0.25)')
    arrow(xe+0.3, xe+1.0, 2.0)

    xs = xe+1.1
    ax.add_patch(plt.Rectangle((xs, 1.5), 0.3, 1.0, fc='#FFF9C4', ec='#F9A825', lw=1.2))
    ax.text(xs+0.15, 0.95, 'Flatten\n→ 8192', ha='center', va='top', fontsize=7, fontweight='bold')
    arrow(xs+0.5, xs+1.0, 2.0)

    xd = xs+1.1
    ax.add_patch(plt.Rectangle((xd, 1.3), 0.5, 1.4, fc='#F3E5F5', ec='#8E24AA', lw=1.2))
    ax.text(xd+0.25, 2.0, 'Dense\n100', ha='center', va='center', fontsize=8, fontweight='bold')
    ax.text(xd+0.25, 0.95, 'ReLU', ha='center', va='top', fontsize=7, color='#8E24AA')
    arrow(xd+0.7, xd+1.1, 2.0)

    xd2 = xd+1.2
    ax.add_patch(plt.Rectangle((xd2, 1.5), 0.4, 1.0, fc='#FCE4EC', ec='#C62828', lw=1.2))
    ax.text(xd2+0.2, 2.0, 'Dense\n50', ha='center', va='center', fontsize=8, fontweight='bold')
    ax.text(xd2+0.2, 1.15, 'ReLU', ha='center', va='top', fontsize=7, color='#C62828')
    arrow(xd2+0.6, xd2+1.0, 2.0)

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
def plot_system_pipeline(eval_data, hist):
    # --- Compute real stats ---
    total_train = 0
    for label in eval_data['class_labels']:
        d = os.path.join(DATASET_DIR, 'train', label)
        if os.path.isdir(d):
            total_train += len(os.listdir(d))
    total_images = total_train + eval_data['total_images']
    acc = eval_data['accuracy']
    n_epochs = len(hist['accuracy'])
    ms_per_img = (eval_data['processing_time'] / eval_data['total_images']) * 1000

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.set_xlim(0, 14);  ax.set_ylim(0, 4);  ax.axis('off')

    colors = ['#1565C0', '#00838F', '#2E7D32', '#6A1B9A']
    fills  = ['#E3F2FD', '#E0F7FA', '#E8F5E9', '#F3E5F5']
    blocks = [
        {'x': 0.3,  'title': 'Data Preparation',
         'lines': [f'{total_images:,} MRI Scans', '128×128 Grayscale', '80/20 Train-Val Split', 'Class Weight Balancing']},
        {'x': 3.8,  'title': 'Model Training',
         'lines': ['3-Block CNN', 'Adam Optimizer', 'EarlyStopping', f'ReduceLR · {n_epochs} Epochs']},
        {'x': 7.3,  'title': 'Evaluation',
         'lines': [f'{acc:.1f}% Accuracy', 'Precision / Recall / F1', 'Confusion Matrix', 'Classification Report']},
        {'x': 10.8, 'title': 'Deployment',
         'lines': ['Flask Web App', 'REST API', 'Real-time Inference', f'~{ms_per_img:.1f} ms / image']},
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
# Figure 5:  Classification Metrics Table
# ============================================================
def plot_metrics_table(eval_data):
    y_true = np.array(eval_data['y_true'])
    y_pred = np.array(eval_data['y_pred'])
    labels = eval_data['class_labels']

    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, zero_division=0)

    # Per-class accuracy
    per_class_acc = []
    for i in range(len(labels)):
        mask = y_true == i
        if mask.sum() > 0:
            per_class_acc.append(np.sum(y_pred[mask] == i) / mask.sum())
        else:
            per_class_acc.append(0.0)

    overall_acc = accuracy_score(y_true, y_pred)

    # Build table data
    col_labels = ['Class', 'Support', 'Accuracy', 'Precision', 'Recall', 'F1-Score']
    cell_data = []
    for i, name in enumerate(labels):
        cell_data.append([
            name,
            str(int(support[i])),
            f'{per_class_acc[i]*100:.2f}%',
            f'{precision[i]*100:.2f}%',
            f'{recall[i]*100:.2f}%',
            f'{f1[i]*100:.2f}%',
        ])

    # Weighted averages
    w_prec = np.average(precision, weights=support)
    w_rec  = np.average(recall, weights=support)
    w_f1   = np.average(f1, weights=support)
    cell_data.append([
        'Weighted Avg',
        str(int(support.sum())),
        f'{overall_acc*100:.2f}%',
        f'{w_prec*100:.2f}%',
        f'{w_rec*100:.2f}%',
        f'{w_f1*100:.2f}%',
    ])

    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.axis('off')
    ax.set_title('Classification Performance Metrics', fontsize=14, fontweight='bold', pad=20)

    table = ax.table(
        cellText=cell_data,
        colLabels=col_labels,
        cellLoc='center',
        loc='center',
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.8)

    # Style header
    for j in range(len(col_labels)):
        cell = table[0, j]
        cell.set_facecolor('#1565C0')
        cell.set_text_props(color='white', fontweight='bold')

    # Style rows
    for i in range(1, len(cell_data) + 1):
        for j in range(len(col_labels)):
            cell = table[i, j]
            if i == len(cell_data):  # last row (weighted avg)
                cell.set_facecolor('#E3F2FD')
                cell.set_text_props(fontweight='bold')
            elif i % 2 == 0:
                cell.set_facecolor('#F5F5F5')
            else:
                cell.set_facecolor('white')

    plt.tight_layout()
    out = f'{FIGURES_DIR}/metrics_table.png'
    plt.savefig(out, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'[OK] {out}')


# ============================================================
# Figure 6:  Sample MRI Scans (one from each class)
# ============================================================
def plot_sample_scans():
    labels = ['Mild Impairment', 'Moderate Impairment', 'No Impairment', 'Very Mild Impairment']
    colors = ['#FF9800', '#F44336', '#4CAF50', '#FFC107']

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    fig.suptitle('Representative MRI Brain Scans by Classification', fontsize=14, fontweight='bold', y=1.02)

    for idx, (label, color) in enumerate(zip(labels, colors)):
        # Try test set first, then train set
        for split in ['test', 'train']:
            folder = os.path.join(DATASET_DIR, split, label)
            if os.path.isdir(folder):
                files = sorted([f for f in os.listdir(folder)
                               if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                if files:
                    img_path = os.path.join(folder, files[0])
                    img = Image.open(img_path).convert('L')
                    axes[idx].imshow(np.array(img), cmap='gray', aspect='equal')
                    axes[idx].set_title(label, fontsize=10, fontweight='bold', color=color, pad=8)
                    axes[idx].axis('off')

                    # Add colored border
                    for spine in axes[idx].spines.values():
                        spine.set_edgecolor(color)
                        spine.set_linewidth(3)
                        spine.set_visible(True)
                    break

    plt.tight_layout()
    out = f'{FIGURES_DIR}/sample_scans.png'
    plt.savefig(out, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'[OK] {out}')


# ============================================================
# Figure 7:  Dataset Distribution (Pie + Bar)
# ============================================================
def plot_dataset_distribution():
    labels = ['Mild Impairment', 'Moderate Impairment', 'No Impairment', 'Very Mild Impairment']
    colors = ['#FF9800', '#F44336', '#4CAF50', '#FFC107']

    train_counts = []
    test_counts = []
    for label in labels:
        train_dir = os.path.join(DATASET_DIR, 'train', label)
        test_dir  = os.path.join(DATASET_DIR, 'test', label)
        train_counts.append(len(os.listdir(train_dir)) if os.path.isdir(train_dir) else 0)
        test_counts.append(len(os.listdir(test_dir)) if os.path.isdir(test_dir) else 0)

    short_labels = [l.replace(' ', '\n') for l in labels]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Pie chart - training set
    total = sum(train_counts)
    pct = [f'{c}\n({c/total*100:.1f}%)' for c in train_counts]
    wedges, texts, autotexts = ax1.pie(
        train_counts, labels=labels, colors=colors, autopct='%1.1f%%',
        startangle=90, pctdistance=0.75, textprops={'fontsize': 9}
    )
    for t in autotexts:
        t.set_fontsize(9)
        t.set_fontweight('bold')
    ax1.set_title(f'Training Set Distribution\n({total:,} total images)', fontsize=12, fontweight='bold')

    # Bar chart - train vs test
    x = np.arange(len(labels))
    w = 0.35
    bars1 = ax2.bar(x - w/2, train_counts, w, label='Train', color='#1565C0', alpha=0.85)
    bars2 = ax2.bar(x + w/2, test_counts,  w, label='Test',  color='#E65100', alpha=0.85)

    ax2.set_ylabel('Number of Images')
    ax2.set_title('Dataset Split: Train vs Test', fontsize=12, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=9)
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)

    # Add count labels on bars
    for bar in bars1:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30,
                 str(int(bar.get_height())), ha='center', va='bottom', fontsize=8, fontweight='bold')
    for bar in bars2:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30,
                 str(int(bar.get_height())), ha='center', va='bottom', fontsize=8, fontweight='bold')

    plt.tight_layout()
    out = f'{FIGURES_DIR}/dataset_distribution.png'
    plt.savefig(out, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'[OK] {out}')


# ============================================================
# Figure 8:  Per-Class Accuracy Bar Chart
# ============================================================
def plot_per_class_accuracy(eval_data):
    y_true = np.array(eval_data['y_true'])
    y_pred = np.array(eval_data['y_pred'])
    labels = eval_data['class_labels']
    colors = ['#FF9800', '#F44336', '#4CAF50', '#FFC107']

    accuracies = []
    counts = []
    for i in range(len(labels)):
        mask = y_true == i
        n = mask.sum()
        counts.append(n)
        if n > 0:
            accuracies.append(np.sum(y_pred[mask] == i) / n * 100)
        else:
            accuracies.append(0.0)

    overall = accuracy_score(y_true, y_pred) * 100

    fig, ax = plt.subplots(figsize=(8, 5))
    short_labels = [l.replace(' ', '\n') for l in labels]
    x = np.arange(len(labels))

    bars = ax.bar(x, accuracies, color=colors, edgecolor='#333', linewidth=0.8, width=0.6)

    # Overall accuracy line
    ax.axhline(y=overall, color='#1565C0', linestyle='--', lw=2, label=f'Overall: {overall:.1f}%')

    # Value labels on bars
    for bar, acc, n in zip(bars, accuracies, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{acc:.1f}%\n(n={n})', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Per-Class Test Accuracy', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=10)
    ax.set_ylim(0, 110)
    ax.legend(fontsize=11, loc='lower right')
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    out = f'{FIGURES_DIR}/per_class_accuracy.png'
    plt.savefig(out, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'[OK] {out}')


# ============================================================
# Figure 9:  Application Flowchart
# ============================================================
def plot_flowchart(eval_data):
    acc = eval_data['accuracy']
    ms_per_img = (eval_data['processing_time'] / eval_data['total_images']) * 1000

    fig, ax = plt.subplots(figsize=(12, 14))
    ax.set_xlim(0, 12); ax.set_ylim(0, 14); ax.axis('off')
    ax.set_title('System Flowchart – Alzheimer Detection Pipeline', fontsize=14, fontweight='bold', pad=15)

    def draw_box(x, y, w, h, text, fc, ec, style='round,pad=0.12', fs=10):
        box = FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=1.8)
        ax.add_patch(box)
        ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fs, fontweight='bold', color='#222')

    def draw_diamond(cx, cy, text, fc, ec):
        diamond = plt.Polygon([(cx, cy+0.6), (cx+1.5, cy), (cx, cy-0.6), (cx-1.5, cy)],
                              fc=fc, ec=ec, lw=1.8)
        ax.add_patch(diamond)
        ax.text(cx, cy, text, ha='center', va='center', fontsize=9, fontweight='bold', color='#222')

    def arrow_down(x, y1, y2):
        ax.annotate('', xy=(x, y2), xytext=(x, y1),
                    arrowprops=dict(arrowstyle='->', color='#555', lw=2))

    def arrow_right(x1, y, x2):
        ax.annotate('', xy=(x2, y), xytext=(x1, y),
                    arrowprops=dict(arrowstyle='->', color='#555', lw=2))

    # 1. Start
    draw_box(4.0, 13.0, 4.0, 0.7, 'START', '#E8EAF6', '#3949AB', fs=11)
    arrow_down(6.0, 13.0, 12.5)

    # 2. User uploads
    draw_box(3.5, 11.8, 5.0, 0.7, 'User Uploads MRI Scan\n(PNG / JPG / JPEG)', '#E3F2FD', '#1565C0')
    arrow_down(6.0, 11.8, 11.3)

    # 3. Valid image?
    draw_diamond(6.0, 10.9, 'Valid\nImage?', '#FFF3E0', '#E65100')
    # No branch
    arrow_right(7.5, 10.9, 9.0)
    ax.text(8.0, 11.1, 'No', fontsize=8, color='#C62828', fontweight='bold')
    draw_box(9.0, 10.6, 2.5, 0.6, 'Show Error\nMessage', '#FFEBEE', '#C62828', fs=9)
    arrow_down(6.0, 10.3, 9.8)
    ax.text(6.15, 10.5, 'Yes', fontsize=8, color='#2E7D32', fontweight='bold')

    # 4. Preprocessing
    draw_box(3.5, 9.1, 5.0, 0.7, 'Preprocess Image\nGrayscale → Resize 128×128', '#E0F7FA', '#00838F')
    arrow_down(6.0, 9.1, 8.6)

    # 5. Model inference
    draw_box(3.5, 7.9, 5.0, 0.7, f'CNN Model Inference\n({ms_per_img:.1f} ms / image)', '#F3E5F5', '#6A1B9A')
    arrow_down(6.0, 7.9, 7.4)

    # 6. Get predictions
    draw_box(3.5, 6.7, 5.0, 0.7, 'Softmax → 4-Class Probabilities\nargmax → Predicted Class', '#E8F5E9', '#2E7D32')
    arrow_down(6.0, 6.7, 6.2)

    # 7. Confidence check
    draw_diamond(6.0, 5.8, 'Confidence\n> 50%?', '#FFF3E0', '#E65100')
    arrow_right(7.5, 5.8, 9.0)
    ax.text(8.0, 6.0, 'No', fontsize=8, color='#C62828', fontweight='bold')
    draw_box(9.0, 5.5, 2.5, 0.6, 'Flag as\nUncertain', '#FFF9C4', '#F9A825', fs=9)
    arrow_down(6.0, 5.2, 4.7)
    ax.text(6.15, 5.4, 'Yes', fontsize=8, color='#2E7D32', fontweight='bold')

    # 8. Display result
    draw_box(3.5, 4.0, 5.0, 0.7, f'Display Diagnosis Result\n(Model Accuracy: {acc:.1f}%)', '#E8F5E9', '#2E7D32')
    arrow_down(6.0, 4.0, 3.5)

    # 9. Show breakdown
    draw_box(3.5, 2.8, 5.0, 0.7, 'Show Confidence Breakdown\n+ Severity Badge', '#E3F2FD', '#1565C0')
    arrow_down(6.0, 2.8, 2.3)

    # 10. End
    draw_box(4.0, 1.6, 4.0, 0.7, 'END', '#E8EAF6', '#3949AB', fs=11)

    plt.tight_layout()
    out = f'{FIGURES_DIR}/flowchart.png'
    plt.savefig(out, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'[OK] {out}')



# ============================================================
# Figure 11:  Web App Prototype Diagram
# ============================================================
def plot_prototype_diagram(eval_data):
    acc = eval_data['accuracy']

    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14); ax.set_ylim(0, 10); ax.axis('off')
    ax.set_title('Web Application Prototype – User Interface', fontsize=14, fontweight='bold', pad=15)

    ax.add_patch(FancyBboxPatch((0.3, 0.3), 13.4, 9.2, boxstyle='round,pad=0.15', fc='#FAFAFA', ec='#BDBDBD', lw=2))
    ax.add_patch(FancyBboxPatch((0.3, 8.8), 13.4, 0.7, boxstyle='round,pad=0.1', fc='#1565C0', ec='#0D47A1', lw=1.5))
    ax.text(7.0, 9.15, "Alzheimer's Disease Detection System", ha='center', va='center', fontsize=13, fontweight='bold', color='white')
    ax.text(7.0, 8.9, 'AI-Powered MRI Analysis for Clinical Decision Support', ha='center', va='center', fontsize=9, color='#BBDEFB')

    # Upload panel
    ax.add_patch(FancyBboxPatch((0.7, 3.8), 5.5, 4.5, boxstyle='round,pad=0.15', fc='white', ec='#E0E0E0', lw=1.5))
    ax.text(3.45, 8.0, 'Upload MRI Scan', ha='center', va='center', fontsize=11, fontweight='bold', color='#333')
    ax.add_patch(FancyBboxPatch((1.2, 5.0), 4.5, 2.5, boxstyle='round,pad=0.1', fc='#E3F2FD', ec='#1565C0', lw=1.5, linestyle='dashed'))
    ax.text(3.45, 6.5, 'Drag & drop MRI image\nor click to browse', ha='center', va='center', fontsize=9, color='#666')
    ax.text(3.45, 5.5, 'PNG, JPG, JPEG, BMP', ha='center', va='center', fontsize=8, color='#999')
    ax.add_patch(FancyBboxPatch((1.8, 4.1), 3.3, 0.6, boxstyle='round,pad=0.1', fc='#1565C0', ec='#0D47A1', lw=1))
    ax.text(3.45, 4.4, 'Analyze Image', ha='center', va='center', fontsize=10, fontweight='bold', color='white')

    # Results panel
    ax.add_patch(FancyBboxPatch((6.8, 3.8), 6.5, 4.5, boxstyle='round,pad=0.15', fc='white', ec='#4CAF50', lw=2))
    ax.text(10.1, 8.0, 'Diagnosis Result', ha='center', va='center', fontsize=11, fontweight='bold', color='#333')
    ax.text(10.1, 7.4, 'No Impairment', ha='center', va='center', fontsize=13, fontweight='bold', color='#4CAF50')
    ax.add_patch(FancyBboxPatch((9.0, 6.8), 2.2, 0.35, boxstyle='round,pad=0.08', fc='#4CAF50', ec='#388E3C', lw=1))
    ax.text(10.1, 6.98, 'Confidence: 99.8%', ha='center', va='center', fontsize=8, fontweight='bold', color='white')

    bar_labels = ['No Impairment', 'Very Mild', 'Mild', 'Moderate']
    bar_vals   = [0.998, 0.001, 0.0005, 0.0005]
    bar_colors = ['#4CAF50', '#FFC107', '#FF9800', '#F44336']
    ax.text(10.1, 6.4, 'Confidence Breakdown', ha='center', va='center', fontsize=9, fontweight='bold', color='#555')
    for i, (lbl, val, clr) in enumerate(zip(bar_labels, bar_vals, bar_colors)):
        y = 5.9 - i * 0.5
        ax.text(7.4, y, lbl, ha='left', va='center', fontsize=8, color='#555')
        ax.add_patch(plt.Rectangle((9.2, y - 0.1), 3.5, 0.2, fc='#EEE', ec='none'))
        ax.add_patch(plt.Rectangle((9.2, y - 0.1), 3.5 * val, 0.2, fc=clr, ec='none'))

    # Info cards
    for i, (t, d, c, f) in enumerate(zip(
        ['How It Works', 'Accuracy', 'Disclaimer', 'Privacy'],
        ['CNN on MRI\nbrain scans', f'{acc:.1f}% test\naccuracy', 'Clinical support\ntool only', 'Images processed\nlocally'],
        ['#1565C0', '#2E7D32', '#E65100', '#6A1B9A'],
        ['#E3F2FD', '#E8F5E9', '#FFF3E0', '#F3E5F5'])):
        x = 0.7 + i * 3.4
        ax.add_patch(FancyBboxPatch((x, 0.6), 3.0, 2.8, boxstyle='round,pad=0.1', fc=f, ec=c, lw=1.5))
        ax.text(x + 1.5, 3.0, t, ha='center', va='center', fontsize=9, fontweight='bold', color=c)
        ax.text(x + 1.5, 2.0, d, ha='center', va='center', fontsize=8, color='#555')

    ax.annotate('', xy=(6.6, 6.0), xytext=(6.3, 6.0), arrowprops=dict(arrowstyle='->', color='#1565C0', lw=2.5))
    plt.tight_layout()
    out = f'{FIGURES_DIR}/prototype_ui.png'
    plt.savefig(out, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'[OK] {out}')


# ============================================================
# Figure 12:  Learning Rate Schedule
# ============================================================
def plot_learning_rate(hist):
    if 'learning_rate' not in hist:
        print('[SKIP] No learning_rate in training history.'); return

    lr = hist['learning_rate']
    epochs = range(1, len(lr) + 1)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(epochs, lr, 'o-', color='#6A1B9A', lw=2, ms=4, label='Learning Rate')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Learning Rate')
    ax.set_title('Learning Rate Schedule (ReduceLROnPlateau)', fontsize=13, fontweight='bold')
    ax.set_yscale('log'); ax.grid(True, alpha=0.3); ax.legend()

    for i in range(1, len(lr)):
        if lr[i] < lr[i-1] * 0.5:
            ax.axvline(x=i+1, color='#E65100', linestyle='--', alpha=0.5, lw=1)
            ax.text(i+1, lr[i]*1.5, f'→ {lr[i]:.1e}', fontsize=7, color='#E65100', ha='left')

    plt.tight_layout()
    out = f'{FIGURES_DIR}/learning_rate.png'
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

    ensure_data_exists()

    print('\n[INFO] Loading training history...')
    with open(HISTORY_FILE) as f:
        hist = json.load(f)
    print(f'       -> {len(hist["accuracy"])} epochs recorded')

    print('[INFO] Loading evaluation results...')
    with open(EVAL_FILE) as f:
        eval_data = json.load(f)
    print(f'       -> {eval_data["total_images"]} images, {eval_data["accuracy"]:.2f}% accuracy')

    print('\n--- Generating figures ---')
    plot_training_curves(hist)                # Fig 1
    plot_confusion_matrix(eval_data)          # Fig 2
    plot_cnn_architecture()                   # Fig 3
    plot_system_pipeline(eval_data, hist)     # Fig 4  (real data)
    plot_metrics_table(eval_data)             # Fig 5
    plot_sample_scans()                       # Fig 6
    plot_dataset_distribution()               # Fig 7
    plot_per_class_accuracy(eval_data)        # Fig 8
    plot_flowchart(eval_data)                 # Fig 9  (NEW)
    plot_prototype_diagram(eval_data)         # Fig 11 (real data)
    plot_learning_rate(hist)                  # Fig 12

    print(f'\nAll figures saved to {FIGURES_DIR}/')
