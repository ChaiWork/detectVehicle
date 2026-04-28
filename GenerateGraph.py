import pandas as pd
import matplotlib.pyplot as plt

# =========================
# Load Dataset
# =========================
df = pd.read_csv("test2.csv")

# Clean column names (IMPORTANT)
df.columns = df.columns.str.strip()

print(df.head())
print(df.columns)

# =========================
# Summary Statistics
# =========================
summary_stats = df[['license_plate_bbox_score', 'license_number_score']].agg(
    ['mean', 'median', 'min', 'max', 'std']
).T

print("\nSummary Statistics:")
print(summary_stats)

summary_stats.to_csv("summary_statistics.csv")

# =========================
# Figure 4.1 Histogram - YOLO Confidence
# =========================
plt.figure(figsize=(8,5))
plt.hist(df['license_plate_bbox_score'], bins=20)
plt.title('Histogram of License Plate Detection Confidence')
plt.xlabel('YOLO Confidence')
plt.ylabel('Frequency')
plt.savefig("fig_4_1_yolo_hist.png", dpi=300, bbox_inches='tight')
plt.show()

# =========================
# Figure 4.2 Histogram - OCR Confidence
# =========================
plt.figure(figsize=(8,5))
plt.hist(df['license_number_score'], bins=20)
plt.title('Histogram of OCR Confidence Score')
plt.xlabel('OCR Confidence')
plt.ylabel('Frequency')
plt.savefig("fig_4_2_ocr_hist.png", dpi=300, bbox_inches='tight')
plt.show()

# =========================
# Figure 4.3 Box Plot - YOLO Confidence
# =========================
plt.figure(figsize=(8,5))
plt.boxplot(df['license_plate_bbox_score'])
plt.title('Box Plot of YOLO Detection Confidence')
plt.ylabel('Confidence Score')
plt.savefig("fig_4_3_boxplot.png", dpi=300, bbox_inches='tight')
plt.show()

# =========================
# Figure 4.4 Scatter Plot (YOLO vs OCR)
# =========================
plt.figure(figsize=(8,5))
plt.scatter(df['license_plate_bbox_score'], df['license_number_score'])
plt.title('YOLO vs OCR Confidence')
plt.xlabel('YOLO Confidence')
plt.ylabel('OCR Confidence')
plt.savefig("fig_4_4_scatter.png", dpi=300, bbox_inches='tight')
plt.show()

# =========================
# Figure 4.5 Bar Chart - Top License Plates
# =========================
top_plates = df['license_number'].value_counts().head(10)

plt.figure(figsize=(10,5))
plt.bar(top_plates.index, top_plates.values)
plt.title('Top 10 Most Frequent License Numbers')
plt.xlabel('License Plate')
plt.ylabel('Frequency')
plt.xticks(rotation=45)
plt.savefig("fig_4_5_bar.png", dpi=300, bbox_inches='tight')
plt.show()

# =========================================================
# NEW SECTION: TIME SERIES PLOTS (YOU ASKED THIS PART)
# =========================================================

# =========================
# Figure 4.6 YOLO Confidence Over Time
# =========================
plt.figure(figsize=(10,5))
plt.plot(df['frame_nmr'], df['license_plate_bbox_score'])
plt.title('YOLO Confidence Over Time')
plt.xlabel('Frame Number')
plt.ylabel('Detection Confidence')
plt.savefig("fig_4_6_yolo_time.png", dpi=300, bbox_inches='tight')
plt.show()

# =========================
# Figure 4.7 OCR Confidence Over Time
# =========================
plt.figure(figsize=(10,5))
plt.plot(df['frame_nmr'], df['license_number_score'])
plt.title('OCR Confidence Over Time')
plt.xlabel('Frame Number')
plt.ylabel('Recognition Confidence')
plt.savefig("fig_4_7_ocr_time.png", dpi=300, bbox_inches='tight')
plt.show()

# =========================
# Figure 4.8 Correlation Heatmap (OPTIONAL but good)
# =========================
corr = df[['license_plate_bbox_score', 'license_number_score']].corr()

plt.figure(figsize=(6,4))
plt.imshow(corr, cmap='Blues')
plt.colorbar()
plt.xticks([0,1], corr.columns)
plt.yticks([0,1], corr.columns)

for i in range(len(corr.columns)):
    for j in range(len(corr.columns)):
        plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha='center', va='center')

plt.title('Correlation Heatmap')
plt.savefig("fig_4_8_heatmap.png", dpi=300, bbox_inches='tight')
plt.show()