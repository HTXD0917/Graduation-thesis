import pandas as pd
import numpy as np

# 文件路径
input_file = '/Users/huxindan/Desktop/毕设论文数据集/NFA数据集_含描述符.xlsx'
output_file = '/Users/huxindan/Desktop/毕设论文数据集/NFA数据集_数据清洗.xlsx'
corr_file = '/Users/huxindan/Desktop/毕设论文数据集/相关系数.xlsx'

print("正在读取数据...")
df = pd.read_excel(input_file, engine='openpyxl')
print(f"原始数据形状: {df.shape}")

# 保留的列索引
skip_cols = [0, 1, 8]
skip_col_names = [df.columns[i] for i in skip_cols]
print(f"跳过的列: {skip_col_names}")

# 需要清洗的列
clean_cols = [i for i in range(len(df.columns)) if i not in skip_cols]
clean_col_names = [df.columns[i] for i in clean_cols]

# a. 缺失值处理
print("\n正在检查缺失值...")
removed_missing = []
for col in clean_col_names:
    missing_ratio = df[col].isna().sum() / len(df)
    if missing_ratio > 0.5:
        removed_missing.append(col)

if removed_missing:
    print(f"删除缺失值>50%的列: {len(removed_missing)}列")
    df = df.drop(columns=removed_missing)
    clean_col_names = [c for c in clean_col_names if c not in removed_missing]

rows_before = len(df)
df = df.dropna(subset=clean_col_names)
rows_after = len(df)
print(f"删除包含缺失值的行: {rows_before - rows_after}行")

# b. 常量/低方差特征删除
print("\n正在检查常量和低方差特征...")
removed_variance = []
for col in clean_col_names:
    if df[col].var() == 0:
        removed_variance.append(col)
    elif df[col].value_counts(normalize=True).iloc[0] >= 0.95:
        removed_variance.append(col)

if removed_variance:
    print(f"删除常量/低方差列: {len(removed_variance)}列")
    df = df.drop(columns=removed_variance)
    clean_col_names = [c for c in clean_col_names if c not in removed_variance]

# c. 高度相关特征检测
print("\n正在计算相关系数...")
corr_matrix = df[clean_col_names].corr()
high_corr_pairs = []
for i in range(len(corr_matrix.columns)):
    for j in range(i+1, len(corr_matrix.columns)):
        if abs(corr_matrix.iloc[i, j]) > 0.95:
            high_corr_pairs.append({
                '特征1': corr_matrix.columns[i],
                '特征2': corr_matrix.columns[j],
                '相关系数': corr_matrix.iloc[i, j]
            })

if high_corr_pairs:
    corr_df = pd.DataFrame(high_corr_pairs)
    corr_df.to_excel(corr_file, index=False, engine='openpyxl')
    print(f"发现 {len(high_corr_pairs)} 对高相关特征，已保存到相关系数.xlsx")
else:
    print("未发现高相关特征对")

# d. 生成清洗后的数据文件
print("\n正在生成清洗后的数据文件...")
final_cols = skip_col_names + clean_col_names
df_final = df[final_cols]
df_final.to_excel(output_file, index=False, engine='openpyxl')

print(f"\n清洗完成!")
print(f"删除的列总数: {len(removed_missing) + len(removed_variance)}")
print(f"  - 因缺失值删除: {len(removed_missing)}")
print(f"  - 因常量/低方差删除: {len(removed_variance)}")
print(f"最终保留列数: {len(final_cols)} (包括3个跳过列)")
print(f"最终数据形状: {df_final.shape}")
print(f"输出文件: {output_file}")
