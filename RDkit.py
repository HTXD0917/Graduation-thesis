import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
import os

desktop_path = os.path.expanduser("~/Desktop")
input_file = os.path.join(desktop_path, "NFA数据集.xlsx")
output_file = os.path.join(desktop_path, "NFA数据集_含描述符.xlsx")

print(f"读取文件: {input_file}")
df = pd.read_excel(input_file)
print(f"共有 {len(df)} 个分子")

descriptor_data = []
desc_names = [desc[0] for desc in Descriptors.descList]

for idx, smiles in enumerate(df['SMILES'], 1):
    print(f"处理第 {idx}/{len(df)} 个分子: {smiles}")
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        print(f"  警告: SMILES 转换失败，填充 NaN")
        descriptor_data.append([float('nan')] * len(desc_names))
    else:
        desc_values = [desc[1](mol) for desc in Descriptors.descList]
        descriptor_data.append(desc_values)

desc_df = pd.DataFrame(descriptor_data, columns=desc_names)
result_df = pd.concat([df, desc_df], axis=1)

print(f"\n保存结果到: {output_file}")
result_df.to_excel(output_file, index=False)
print(f"完成！生成了 {len(desc_names)} 个描述符")
