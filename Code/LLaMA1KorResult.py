import pandas as pd
import re

# -----------------------------
# 1. 데이터 로드
# -----------------------------
input_file = "../Results/ko_gsd_kaist-ud_attention_wide_LLaMA1.tsv"
df = pd.read_csv(input_file, sep="\t")

# -----------------------------
# 2. attn 컬럼 추출
# -----------------------------
attn_cols = [col for col in df.columns if col.startswith("attn_")]

# -----------------------------
# 3. long format으로 변환
# -----------------------------
long_df = df.melt(
    id_vars=["deprel"],
    value_vars=attn_cols,
    var_name="metric",
    value_name="value"
)

# -----------------------------
# 4. layer / head / type 추출
# -----------------------------
def parse_col(col):
    # 예: attn_to_target_L3_H5
    match = re.match(r"(attn_to_target|attn_entropy)_L(\d+)_H(\d+)", col)
    if match:
        metric_type = match.group(1)
        layer = int(match.group(2))
        head = int(match.group(3))
        return metric_type, layer, head
    return None, None, None

parsed = long_df["metric"].apply(parse_col)
long_df[["metric_type", "layer", "head"]] = pd.DataFrame(parsed.tolist(), index=long_df.index)

# -----------------------------
# 5. pivot 구조로 분리
# -----------------------------
pivot_df = long_df.pivot_table(
    index=["deprel", "layer", "head"],
    columns="metric_type",
    values="value",
    aggfunc=list
).reset_index()

# -----------------------------
# 6. 평균 / 표준편차 계산
# -----------------------------
def compute_stats(values):
    if isinstance(values, list) and len(values) > 0:
        return pd.Series([pd.Series(values).mean(), pd.Series(values).std()])
    return pd.Series([None, None])

pivot_df[["attn_to_target_mean", "attn_to_target_std"]] = pivot_df["attn_to_target"].apply(compute_stats)
pivot_df[["attn_entropy_mean", "attn_entropy_std"]] = pivot_df["attn_entropy"].apply(compute_stats)

# -----------------------------
# 7. 최종 정리
# -----------------------------
result_df = pivot_df[[
    "deprel", "layer", "head",
    "attn_to_target_mean", "attn_to_target_std",
    "attn_entropy_mean", "attn_entropy_std"
]]

# 정렬
result_df = result_df.sort_values(["deprel", "layer", "head"]).reset_index(drop=True)

# -----------------------------
# 8. 저장
# -----------------------------
output_file = "../Results/deprel_layer_head_summary_LLaMA1_Kor.tsv"
result_df.to_csv(output_file, sep="\t", index=False, encoding="utf-8-sig")

print(f"Saved: {output_file}")