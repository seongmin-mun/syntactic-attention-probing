def processing_GPTOSS(dirPath, outPutPath):

    import pandas as pd
    import numpy as np
    from io import StringIO
    import json
    import ast

    def tsv_to_ud_rows(tsv_input):
        if "\n" in tsv_input:
            df = pd.read_csv(StringIO(tsv_input), sep="\t")
        else:
            df = pd.read_csv(tsv_input, sep="\t")

        ud_rows = []
        for _, row in df.iterrows():
            ud_rows.append({
                "source_file": str(row["source_file"]),
                "newdoc_id": "" if pd.isna(row["newdoc_id"]) else str(row["newdoc_id"]),
                "sent_id": str(row["sent_id"]),
                "newpar_id": "" if pd.isna(row["newpar_id"]) else str(row["newpar_id"]),
                "sentence_text": str(row["sentence_text"]),
                "sentence_text_ud": str(row["sentence_text_ud"]),
                "id": int(row["id"]),
                "form": str(row["form"]),
                "lemma": str(row["lemma"]),
                "upos": str(row["upos"]),
                "xpos": str(row["xpos"]),
                "feats": str(row["feats"]),
                "head": int(row["head"]) if str(row["head"]).isdigit() else row["head"],
                "deprel": str(row["deprel"]),
                "deps": str(row["deps"]),
                "misc": str(row["misc"]),
                "head_form": str(row["head_form"]),
                "is_forward_dep": int(row["is_forward_dep"]) if "is_forward_dep" in row else 0,
            })

        return ud_rows

    def shannon_entropy(probs, base=2, normalize=True):
        probs = np.array(probs, dtype=float)
        probs = probs[probs > 0]

        if len(probs) == 0:
            return 0.0

        if base == 2:
            ent = -np.sum(probs * np.log2(probs))
            max_ent = np.log2(len(probs))
        else:
            ent = -np.sum(probs * np.log(probs))
            max_ent = np.log(len(probs))

        if normalize:
            return float(ent / max_ent) if max_ent > 0 else 0.0
        return float(ent)

    # -----------------------------
    # 모델/토크나이저 1회 로드
    # -----------------------------
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    model_name = "openai/gpt-oss-20b"

    device = "cuda:0"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map={"": device},
        output_attentions=True,
        attn_implementation="eager",
        use_cache=False
    )

    model.eval()

    def aggregate_attention_to_words(attentions, offset_mapping, text):
        import torch

        words = text.split()
        word_spans = []

        cursor = 0
        for word in words:
            start = text.find(word, cursor)
            end = start + len(word)
            word_spans.append((start, end))
            cursor = end

        groups = [[] for _ in words]

        for tok_idx, (tok_start, tok_end) in enumerate(offset_mapping):
            if tok_start == tok_end:
                continue

            for word_idx, (word_start, word_end) in enumerate(word_spans):
                if tok_start < word_end and tok_end > word_start:
                    groups[word_idx].append(tok_idx)
                    break

        new_attentions = []

        for layer_attn in attentions:
            # layer_attn: [batch, heads, seq, seq]
            layer_attn = layer_attn.detach().cpu()

            batch_size, num_heads, seq_len, _ = layer_attn.shape
            new_len = len(groups)

            merged = torch.zeros(batch_size, num_heads, new_len, new_len)

            for i, query_group in enumerate(groups):
                for j, key_group in enumerate(groups):
                    if len(query_group) == 0 or len(key_group) == 0:
                        continue

                    selected = layer_attn[:, :, query_group, :][:, :, :, key_group]
                    merged[:, :, i, j] = selected.mean(dim=(-1, -2))

            new_attentions.append(merged)

        return tuple(new_attentions), words

    def GPTOSS_Attention(sentenceInput):

        import torch
        import json
        import re
        from bertviz import head_view
        from transformers import AutoTokenizer, AutoModelForCausalLM, utils

        encoded = tokenizer(
            sentenceInput,
            return_tensors="pt",
            add_special_tokens=True,
            return_offsets_mapping=True
        )

        offset_mapping = encoded.pop("offset_mapping")[0].tolist()

        inputs = {k: v.to(device) for k, v in encoded.items()}

        with torch.no_grad():
            outputs = model(
                **inputs,
                output_attentions=True,
                return_dict=True,
                use_cache=False
            )

        attention = outputs.attentions

        attention, tokens = aggregate_attention_to_words(
            attention,
            offset_mapping,
            sentenceInput
        )

        print(tokens)

        jsonAttn = []

        for layer_attn in attention:
            layer_attn = layer_attn[0].detach().cpu().tolist()

            jsonAttn.append(layer_attn)

        data = {
            "attention": [
                {
                    "name": "GPTOSS",
                    "attn": jsonAttn,
                    "left_text": tokens,
                    "right_text": tokens
                }
            ],
            "root_div_id": "bertviz-visualization"
        }

        return json.dumps(data)

    def get_attention_for_sentence(sentence_text):
        attention_data = GPTOSS_Attention(sentence_text)

        if isinstance(attention_data, dict):
            return attention_data

        if not isinstance(attention_data, str):
            raise TypeError(f"attention_data must be dict or str, got {type(attention_data)}")

        attention_data = attention_data.strip()

        try:
            return json.loads(attention_data)
        except Exception:
            pass

        try:
            return ast.literal_eval(attention_data)
        except Exception as e:
            raise ValueError(
                f"processing() 결과를 파싱하지 못했습니다.\n앞 500자:\n{attention_data[:500]}"
            ) from e

    def build_ud_to_attention_index_map(full_sentence_df, attention_data):
        attn_tokens = attention_data["attention"][0]["left_text"]

        full_sorted = full_sentence_df.sort_values("id").reset_index(drop=True)

        ud_ids = full_sorted["id"].tolist()
        ud_forms = full_sorted["form"].tolist()

        if len(ud_forms) == len(attn_tokens) and ud_forms == attn_tokens:
            return {ud_id: i for i, ud_id in enumerate(ud_ids)}, attn_tokens

        ud_id_to_attn_idx = {}
        used_attn = [False] * len(attn_tokens)
        attn_search_start = 0

        for ud_id, ud_form in zip(ud_ids, ud_forms):
            found_idx = None

            for j in range(attn_search_start, len(attn_tokens)):
                if not used_attn[j] and attn_tokens[j] == ud_form:
                    found_idx = j
                    break

            if found_idx is None:
                for j in range(0, len(attn_tokens)):
                    if not used_attn[j] and attn_tokens[j] == ud_form:
                        found_idx = j
                        break

            if found_idx is not None:
                ud_id_to_attn_idx[ud_id] = found_idx
                used_attn[found_idx] = True
                attn_search_start = found_idx + 1
            else:
                ud_id_to_attn_idx[ud_id] = None

        return ud_id_to_attn_idx, attn_tokens

    def compute_dependency_attention_wide_for_group(full_sentence_df, analysis_df, attention_data,
                                                    normalize_entropy=True):
        attn_all_layers = attention_data["attention"][0]["attn"]
        n_layers = len(attn_all_layers)
        n_heads = len(attn_all_layers[0]) if n_layers > 0 else 0

        ud_id_to_attn_idx, attn_tokens = build_ud_to_attention_index_map(full_sentence_df, attention_data)

        results = []

        for _, row in analysis_df.iterrows():
            if row["form"] in ['"', "'", "“", "”", "‘", "’", "`", "''", "``"]:
                continue

            dep_id = int(row["id"])
            head_id = row["head"]

            if row["head_form"] in ['"', "'", "“", "”", "‘", "’", "`", "''", "``"]:
                continue

            dep_idx = ud_id_to_attn_idx.get(dep_id, None)
            head_idx = ud_id_to_attn_idx.get(head_id, None) if isinstance(head_id, int) else None

            result_row = {
                "source_file": row["source_file"],
                "newdoc_id": row["newdoc_id"],
                "sent_id": row["sent_id"],
                "newpar_id": row["newpar_id"],
                "sentence_text": row["sentence_text"],
                "sentence_text_ud": row["sentence_text_ud"],
                "dependent_id": dep_id,
                "dependent_form": row["form"],
                "dependent_lemma": row["lemma"],
                "dependent_upos": row["upos"],
                "dependent_xpos": row["xpos"],
                "head_id": head_id,
                "head_form": row["head_form"],
                "deprel": row["deprel"],
                "dep_attention_index": dep_idx,
                "head_attention_index": head_idx,
                "index_mapping_ok": int(dep_idx is not None and head_idx is not None),
            }

            attn_vals = []
            ent_vals = []

            for layer_idx in range(n_layers):
                layer = attn_all_layers[layer_idx]

                for head_num in range(n_heads):
                    head_matrix = layer[head_num]

                    attn_col = f"attn_to_target_L{layer_idx}_H{head_num}"
                    ent_col = f"attn_entropy_L{layer_idx}_H{head_num}"

                    result_row[attn_col] = np.nan
                    result_row[ent_col] = np.nan

                    if dep_idx is None or head_idx is None:
                        continue
                    if head_idx >= len(head_matrix):
                        continue

                    query_row = head_matrix[head_idx]
                    if dep_idx >= len(query_row):
                        continue

                    attn_to_target = float(query_row[dep_idx])
                    entropy_val = shannon_entropy(query_row, base=2, normalize=normalize_entropy)

                    result_row[attn_col] = attn_to_target
                    result_row[ent_col] = entropy_val
                    attn_vals.append(attn_to_target)
                    ent_vals.append(entropy_val)

            result_row["attn_to_target_mean"] = float(np.mean(attn_vals)) if attn_vals else np.nan
            result_row["attn_to_target_std"] = float(np.std(attn_vals)) if attn_vals else np.nan
            result_row["attn_entropy_mean"] = float(np.mean(ent_vals)) if ent_vals else np.nan
            result_row["attn_entropy_std"] = float(np.std(ent_vals)) if ent_vals else np.nan

            results.append(result_row)

        return pd.DataFrame(results)

    def run_attention_pipeline(tsv_input, output_path="dependency_attention_wide.tsv", normalize_entropy=True):
        ud_rows = tsv_to_ud_rows(tsv_input)
        ud_df = pd.DataFrame(ud_rows)

        all_result_dfs = []

        grouped = ud_df.groupby(["sent_id", "sentence_text_ud"], sort=False)

        for (sent_id, sentence_text_ud), full_sentence_df in grouped:
            print(f"\n[Processing] sent_id={sent_id}")
            print(f"Sentence: {sentence_text_ud}")

            try:
                attention_data = get_attention_for_sentence(sentence_text_ud)
            except Exception as e:
                print(f"[Skip] attention 추출 실패: sent_id={sent_id} / error={e}")
                continue

            analysis_df = full_sentence_df[full_sentence_df["is_forward_dep"] == 1].copy()

            if analysis_df.empty:
                continue

            result_df = compute_dependency_attention_wide_for_group(
                full_sentence_df=full_sentence_df,
                analysis_df=analysis_df,
                attention_data=attention_data,
                normalize_entropy=normalize_entropy
            )

            all_result_dfs.append(result_df)

        wide_df = pd.concat(all_result_dfs, ignore_index=True) if all_result_dfs else pd.DataFrame()

        wide_df.to_csv(
            output_path,
            sep="\t",
            index=False,
            encoding="utf-8-sig"
        )

        print(f"\nSaved: {output_path}")
        return wide_df

    wide_df = run_attention_pipeline(
        tsv_input=dirPath,
        output_path=outPutPath,
        normalize_entropy=True
    )


processing_GPTOSS(
    "../Data/ko_gsd_kaist-ud.tsv",
    "../Results/ko_gsd_kaist-ud_attention_wide_GPTOSS.tsv"
)
# en_ewt-ud # ko_gsd-ud