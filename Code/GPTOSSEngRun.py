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
    import re
    import uuid
    from transformers import AutoTokenizer, AutoModelForCausalLM, utils

    utils.logging.set_verbosity_error()

    tokenizer = AutoTokenizer.from_pretrained("openai/gpt-oss-120b")
    model = AutoModelForCausalLM.from_pretrained(
        "openai/gpt-oss-120b",
        output_attentions=True
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.config.pad_token_id = tokenizer.pad_token_id
    model.eval()

    def GPTOSS_Attention(sentenceInput):
        import os
        import re

        targetSentence = re.sub("[\'\"]", "#", sentenceInput)
        # targetSentence = re.sub(r"[^\w\d\s]", " ", targetSentence)
        # targetSentence = re.sub("[\s]+", " ", targetSentence).strip()
        # targetSentence = self.sentence

        import json
        from bertviz import head_view
        import re

        from transformers import utils
        utils.logging.set_verbosity_error()  # Suppress standard warnings



        # tokenizer = AutoTokenizer.from_pretrained("simonmun/NPclassificationGPT2")
        # model = AutoModelForSequenceClassification.from_pretrained("simonmun/NPclassificationGPT2", output_attentions=True)

        inputs = tokenizer.encode(targetSentence, return_tensors='pt')
        outputs = model(inputs)
        attention = outputs[-1]  # Output includes attention weights when output_attentions=True
        tokens = tokenizer.convert_ids_to_tokens(inputs[0])

        cleanTokens = []
        for eachT in tokens:
            cleanTokens.append(eachT.replace("Ġ",""))

        html_head_view = head_view(attention, cleanTokens, html_action='return')
        htmlOut = str(html_head_view.data)

        htmlOutData = htmlOut.split("const params = ")[1].split("; // HACK: {")[0].strip()
        # print(htmlOut)

        jsonString = json.loads(htmlOutData)
        # print(jsonString)
        jsonAttn = jsonString.get("attention")[0].get("attn")

        jsonName = jsonString.get("attention")[0].get("name")
        jsonLeftT = jsonString.get("attention")[0].get("left_text")
        jsonRightT = jsonString.get("attention")[0].get("right_text")

        # print(jsonAttn)
        # print(jsonName)
        # print(jsonLeftT)
        # print(jsonRightT)
        print(tokens)

        jsonIL = jsonString.get("root_div_id")
        # print(jsonIL)
        words = targetSentence.split(" ")
        # print("words", words)

        subtokens = jsonString.get("attention")[0].get("right_text")
        # print(subtokens)

        import json
        import numpy as np

        word_groups = []
        tokenIndex = []
        wordString = ""
        IndexNum = 0
        for eachToken in subtokens:
            eachToken = eachToken.replace(" ", "")
            wordString = wordString + eachToken.strip()
            tokenIndex.append(IndexNum)
            if wordString == words[0]:
                word_groups.append(tokenIndex)
                tokenIndex = []
                wordString = ""
                words.pop(0)

            IndexNum += 1

        # for index in word_groups:
        #     print(index)

        new_labels = targetSentence.split(" ")

        data = jsonString

        # 3. 어텐션 가공 루프
        # data['attention'] 내의 각 레이어 정보를 순회합니다.
        for layer_data in data['attention']:
            # 원본 어텐션: (layers, batch, heads, seq_len, seq_len)
            attn = np.array(layer_data['attn'])
            n_layers, n_heads, seq_len, _ = attn.shape
            new_seq_len = len(word_groups)

            # 재가공된 값을 저장할 배열 생성
            new_attn = np.zeros((n_layers, n_heads, new_seq_len, new_seq_len))

            for i, from_group in enumerate(word_groups):
                for j, to_group in enumerate(word_groups):
                    # 논문의 4.1 Method 방법론 적용 [3]:
                    # 1. To-word (Columns): 단어를 구성하는 subtoken들의 어텐션 합산 (Sum)
                    summed_cols = attn[:, :, :, to_group].sum(axis=-1)

                    # 2. From-word (Rows): 단어를 구성하는 subtoken들이 보낸 어텐션의 평균 (Mean)
                    mean_rows = summed_cols[:, :, from_group].mean(axis=-1)

                    new_attn[:, :, i, j] = mean_rows

            # 4. 결과 데이터 업데이트
            layer_data['attn'] = new_attn.tolist()
            layer_data['left_text'] = new_labels
            layer_data['right_text'] = new_labels
            data['root_div_id'] = 'bertviz-visualization'

        # 5. 재가공된 데이터 저장

        data1 = re.sub(
            r'"root_div_id"\s*:\s*"bertviz-[^"]+"',
            '"root_div_id": "bertviz-visualization"',
            str(data)
        )

        data2 = re.sub(
            ": None,",
            ": null,",
            str(data1)
        )

        data3 = re.sub(
            "'",
            '"',
            str(data2)
        )

        data3 = re.sub(
            "'",
            '"',
            str(data2)
        )

        # print(data3)

        return data3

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
    "../Data/en_ewt_gum-ud.tsv",
    "../Results/en_ewt_gum-ud_attention_wide_GPTOSS.tsv"
)
# en_ewt-ud # ko_gsd-ud