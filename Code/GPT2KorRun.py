import os
import uuid
from io import StringIO

import numpy as np
import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    utils,
)


# ============================================================
# Custom Error
# ============================================================

class AttentionPipelineError(Exception):

    def __init__(self, failure_type, message):

        self.failure_type = failure_type
        self.message = message

        super().__init__(message)


# ============================================================
# KoGPT-2 + UD Attention Extraction
# ============================================================

def processing_gpt2_eng(
    dirPath,
    outPutPath,
    normalize_entropy=True,
    debug_first_n=3,
    model_name="skt/kogpt2-base-v2",
):

    utils.logging.set_verbosity_error()


    # ========================================================
    # 0. Utility
    # ========================================================

    def safe_int(value):

        if pd.isna(value):
            return None

        try:

            value_float = float(value)

            if value_float.is_integer():
                return int(value_float)

        except (ValueError, TypeError):
            pass

        return None


    def safe_str(value):

        if pd.isna(value):
            return ""

        return str(value)


    # ========================================================
    # 1. TSV -> UD rows
    # ========================================================

    def tsv_to_ud_rows(tsv_input):

        if (
            isinstance(tsv_input, str)
            and "\n" in tsv_input
        ):

            df = pd.read_csv(
                StringIO(tsv_input),
                sep="\t"
            )

        else:

            df = pd.read_csv(
                tsv_input,
                sep="\t"
            )


        ud_rows = []


        for _, row in df.iterrows():

            ud_id = safe_int(
                row.get("id")
            )

            head_id = safe_int(
                row.get("head")
            )


            # ------------------------------------------------
            # UD multiword token / empty node 제외
            # 예: 1-2, 3.1
            # ------------------------------------------------

            if ud_id is None:
                continue


            ud_rows.append(
                {
                    "source_file":
                        safe_str(
                            row.get(
                                "source_file",
                                ""
                            )
                        ),

                    "newdoc_id":
                        safe_str(
                            row.get(
                                "newdoc_id",
                                ""
                            )
                        ),

                    "sent_id":
                        safe_str(
                            row.get(
                                "sent_id",
                                ""
                            )
                        ),

                    "newpar_id":
                        safe_str(
                            row.get(
                                "newpar_id",
                                ""
                            )
                        ),

                    "sentence_text":
                        safe_str(
                            row.get(
                                "sentence_text",
                                ""
                            )
                        ),

                    "sentence_text_ud":
                        safe_str(
                            row.get(
                                "sentence_text_ud",
                                ""
                            )
                        ),

                    "id":
                        ud_id,

                    "form":
                        safe_str(
                            row.get(
                                "form",
                                ""
                            )
                        ),

                    "lemma":
                        safe_str(
                            row.get(
                                "lemma",
                                ""
                            )
                        ),

                    "upos":
                        safe_str(
                            row.get(
                                "upos",
                                ""
                            )
                        ),

                    "xpos":
                        safe_str(
                            row.get(
                                "xpos",
                                ""
                            )
                        ),

                    "feats":
                        safe_str(
                            row.get(
                                "feats",
                                ""
                            )
                        ),

                    "head":
                        head_id,

                    "deprel":
                        safe_str(
                            row.get(
                                "deprel",
                                ""
                            )
                        ),

                    "deps":
                        safe_str(
                            row.get(
                                "deps",
                                ""
                            )
                        ),

                    "misc":
                        safe_str(
                            row.get(
                                "misc",
                                ""
                            )
                        ),

                    "head_form":
                        safe_str(
                            row.get(
                                "head_form",
                                ""
                            )
                        ),

                    "is_forward_dep":
                        (
                            safe_int(
                                row.get(
                                    "is_forward_dep",
                                    0
                                )
                            )
                            or 0
                        ),
                }
            )


        return ud_rows


    # ========================================================
    # 2. Shannon entropy
    # ========================================================

    def shannon_entropy(
        probs,
        base=2,
        normalize=True
    ):

        probs = np.asarray(
            probs,
            dtype=np.float64
        )


        # NaN / Inf / zero 제거
        probs = probs[
            np.isfinite(probs)
            &
            (probs > 0)
        ]


        if len(probs) == 0:
            return 0.0


        prob_sum = probs.sum()


        if prob_sum <= 0:
            return 0.0


        # numerical error 보정
        probs = (
            probs
            /
            prob_sum
        )


        if base == 2:

            entropy = -np.sum(
                probs
                *
                np.log2(probs)
            )

            max_entropy = np.log2(
                len(probs)
            )

        else:

            entropy = -np.sum(
                probs
                *
                np.log(probs)
            )

            max_entropy = np.log(
                len(probs)
            )


        if normalize:

            if max_entropy <= 0:
                return 0.0

            return float(
                entropy
                /
                max_entropy
            )


        return float(
            entropy
        )


    # ========================================================
    # 3. Load tokenizer / model
    # ========================================================

    print("=" * 80)
    print("Loading KoGPT-2")
    print(f"Model : {model_name}")
    print("=" * 80)


    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        use_fast=True
    )


    if tokenizer.pad_token is None:

        if tokenizer.eos_token is not None:

            tokenizer.pad_token = (
                tokenizer.eos_token
            )

        else:

            tokenizer.add_special_tokens(
                {
                    "pad_token":
                        "<pad>"
                }
            )


    # --------------------------------------------------------
    # Attention tensor 추출을 위해 eager 강제
    # --------------------------------------------------------

    try:

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            output_attentions=True,
            attn_implementation="eager"
        )


    except TypeError:

        print(
            "[Warning] 현재 transformers 버전은 "
            "attn_implementation 인자를 지원하지 않습니다."
        )


        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            output_attentions=True
        )


        if hasattr(
            model.config,
            "_attn_implementation"
        ):

            model.config._attn_implementation = (
                "eager"
            )


    model.config.output_attentions = True


    model.config.pad_token_id = (
        tokenizer.pad_token_id
    )


    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


    model.to(
        device
    )

    model.eval()


    print(
        f"Device : {device}"
    )


    print(
        "Layers :",
        getattr(
            model.config,
            "n_layer",
            getattr(
                model.config,
                "num_hidden_layers",
                "unknown"
            )
        )
    )


    print(
        "Heads  :",
        getattr(
            model.config,
            "n_head",
            getattr(
                model.config,
                "num_attention_heads",
                "unknown"
            )
        )
    )


    # ========================================================
    # 4. Context length
    # ========================================================

    def get_model_context_limit():

        candidates = []


        for attr in [
            "n_positions",
            "n_ctx",
            "max_position_embeddings",
        ]:

            value = getattr(
                model.config,
                attr,
                None
            )


            if (
                isinstance(value, int)
                and
                0 < value < 1_000_000
            ):

                candidates.append(
                    value
                )


        tokenizer_limit = getattr(
            tokenizer,
            "model_max_length",
            None
        )


        if (
            isinstance(tokenizer_limit, int)
            and
            0 < tokenizer_limit < 1_000_000
        ):

            candidates.append(
                tokenizer_limit
            )


        if candidates:

            return min(
                candidates
            )


        return None


    context_limit = (
        get_model_context_limit()
    )


    print(
        "Context limit :",
        context_limit
        if context_limit is not None
        else "unknown"
    )


    print("=" * 80)


    # ========================================================
    # 5. UD words -> KoGPT2 subtokens
    #
    # 핵심 변경
    #
    # offset_mapping을 사용하지 않는다.
    #
    # UD word를 직접 tokenize하면서
    # 해당 word가 어느 subtoken index를 가지는지
    # 동시에 기록한다.
    # ========================================================

    def tokenize_ud_words(
        ud_forms
    ):

        all_input_ids = []

        word_groups = []

        token_cursor = 0


        for word_idx, word in enumerate(
            ud_forms
        ):

            word = str(
                word
            )


            if word == "":

                # 빈 문자열은 tokenizer 입력으로
                # 의미가 없으므로 unk 처리
                if tokenizer.unk_token_id is None:

                    raise AttentionPipelineError(
                        "TOKENIZATION_ERROR",
                        (
                            f"빈 UD word 발견 "
                            f"word_idx={word_idx}"
                        )
                    )

                piece_ids = [
                    tokenizer.unk_token_id
                ]


            else:

                # ============================================
                # canonical sentence:
                #
                # word1 word2 word3 ...
                #
                # 와 동일한 whitespace 조건 유지
                # ============================================

                if word_idx == 0:

                    piece_text = (
                        word
                    )

                else:

                    piece_text = (
                        " "
                        +
                        word
                    )


                encoded_piece = tokenizer(
                    piece_text,
                    add_special_tokens=False,
                    truncation=False,
                    padding=False,
                    return_attention_mask=False
                )


                piece_ids = (
                    encoded_piece[
                        "input_ids"
                    ]
                )


                # ============================================
                # 혹시 leading-space tokenization이
                # empty인 경우 fallback
                # ============================================

                if len(piece_ids) == 0:

                    encoded_piece = tokenizer(
                        word,
                        add_special_tokens=False,
                        truncation=False,
                        padding=False,
                        return_attention_mask=False
                    )


                    piece_ids = (
                        encoded_piece[
                            "input_ids"
                        ]
                    )


                # ============================================
                # 마지막 fallback:
                # <unk>
                #
                # 실패시키지 않고 분석 진행
                # ============================================

                if len(piece_ids) == 0:

                    if tokenizer.unk_token_id is None:

                        raise AttentionPipelineError(
                            "TOKENIZATION_ERROR",
                            (
                                "Tokenizer가 word를 "
                                "처리하지 못했습니다: "
                                f"{repr(word)}"
                            )
                        )


                    piece_ids = [
                        tokenizer.unk_token_id
                    ]


            start_idx = (
                token_cursor
            )


            end_idx = (
                token_cursor
                +
                len(piece_ids)
            )


            word_group = list(
                range(
                    start_idx,
                    end_idx
                )
            )


            word_groups.append(
                word_group
            )


            all_input_ids.extend(
                piece_ids
            )


            token_cursor = (
                end_idx
            )


        # ====================================================
        # Construction상 반드시 같아야 함
        # ====================================================

        if len(
            word_groups
        ) != len(
            ud_forms
        ):

            raise RuntimeError(
                "내부 오류: "
                "word_groups 수와 UD word 수가 다릅니다."
            )


        for idx, group in enumerate(
            word_groups
        ):

            if len(group) == 0:

                raise RuntimeError(
                    (
                        "내부 오류: "
                        "empty word group "
                        f"{idx}:{ud_forms[idx]}"
                    )
                )


        return (
            all_input_ids,
            word_groups
        )


    # ========================================================
    # 6. KoGPT2 Attention
    # ========================================================

    def GPT2_kor_Attention(
        ud_forms,
        debug=False
    ):

        ud_forms = [
            str(word)
            for word in ud_forms
        ]


        if len(
            ud_forms
        ) == 0:

            raise AttentionPipelineError(
                "UD_ERROR",
                "UD form 목록이 비어 있습니다."
            )


        # ====================================================
        # Canonical sentence
        #
        # UD word boundary를 완전히 고정
        # ====================================================

        canonical_sentence = (
            " ".join(
                ud_forms
            )
        )


        # ====================================================
        # UD word -> subtoken
        # ====================================================

        (
            input_id_list,
            word_groups
        ) = tokenize_ud_words(
            ud_forms
        )


        token_count = len(
            input_id_list
        )


        # ====================================================
        # Context length
        #
        # truncate하지 않는다.
        # ====================================================

        if (
            context_limit is not None
            and
            token_count > context_limit
        ):

            raise AttentionPipelineError(
                "TOO_LONG",
                (
                    f"Context length 초과: "
                    f"{token_count} > "
                    f"{context_limit}"
                )
            )


        # ====================================================
        # Tensor 직접 생성
        # ====================================================

        input_ids = torch.tensor(
            [
                input_id_list
            ],
            dtype=torch.long,
            device=device
        )


        attention_mask = torch.ones_like(
            input_ids
        )


        subtokens = (
            tokenizer.convert_ids_to_tokens(
                input_id_list
            )
        )


        # ====================================================
        # Forward
        # ====================================================

        with torch.no_grad():

            outputs = model(
                input_ids=
                    input_ids,

                attention_mask=
                    attention_mask,

                output_attentions=
                    True,

                return_dict=
                    True,

                use_cache=
                    False
            )


        raw_attentions = (
            outputs.attentions
        )


        # ====================================================
        # Attention validation
        # ====================================================

        if raw_attentions is None:

            raise AttentionPipelineError(
                "ATTENTION_NONE",
                (
                    "outputs.attentions is None. "
                    "eager attention 설정을 확인하세요."
                )
            )


        if len(
            raw_attentions
        ) == 0:

            raise AttentionPipelineError(
                "ATTENTION_NONE",
                "Attention layer가 비어 있습니다."
            )


        none_layers = [
            layer_idx

            for layer_idx, layer
            in enumerate(
                raw_attentions
            )

            if layer is None
        ]


        if none_layers:

            raise AttentionPipelineError(
                "ATTENTION_NONE",
                (
                    "일부 attention layer가 None: "
                    f"{none_layers}"
                )
            )


        # ====================================================
        # [layers, heads, subtokens, subtokens]
        # ====================================================

        attn_np = np.stack(
            [
                layer[
                    0
                ]
                .detach()
                .float()
                .cpu()
                .numpy()

                for layer
                in raw_attentions
            ],
            axis=0
        )


        if attn_np.ndim != 4:

            raise RuntimeError(
                (
                    "잘못된 attention shape: "
                    f"{attn_np.shape}"
                )
            )


        if (
            attn_np.shape[
                2
            ]
            !=
            attn_np.shape[
                3
            ]
        ):

            raise RuntimeError(
                (
                    "Attention matrix가 "
                    "square가 아닙니다: "
                    f"{attn_np.shape}"
                )
            )


        # ====================================================
        # Attention length와 tokenizer length check
        # ====================================================

        if (
            attn_np.shape[
                2
            ]
            !=
            token_count
        ):

            raise RuntimeError(
                (
                    "Attention seq length와 "
                    "input token 수가 다릅니다.\n"
                    f"attention={attn_np.shape[2]}\n"
                    f"tokens={token_count}"
                )
            )


        n_layers = (
            attn_np.shape[
                0
            ]
        )

        n_heads = (
            attn_np.shape[
                1
            ]
        )

        n_words = len(
            ud_forms
        )


        # ====================================================
        # 7. Subtoken Attention -> UD word Attention
        #
        # Target subtokens:
        #     SUM
        #
        # Query subtokens:
        #     MEAN
        # ====================================================

        word_attn = np.zeros(
            (
                n_layers,
                n_heads,
                n_words,
                n_words
            ),
            dtype=np.float32
        )


        for (
            query_word_idx,
            query_group
        ) in enumerate(
            word_groups
        ):

            for (
                target_word_idx,
                target_group
            ) in enumerate(
                word_groups
            ):

                # ============================================
                # Target subtokens SUM
                #
                # [layers, heads, all-query, target-subtokens]
                #
                # ->
                #
                # [layers, heads, all-query]
                # ============================================

                target_sum = (
                    attn_np[
                        :,
                        :,
                        :,
                        target_group
                    ]
                    .sum(
                        axis=-1
                    )
                )


                # ============================================
                # Query subtokens MEAN
                #
                # ->
                #
                # [layers, heads]
                # ============================================

                query_mean = (
                    target_sum[
                        :,
                        :,
                        query_group
                    ]
                    .mean(
                        axis=-1
                    )
                )


                word_attn[
                    :,
                    :,
                    query_word_idx,
                    target_word_idx
                ] = (
                    query_mean
                )


        # ====================================================
        # Numerical validation
        # ====================================================

        if not np.isfinite(
            word_attn
        ).all():

            raise RuntimeError(
                "Word-level attention에 NaN/Inf 발생"
            )


        # ====================================================
        # Debug
        # ====================================================

        if debug:

            print()
            print("=" * 80)
            print(
                "[KoGPT2 DIRECT UD TOKENIZATION]"
            )
            print("=" * 80)


            print(
                "\nCanonical sentence:"
            )
            print(
                canonical_sentence
            )


            print(
                "\nUD forms:"
            )
            print(
                ud_forms
            )


            print(
                "\nSubtokens:"
            )
            print(
                subtokens
            )


            print(
                "\nWord groups:"
            )


            for word_idx, group in enumerate(
                word_groups
            ):

                group_tokens = [
                    subtokens[
                        idx
                    ]

                    for idx
                    in group
                ]


                print(
                    f"{word_idx:>3} | "
                    f"{ud_forms[word_idx]:<20} | "
                    f"{group} | "
                    f"{group_tokens}"
                )


            print(
                "\nRaw attention shape:"
            )
            print(
                attn_np.shape
            )


            print(
                "\nWord attention shape:"
            )
            print(
                word_attn.shape
            )


            # ================================================
            # word-level attention row sum sanity check
            # ================================================

            row_sums = (
                word_attn[
                    0,
                    0
                ]
                .sum(
                    axis=-1
                )
            )


            print(
                "\nLayer 0 / Head 0 "
                "word attention row sums:"
            )


            print(
                np.round(
                    row_sums,
                    6
                )
            )


            print(
                "\nAll finite:"
            )

            print(
                np.isfinite(
                    word_attn
                ).all()
            )


            print("=" * 80)
            print()


        # ====================================================
        # Attention data
        # ====================================================

        return {

            "attention": [
                {
                    "name":
                        "KoGPT2",

                    "attn":
                        word_attn.tolist(),

                    "left_text":
                        list(
                            ud_forms
                        ),

                    "right_text":
                        list(
                            ud_forms
                        ),
                }
            ],

            "canonical_sentence":
                canonical_sentence,

            "subtoken_count":
                token_count,

            "default_filter":
                "0",

            "root_div_id":
                (
                    "attention-"
                    +
                    uuid.uuid4().hex
                ),
        }


    # ========================================================
    # 8. Sentence wrapper
    # ========================================================

    def get_attention_for_sentence(
        full_sentence_df,
        debug=False
    ):

        full_sorted = (
            full_sentence_df
            .sort_values(
                "id"
            )
            .reset_index(
                drop=True
            )
        )


        ud_forms = (
            full_sorted[
                "form"
            ]
            .astype(str)
            .tolist()
        )


        return GPT2_kor_Attention(
            ud_forms=
                ud_forms,

            debug=
                debug
        )


    # ========================================================
    # 9. UD ID -> Word Attention Index
    #
    # 여기서는 문자열 재매칭하지 않는다.
    #
    # word_attn 자체가 UD word 순서로 construction되었기
    # 때문에 position mapping만 사용한다.
    # ========================================================

    def build_ud_to_attention_index_map(
        full_sentence_df,
        attention_data
    ):

        full_sorted = (
            full_sentence_df
            .sort_values(
                "id"
            )
            .reset_index(
                drop=True
            )
        )


        ud_ids = (
            full_sorted[
                "id"
            ]
            .astype(int)
            .tolist()
        )


        ud_forms = (
            full_sorted[
                "form"
            ]
            .astype(str)
            .tolist()
        )


        attn_tokens = (
            attention_data[
                "attention"
            ][0][
                "left_text"
            ]
        )


        # ====================================================
        # construction상 수만 같으면 mapping 가능
        # ====================================================

        if len(
            ud_ids
        ) != len(
            attn_tokens
        ):

            raise AttentionPipelineError(
                "DEP_MAPPING",
                (
                    "UD word 수와 attention word 수 불일치: "
                    f"{len(ud_ids)} != "
                    f"{len(attn_tokens)}"
                )
            )


        mapping = {

            ud_id:
                position

            for position, ud_id
            in enumerate(
                ud_ids
            )
        }


        return (
            mapping,
            ud_forms
        )


    # ========================================================
    # 10. Dependency-level Attention
    # ========================================================

    def compute_dependency_attention_wide_for_group(
        full_sentence_df,
        analysis_df,
        attention_data,
        normalize_entropy=True
    ):

        attn_all_layers = (
            attention_data[
                "attention"
            ][0][
                "attn"
            ]
        )


        n_layers = len(
            attn_all_layers
        )


        n_heads = (
            len(
                attn_all_layers[
                    0
                ]
            )
            if n_layers > 0
            else 0
        )


        (
            ud_id_to_attn_idx,
            attn_tokens
        ) = (
            build_ud_to_attention_index_map(
                full_sentence_df,
                attention_data
            )
        )


        results = []


        quote_tokens = {
            '"',
            "'",
            "“",
            "”",
            "‘",
            "’",
            "`",
            "''",
            "``",
        }


        for _, row in analysis_df.iterrows():

            # ------------------------------------------------
            # quote dependency 제외
            # ------------------------------------------------

            if str(
                row[
                    "form"
                ]
            ) in quote_tokens:

                continue


            if str(
                row[
                    "head_form"
                ]
            ) in quote_tokens:

                continue


            dep_id = safe_int(
                row[
                    "id"
                ]
            )


            head_id = safe_int(
                row[
                    "head"
                ]
            )


            if dep_id is None:
                continue


            # ROOT 제외
            if (
                head_id is None
                or
                head_id == 0
            ):

                continue


            dep_idx = (
                ud_id_to_attn_idx.get(
                    dep_id
                )
            )


            head_idx = (
                ud_id_to_attn_idx.get(
                    head_id
                )
            )


            if (
                dep_idx is None
                or
                head_idx is None
            ):

                raise AttentionPipelineError(
                    "DEP_MAPPING",
                    (
                        f"Dependency mapping 실패: "
                        f"dep={dep_id}:{row['form']} / "
                        f"head={head_id}:{row['head_form']}"
                    )
                )


            # =================================================
            # Causal direction
            #
            # 항상:
            #
            # later word -> earlier word
            #
            # =================================================

            if dep_idx > head_idx:

                query_idx = (
                    dep_idx
                )

                target_idx = (
                    head_idx
                )

                query_role = (
                    "dependent"
                )

                target_role = (
                    "head"
                )

                query_id = (
                    dep_id
                )

                target_id = (
                    head_id
                )

                query_form = str(
                    row[
                        "form"
                    ]
                )

                target_form = str(
                    row[
                        "head_form"
                    ]
                )


            elif head_idx > dep_idx:

                query_idx = (
                    head_idx
                )

                target_idx = (
                    dep_idx
                )

                query_role = (
                    "head"
                )

                target_role = (
                    "dependent"
                )

                query_id = (
                    head_id
                )

                target_id = (
                    dep_id
                )

                query_form = str(
                    row[
                        "head_form"
                    ]
                )

                target_form = str(
                    row[
                        "form"
                    ]
                )


            else:

                continue


            # =================================================
            # Metadata
            # =================================================

            result_row = {

                "source_file":
                    row[
                        "source_file"
                    ],

                "newdoc_id":
                    row[
                        "newdoc_id"
                    ],

                "sent_id":
                    row[
                        "sent_id"
                    ],

                "newpar_id":
                    row[
                        "newpar_id"
                    ],

                "sentence_text":
                    row[
                        "sentence_text"
                    ],

                "sentence_text_ud":
                    row[
                        "sentence_text_ud"
                    ],

                "canonical_sentence":
                    attention_data[
                        "canonical_sentence"
                    ],


                # ============================================
                # UD dependency
                # ============================================

                "dependent_id":
                    dep_id,

                "dependent_form":
                    row[
                        "form"
                    ],

                "dependent_lemma":
                    row[
                        "lemma"
                    ],

                "dependent_upos":
                    row[
                        "upos"
                    ],

                "dependent_xpos":
                    row[
                        "xpos"
                    ],

                "head_id":
                    head_id,

                "head_form":
                    row[
                        "head_form"
                    ],

                "deprel":
                    row[
                        "deprel"
                    ],


                # ============================================
                # Attention word index
                # ============================================

                "dep_attention_index":
                    dep_idx,

                "head_attention_index":
                    head_idx,

                "index_mapping_ok":
                    1,


                # ============================================
                # Causal query / target
                # ============================================

                "query_attention_index":
                    query_idx,

                "target_attention_index":
                    target_idx,

                "query_role":
                    query_role,

                "target_role":
                    target_role,

                "query_id":
                    query_id,

                "target_id":
                    target_id,

                "query_form":
                    query_form,

                "target_form":
                    target_form,


                # ============================================
                # Linear distance
                # ============================================

                "attention_distance":
                    (
                        query_idx
                        -
                        target_idx
                    ),


                "subtoken_count":
                    attention_data[
                        "subtoken_count"
                    ],
            }


            attn_vals = []
            ent_vals = []


            # =================================================
            # Layer × Head
            # =================================================

            for layer_idx in range(
                n_layers
            ):

                layer = np.asarray(
                    attn_all_layers[
                        layer_idx
                    ],
                    dtype=np.float64
                )


                for head_num in range(
                    n_heads
                ):

                    head_matrix = (
                        layer[
                            head_num
                        ]
                    )


                    attn_col = (
                        f"attn_to_target_"
                        f"L{layer_idx}_"
                        f"H{head_num}"
                    )


                    ent_col = (
                        f"attn_entropy_"
                        f"L{layer_idx}_"
                        f"H{head_num}"
                    )


                    # ========================================
                    # Bounds check
                    # ========================================

                    if (
                        query_idx
                        >=
                        head_matrix.shape[
                            0
                        ]
                    ):

                        raise AttentionPipelineError(
                            "DEP_MAPPING",
                            (
                                "query index 범위 초과: "
                                f"{query_idx} / "
                                f"{head_matrix.shape}"
                            )
                        )


                    if (
                        target_idx
                        >=
                        head_matrix.shape[
                            1
                        ]
                    ):

                        raise AttentionPipelineError(
                            "DEP_MAPPING",
                            (
                                "target index 범위 초과: "
                                f"{target_idx} / "
                                f"{head_matrix.shape}"
                            )
                        )


                    # ========================================
                    # Query row
                    # ========================================

                    query_row = np.asarray(
                        head_matrix[
                            query_idx
                        ],
                        dtype=np.float64
                    )


                    # ========================================
                    # later -> earlier target
                    # ========================================

                    attn_to_target = float(
                        query_row[
                            target_idx
                        ]
                    )


                    # ========================================
                    # Entropy
                    # ========================================

                    entropy_value = (
                        shannon_entropy(
                            query_row,
                            base=2,
                            normalize=
                                normalize_entropy
                        )
                    )


                    result_row[
                        attn_col
                    ] = (
                        attn_to_target
                    )


                    result_row[
                        ent_col
                    ] = (
                        entropy_value
                    )


                    attn_vals.append(
                        attn_to_target
                    )


                    ent_vals.append(
                        entropy_value
                    )


            # =================================================
            # Summary
            # =================================================

            result_row[
                "attn_to_target_mean"
            ] = (
                float(
                    np.mean(
                        attn_vals
                    )
                )
                if attn_vals
                else np.nan
            )


            result_row[
                "attn_to_target_std"
            ] = (
                float(
                    np.std(
                        attn_vals
                    )
                )
                if attn_vals
                else np.nan
            )


            result_row[
                "attn_entropy_mean"
            ] = (
                float(
                    np.mean(
                        ent_vals
                    )
                )
                if ent_vals
                else np.nan
            )


            result_row[
                "attn_entropy_std"
            ] = (
                float(
                    np.std(
                        ent_vals
                    )
                )
                if ent_vals
                else np.nan
            )


            results.append(
                result_row
            )


        return pd.DataFrame(
            results
        )


    # ========================================================
    # 11. Main Pipeline
    # ========================================================

    def run_attention_pipeline(
        tsv_input,
        output_path,
        normalize_entropy=True
    ):

        ud_rows = (
            tsv_to_ud_rows(
                tsv_input
            )
        )


        ud_df = pd.DataFrame(
            ud_rows
        )


        if ud_df.empty:

            raise ValueError(
                "입력 UD TSV에 분석 가능한 row가 없습니다."
            )


        print()
        print("=" * 80)
        print("KoGPT2 UD Attention Pipeline")
        print("=" * 80)


        print(
            f"UD rows          : "
            f"{len(ud_df)}"
        )


        print(
            f"Unique sentences : "
            f"{ud_df['sent_id'].nunique()}"
        )


        print("=" * 80)


        all_results = []

        failed_sentences = []

        processed_count = 0


        grouped = (
            ud_df.groupby(
                [
                    "sent_id",
                    "sentence_text_ud"
                ],
                sort=False
            )
        )


        total_sentences = (
            len(
                grouped
            )
        )


        for sentence_number, (
            (
                sent_id,
                sentence_text_ud
            ),
            full_sentence_df
        ) in enumerate(
            grouped,
            start=1
        ):

            print()
            print(
                f"[Processing "
                f"{sentence_number}/"
                f"{total_sentences}] "
                f"sent_id={sent_id}"
            )


            # ================================================
            # UD order 고정
            # ================================================

            full_sentence_df = (
                full_sentence_df
                .sort_values(
                    "id"
                )
                .reset_index(
                    drop=True
                )
            )


            ud_forms = (
                full_sentence_df[
                    "form"
                ]
                .astype(str)
                .tolist()
            )


            canonical_sentence = (
                " ".join(
                    ud_forms
                )
            )


            print(
                f"Canonical: "
                f"{canonical_sentence}"
            )


            debug = (
                sentence_number
                <=
                debug_first_n
            )


            # =================================================
            # Attention Extraction
            # =================================================

            try:

                attention_data = (
                    get_attention_for_sentence(
                        full_sentence_df=
                            full_sentence_df,

                        debug=
                            debug
                    )
                )


            # =================================================
            # CUDA OOM
            # =================================================

            except torch.cuda.OutOfMemoryError as e:

                print(
                    f"[OOM] "
                    f"sent_id={sent_id}"
                )


                failed_sentences.append(
                    {
                        "sent_id":
                            sent_id,

                        "sentence_text_ud":
                            sentence_text_ud,

                        "canonical_sentence":
                            canonical_sentence,

                        "failure_type":
                            "OOM",

                        "stage":
                            "attention_extraction",

                        "error":
                            str(e),
                    }
                )


                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


                continue


            # =================================================
            # Known error
            # =================================================

            except AttentionPipelineError as e:

                print(
                    f"[Skip] "
                    f"{e.failure_type}: "
                    f"{e.message}"
                )


                failed_sentences.append(
                    {
                        "sent_id":
                            sent_id,

                        "sentence_text_ud":
                            sentence_text_ud,

                        "canonical_sentence":
                            canonical_sentence,

                        "failure_type":
                            e.failure_type,

                        "stage":
                            "attention_extraction",

                        "error":
                            e.message,
                    }
                )


                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


                continue


            # =================================================
            # Unknown
            # =================================================

            except Exception as e:

                print(
                    f"[Skip] UNKNOWN: "
                    f"{e}"
                )


                failed_sentences.append(
                    {
                        "sent_id":
                            sent_id,

                        "sentence_text_ud":
                            sentence_text_ud,

                        "canonical_sentence":
                            canonical_sentence,

                        "failure_type":
                            "UNKNOWN",

                        "stage":
                            "attention_extraction",

                        "error":
                            str(e),
                    }
                )


                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


                continue


            # =================================================
            # 분석 대상:
            # 기존 코드 유지
            #
            # is_forward_dep == 1
            # =================================================

            analysis_df = (
                full_sentence_df[
                    full_sentence_df[
                        "is_forward_dep"
                    ] == 1
                ]
                .copy()
            )


            if analysis_df.empty:

                print(
                    "[Skip] "
                    "is_forward_dep == 1 dependency 없음"
                )


                del attention_data


                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


                continue


            # =================================================
            # Dependency Attention
            # =================================================

            try:

                result_df = (
                    compute_dependency_attention_wide_for_group(
                        full_sentence_df=
                            full_sentence_df,

                        analysis_df=
                            analysis_df,

                        attention_data=
                            attention_data,

                        normalize_entropy=
                            normalize_entropy
                    )
                )


            except AttentionPipelineError as e:

                print(
                    f"[Skip] "
                    f"{e.failure_type}: "
                    f"{e.message}"
                )


                failed_sentences.append(
                    {
                        "sent_id":
                            sent_id,

                        "sentence_text_ud":
                            sentence_text_ud,

                        "canonical_sentence":
                            canonical_sentence,

                        "failure_type":
                            e.failure_type,

                        "stage":
                            "dependency_attention",

                        "error":
                            e.message,
                    }
                )


                del attention_data


                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


                continue


            except Exception as e:

                print(
                    f"[Skip] UNKNOWN: "
                    f"{e}"
                )


                failed_sentences.append(
                    {
                        "sent_id":
                            sent_id,

                        "sentence_text_ud":
                            sentence_text_ud,

                        "canonical_sentence":
                            canonical_sentence,

                        "failure_type":
                            "UNKNOWN",

                        "stage":
                            "dependency_attention",

                        "error":
                            str(e),
                    }
                )


                del attention_data


                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


                continue


            # =================================================
            # Store
            # =================================================

            if not result_df.empty:

                all_results.append(
                    result_df
                )


                processed_count += 1


                print(
                    f"[OK] "
                    f"{len(result_df)} dependencies"
                )


            del attention_data


            if torch.cuda.is_available():
                torch.cuda.empty_cache()


        # ====================================================
        # 12. Merge Results
        # ====================================================

        if all_results:

            wide_df = pd.concat(
                all_results,
                ignore_index=True
            )

        else:

            wide_df = (
                pd.DataFrame()
            )


        # ====================================================
        # Output directory
        # ====================================================

        output_dir = (
            os.path.dirname(
                os.path.abspath(
                    output_path
                )
            )
        )


        os.makedirs(
            output_dir,
            exist_ok=True
        )


        # ====================================================
        # Save main result
        # ====================================================

        wide_df.to_csv(
            output_path,
            sep="\t",
            index=False,
            encoding="utf-8-sig"
        )


        # ====================================================
        # Save failure log
        # ====================================================

        failed_path = (
            os.path.splitext(
                output_path
            )[0]
            +
            "_FAILED.tsv"
        )


        if failed_sentences:

            failed_df = (
                pd.DataFrame(
                    failed_sentences
                )
            )


            failed_df.to_csv(
                failed_path,
                sep="\t",
                index=False,
                encoding="utf-8-sig"
            )


            print()
            print(
                f"Failed log saved: "
                f"{failed_path}"
            )


            print()
            print(
                "Failure summary:"
            )


            print(
                failed_df[
                    "failure_type"
                ]
                .value_counts(
                    dropna=False
                )
            )


        else:

            # 이전 실행에서 만들어진 FAILED 파일이
            # 남아 있으면 혼동될 수 있으므로 삭제
            if os.path.exists(
                failed_path
            ):

                os.remove(
                    failed_path
                )


            print()
            print(
                "Failed sentences: 0"
            )


        # ====================================================
        # Final Summary
        # ====================================================

        print()
        print("=" * 80)
        print("DONE")
        print("=" * 80)


        print(
            f"Processed sentence groups : "
            f"{processed_count}"
        )


        print(
            f"Failed sentence groups    : "
            f"{len(failed_sentences)}"
        )


        print(
            f"Output rows               : "
            f"{len(wide_df)}"
        )


        print(
            f"Saved                     : "
            f"{output_path}"
        )


        # ====================================================
        # Attention sanity check
        # ====================================================

        if not wide_df.empty:

            attention_columns = [
                column

                for column
                in wide_df.columns

                if column.startswith(
                    "attn_to_target_L"
                )
            ]


            entropy_columns = [
                column

                for column
                in wide_df.columns

                if column.startswith(
                    "attn_entropy_L"
                )
            ]


            if attention_columns:

                total_values = (
                    len(
                        wide_df
                    )
                    *
                    len(
                        attention_columns
                    )
                )


                nan_values = int(
                    wide_df[
                        attention_columns
                    ]
                    .isna()
                    .sum()
                    .sum()
                )


                finite_values = (
                    total_values
                    -
                    nan_values
                )


                print()
                print(
                    "Attention sanity check"
                )


                print(
                    f"  columns : "
                    f"{len(attention_columns)}"
                )


                print(
                    f"  total   : "
                    f"{total_values}"
                )


                print(
                    f"  finite  : "
                    f"{finite_values}"
                )


                print(
                    f"  NaN     : "
                    f"{nan_values}"
                )


                if total_values > 0:

                    print(
                        f"  finite% : "
                        f"{finite_values / total_values * 100:.2f}%"
                    )


            if entropy_columns:

                entropy_nan = int(
                    wide_df[
                        entropy_columns
                    ]
                    .isna()
                    .sum()
                    .sum()
                )


                print(
                    f"  entropy NaN : "
                    f"{entropy_nan}"
                )


        print("=" * 80)


        return (
            wide_df
        )


    # ========================================================
    # RUN
    # ========================================================

    return run_attention_pipeline(
        tsv_input=
            dirPath,

        output_path=
            outPutPath,

        normalize_entropy=
            normalize_entropy
    )


# ============================================================
# Execute
# ============================================================

if __name__ == "__main__":

    wide_df = processing_gpt2_eng(

        "../Data/"
        "ko_gsd_kaist-ud.tsv",

        "../Results/"
        "ko_gsd_kaist-ud_attention_wide_GPT2.tsv",

        normalize_entropy=True,

        # 최초 3개 문장만 상세 디버그
        debug_first_n=3,

        model_name="skt/kogpt2-base-v2",
    )