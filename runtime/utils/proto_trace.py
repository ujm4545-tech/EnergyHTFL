import numpy as np

from utils.proto_utils import score_proto_dict_against_reference


def _pad_or_trim(values, target_len, pad_value=0.0):
    values = list(values)

    if len(values) < target_len:
        values.extend([pad_value] * (target_len - len(values)))
    elif len(values) > target_len:
        values = values[:target_len]

    return values


def _positive_delta(scores):
    deltas = []
    prev = 0.0

    for score in scores:
        score = float(score)
        deltas.append(float(max(0.0, score - prev)))
        prev = score

    return deltas


def build_local_epoch_profile(
    stat,
    prev_global_protos=None,
    score_eps=1e-12,
    profile_mode="ours_raw_knee",
):
    assigned_epochs = int(
        stat.get(
            "completed_local_epochs",
            stat.get("num_epochs", stat.get("assigned_local_epochs", 1))
        )
    )
    assigned_epochs = max(1, assigned_epochs)

    mode = str(profile_mode).lower()

    if mode == "paper_eats":
        # Eq. (10) updates observed epochs only. No last-value padding, gain
        # clipping, shifted cosine, or fabricated unexecuted epoch is allowed.
        raw_alignments = stat.get("epoch_alignment_history", None)
        if raw_alignments is not None and len(raw_alignments) > 0:
            epoch_scores = [float(x) for x in raw_alignments[:assigned_epochs]]
        else:
            history = stat.get("epoch_proto_history", [])[:assigned_epochs]
            epoch_scores = [
                float(score_proto_dict_against_reference(
                    protos, prev_global_protos, eps=score_eps, signed=True
                )) for protos in history
            ]
        return {
            "epoch_quality": epoch_scores,
            # Compatibility field only: scheduler uses epoch_quality itself.
            "marginal_gains": list(epoch_scores),
            "final_local_score": epoch_scores[-1] if epoch_scores else 0.0,
        }

    raw_gains = stat.get("epoch_marginal_alignment_gain", None)
    raw_aligns = stat.get("epoch_alignment_history", None)

    # --------------------------------------------------
    # 1) Client가 직접 업로드한 epoch similarity trace 사용
    # --------------------------------------------------
    if raw_aligns is not None and len(raw_aligns) > 0:
        # 현재 clientProtopru에서는 이 값이 epoch별 prototype similarity임
        epoch_scores = [
            float(max(0.0, x))
            for x in raw_aligns[:assigned_epochs]
        ]

    elif raw_gains is not None and len(raw_gains) > 0:
        # 주의:
        # 현재 clientProtopru의 epoch_marginal_alignment_gain도
        # 실제 의미는 marginal gain이 아니라 epoch별 similarity임.
        # 따라서 cumulative sum으로 바꾸면 안 됨.
        epoch_scores = [
            float(max(0.0, x))
            for x in raw_gains[:assigned_epochs]
        ]

    else:
        epoch_scores = []

    if len(epoch_scores) > 0:
        last_score = epoch_scores[-1]
        epoch_scores = _pad_or_trim(
            epoch_scores,
            assigned_epochs,
            pad_value=last_score,
        )

        # ours는 epoch별 similarity 자체를 gain처럼 사용
        if mode == "ours_raw_knee":
            marginal_gains = list(epoch_scores)

        # ablation도 reliability만 뺀 ours라면 similarity 자체 사용
        elif mode == "ablation_local_quality_cost_knee":
            marginal_gains = list(epoch_scores)

        # ours2는 별도 알고리즘이므로 true marginal delta 유지
        elif mode == "ours2":
            marginal_gains = _positive_delta(epoch_scores)

        # oort 등 기존 방식은 true marginal delta가 더 자연스러움
        else:
            marginal_gains = _positive_delta(epoch_scores)

        return {
            "epoch_quality": epoch_scores,
            "marginal_gains": marginal_gains,
            "final_local_score": float(epoch_scores[-1]) if len(epoch_scores) > 0 else 0.0,
        }

    # --------------------------------------------------
    # 2) fallback: epoch_proto_history가 있을 때 서버가 재구성
    # --------------------------------------------------
    epoch_proto_history = stat.get("epoch_proto_history", [])

    if (
        prev_global_protos is None
        or len(prev_global_protos) == 0
        or len(epoch_proto_history) == 0
    ):
        return {
            "epoch_quality": [0.0 for _ in range(assigned_epochs)],
            "marginal_gains": [0.0 for _ in range(assigned_epochs)],
            "final_local_score": 0.0,
        }

    epoch_scores = []

    for proto_dict in epoch_proto_history:
        score = score_proto_dict_against_reference(
            proto_dict,
            prev_global_protos,
            eps=score_eps,
        )
        epoch_scores.append(float(max(0.0, score)))

    if len(epoch_scores) < assigned_epochs:
        last_score = epoch_scores[-1] if len(epoch_scores) > 0 else 0.0
        epoch_scores.extend([last_score] * (assigned_epochs - len(epoch_scores)))
    elif len(epoch_scores) > assigned_epochs:
        epoch_scores = epoch_scores[:assigned_epochs]

    if mode == "ours_raw_knee":
        marginal_gains = list(epoch_scores)

    elif mode == "ablation_local_quality_cost_knee":
        marginal_gains = list(epoch_scores)

    elif mode == "ours2":
        marginal_gains = _positive_delta(epoch_scores)

    else:
        marginal_gains = _positive_delta(epoch_scores)

    return {
        "epoch_quality": epoch_scores,
        "marginal_gains": marginal_gains,
        "final_local_score": float(epoch_scores[-1]) if len(epoch_scores) > 0 else 0.0,
    }
