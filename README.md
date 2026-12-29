# rag-finetune-eval

[![CI](https://github.com/Bae1009/rag-finetune-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/Bae1009/rag-finetune-eval/actions/workflows/ci.yml)

사내 문서 RAG 챗봇이 **"문서에 있는 것만, 출처를 달아서 답하고, 근거가 없으면 거절"**하도록 LoRA로 학습시키고, 그 결과를 **LLM 심판 없이 규칙으로 채점**하는 파이프라인입니다.

> LoRA fine-tuning for grounded RAG answers (cite `[doc:ID]` or refuse), with a deterministic grader (refusal, citation, key values, unsupported numbers) and a train/eval leakage gate that blocks training when eval questions leak into the training set.

## 문제

RAG 챗봇을 실제로 쓰게 하면 모델이 틀리는 방식은 대부분 세 가지였습니다.

1. 문서에 없는 내용을 그럴듯하게 지어냄 (특히 **숫자**)
2. 답이 있는데도 "모르겠다"고 거절함
3. 답은 맞는데 어느 문서에서 왔는지 알 수 없음

프롬프트만으로는 모델·질문에 따라 들쭉날쭉해서, 답변 형식 자체를 학습시키고 **같은 정답셋으로 학습 전후를 비교**하는 방식을 택했습니다.

## 방법

```
data (question, docs, gold_doc_ids, answer, key_values)
   │
   ├─ leakage gate ── 평가 질문과 학습 질문이 겹치면 학습 중단 (문자 3-gram Jaccard ≥ 0.8)
   ├─ train_lora   ── 답변 = "내용 [doc:ID]" 또는 고정 거절문, 모든 linear 층 LoRA r16
   │                  → 어댑터를 원본에 병합(merge)해 어떤 서버에서든 일반 모델로 서빙
   └─ evaluate     ── 같은 정답셋으로 base vs LoRA 채점 (vLLM 등 OpenAI 호환 서버)
```

**채점 규칙** (`rft/metrics.py`). 하나라도 어기면 오답입니다.

| 항목 | 기준 |
|---|---|
| 거절 | 근거 없는 질문엔 거절, 근거 있는 질문엔 거절하지 않음 |
| 인용 | 정답 문서를 하나 이상 인용, 컨텍스트에 없는 문서 ID 인용 금지 |
| 핵심값 | 필수 값(금액·기간·이름)이 답에 그대로 들어 있음 |
| 근거 없는 숫자 | 답에 나온 숫자가 문서·질문 어디에도 없으면 오답 |

LLM 심판 대신 규칙을 쓴 이유는 **결과가 매번 같고, 왜 틀렸는지 항목별로 바로 보이기** 때문입니다.

## 실무 결과 (사내 데이터, 데이터는 비공개)

같은 방법으로 사내 문서 검색 챗봇에 적용한 결과입니다. 데이터와 모델 가중치는 공개하지 않습니다.

| 실험 | 학습/평가 | 결과 |
|---|---|---|
| Qwen3-8B LoRA (근거 인용·거절 형식) | 학습 320 / 평가 60 | 정답 **40/60 → 60/60**, 운영형 데이터 40/60 → 59/60, 유출 0건 |
| Gemma-4-31B LoRA (RAG 답변 품질) | - | 올바른 거절 0.68 → 0.83, 근거 없는 숫자 31% → 10%. **대신 핵심값 정확도 0.94 → 0.86으로 하락** |
| bge-m3 임베딩 + 리랭커 파인튜닝 | 평가 질문 558개 | 검색 R@1 0.37 → 0.58, R@5 0.54 → 0.73, 리랭커 MRR 0.63 → 0.85 |
| Whisper 전체 파인튜닝 (참고) | 통화 82시간, 10여 회 실험 | 핵심어 정답 49/53 → 50/53. 기준을 넘은 설정은 1개뿐이라 나머지는 버림 |

**배운 점:** 좋아진 지표만 보면 안 됩니다. Gemma 실험은 거절과 환각은 좋아졌지만 핵심값 정확도가 떨어져서, 그 트레이드오프를 같이 보고하고 운영 반영 여부를 따로 판단했습니다. 학습한 LoRA는 병합 후 GPU와 다른 가속기(NPU)에서 출력이 같은지 비교한 뒤 배포했습니다.

## 실행

```bash
pip install -r requirements.txt

# 1) 채점기만 (GPU 불필요): 샘플 데이터의 저장된 답변을 채점
python -m rft.evaluate --data data/sample/eval.jsonl --outputs data/sample/base_outputs.jsonl
# -> accuracy 0.25: 맞음 1, 근거 없는 숫자 1, 지어낸 답 1, 잘못된 거절 1

# 2) 학습 (GPU, requirements-train.txt)
python -m rft.train_lora --config configs/qwen3-8b-lora.json

# 3) 병합 모델 서빙 후 평가
vllm serve runs/qwen3-8b-lora/merged --served-model-name lora
python -m rft.evaluate --data data/eval.jsonl --base-url http://localhost:8000/v1 --model lora --out results/lora.json

python -m pytest -q   # 5 passed
```

`data/sample/`은 가상의 회사 규정으로 만든 예시입니다.

## License

MIT
