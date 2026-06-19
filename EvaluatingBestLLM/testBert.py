from evaluate import load
from bert_score.utils import model2layers

bertscore = load("/home/users/tholl/phase1LLMTest/bertscore.py")
predictions = ["hello there", "general kenobi"]
references = ["hello there", "general kenobi"]
results = bertscore.compute(predictions=predictions,references=references,model_type="/home/users/tholl/.cache/huggingface/hub/models--FacebookAI--roberta-large/snapshots/722cf37b1afa9454edce342e7895e588b6ff1d59",num_layers=model2layers["roberta-large"])
print(results)