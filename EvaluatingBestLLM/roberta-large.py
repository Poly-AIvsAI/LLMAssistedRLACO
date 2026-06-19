# Load model directly
from transformers import AutoTokenizer, AutoModelForMaskedLM

tokenizer = AutoTokenizer.from_pretrained("FacebookAI/roberta-large")
model = AutoModelForMaskedLM.from_pretrained("FacebookAI/roberta-large")