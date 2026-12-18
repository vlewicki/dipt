# Digital Information Protection Technologies
Master's Program. 1st Semester.


Laptop setup:
```
uv pip install --index=https://download.pytorch.org/whl/cpu torch torchvision
uv pip install "transformers[torch]"
```

BERT Finetuning script
https://colab.research.google.com/drive/1f5PtdOH2ElsfqYGtZO-iZfTVyNdswCl9?usp=sharing

save model to local dir

Running evaluation:
```
uv run cw evaluate --model-path <local dir>
uv run lab1 # PII extraction
```