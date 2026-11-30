# One-page summary

**Question.** Can a small neural network separate two classes that a straight line cannot, and do the explanations given for it hold up?

**Method.** A PyTorch network with two hidden layers of 64 units, trained on a synthetic two-feature dataset. The submitted run was reproduced, then tested with repeated seeds and follow-up experiments.

**Three findings**
1. The result reproduces: 95.50% validation accuracy and the same 1,500 test predictions.
2. Not every explanation held: standardizing made no measurable difference here, and the class 0 region is not closed.
3. Confidence far from the data is not reliable: networks trained with different random splits and starting weights disagree there.

**Limitations.** One synthetic dataset, no test labels, and comparisons use validation data.

Manidip Debnath, Oakland University. Student coursework. AI assistance (Claude) was used for the extension.
