# LSTM Next-Word Prediction

Next-word prediction and text generation with an LSTM in PyTorch. The notebook trains a small language model on a short story and uses it to predict and generate the words that come next in a sentence.

It covers the whole pipeline in one place: tokenization with NLTK, building a vocabulary, turning sentences into training sequences, a custom `Dataset`/`DataLoader`, the model, training, prediction and evaluation.

## How it works

1. **Tokenize:** the story is lowercased and split into words and punctuation with NLTK's `word_tokenize`.
2. **Build the vocabulary:** each unique token gets an index. Index `0` (`<unk>`) stands for unknown words and padding.
3. **Make training sequences:** every prefix of every sentence becomes one example. For "the last train journey" that gives:

   | Input | Target |
   |---|---|
   | the | last |
   | the last | train |
   | the last train | journey |

4. **Pad:** sequences are left-padded with `0` to the same length (24 input tokens).
5. **Train:** the model reads the input sequence and predicts the next word.
6. **Generate:** the predicted word is appended to the text and fed back in, one word at a time.

## Model

```
Embedding(vocab_size, 100) → LSTM(100, 150) → Linear(150, vocab_size)
```

The LSTM's final hidden state goes through the linear layer to give a score for each word in the vocabulary. Training uses cross-entropy loss and Adam (learning rate 0.001, batch size 32, 50 epochs).

## Results

One run, with the random seed fixed at 42:

| | |
|---|---|
| Vocabulary size | 284 |
| Training sequences | 555 |
| Loss (epoch 1 → 50) | 100.9 → 2.5 |
| Accuracy | 96.94% |

The accuracy is measured on the training data. It shows how well the model memorised the story, not how well it handles new text.

Example outputs:

```
The station was → The station was small

Daniel checked the ticket → Daniel checked the ticket in his pocket and walked toward the train . . . . .
```

## Project structure

```
lstm-project/
├── notebook/
│   └── simple_lstm.ipynb   # The full pipeline
└── README.md
```

## Getting started

Requires Python 3.10 or later. It has been run on Python 3.14 with PyTorch 2.14 and NLTK 3.10.

```bash
git clone https://github.com/<your-username>/lstm-next-word-prediction.git
cd lstm-next-word-prediction

pip install torch nltk jupyter
jupyter notebook notebook/simple_lstm.ipynb
```

Run the cells from top to bottom. The notebook downloads the NLTK tokenizer data (`punkt`, `punkt_tab`) the first time it runs, if it isn't already installed. It uses a GPU when CUDA is available and the CPU otherwise.

For GPU support, install the PyTorch build for your CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/).

## Trying your own text

- **Predict one word:** `prediction(model, vocab, "your text here")`
- **Generate several words:** change `input_text` and `num_tokens` in the *Generate text automatically* cell.
- **Train on different text:** replace the `document` string. Each line is treated as one sentence.

Words the model hasn't seen are mapped to `<unk>`, so prompts work best with words from the story.

