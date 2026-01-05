# BERT Attention Visualization

A tool for visualizing attention patterns in BERT (Bidirectional Encoder Representations from Transformers) using masked language modeling. This project predicts masked tokens in sentences and generates heatmap visualizations of the self-attention weights across all layers and attention heads.

## Features

- **Masked Token Prediction**: Predicts the top K most likely tokens for `[MASK]` positions using BERT's masked language modeling capability
- **Comprehensive Attention Visualization**: Generates attention heatmap diagrams for all 12 layers × 12 heads = **144 total diagrams** per sentence
- **Color-Coded Attention Weights**: Grayscale heatmaps where lighter colors indicate higher attention scores (0.0 = black, 1.0 = white)
- **Token-Level Analysis**: Visualizes how each token attends to every other token in the sequence

## Requirements

| Package | Purpose |
|---------|---------|
| `pillow` | Image generation for attention heatmaps |
| `torch` | PyTorch backend for BERT model inference |
| `transformers` | Hugging Face library for BERT model and tokenizer |

### Python Version

**Python 3.11 is recommended** due to TensorFlow/PyTorch compatibility. Python 3.14+ may have issues with some dependencies.

## Installation

### 1. Clone or Download the Project

```bash
cd /path/to/attention
```

### 2. Create a Virtual Environment

```bash
# Create virtual environment with Python 3.11
python3.11 -m venv venv

# Activate the virtual environment
source venv/bin/activate  # On macOS/Linux
# or
venv\Scripts\activate     # On Windows
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Implementation Note

This project uses **PyTorch** as the backend (not TensorFlow). The original requirements.txt includes TensorFlow for compatibility, but the main script (`mask.py`) uses PyTorch's `BertForMaskedLM` because:
- TensorFlow BERT classes are deprecated in transformers v4.57+
- PyTorch provides better compatibility with current transformer versions

## Usage

### Running the Main Script

```bash
# Activate virtual environment first
source venv/bin/activate

# Run the script (it will prompt for input)
python mask.py
```

### Input Format

Enter a sentence containing the `[MASK]` token where you want BERT to predict:

```
Text: The cat sat on the [MASK].
```

### Example Session

```bash
$ echo "The cat sat on the [MASK]." | python mask.py
Text: The cat sat on the floor.
The cat sat on the bed.
The cat sat on the couch.
```

### Output Files

The script generates attention visualization files in the current directory:

```
Attention_Layer1_Head1.png
Attention_Layer1_Head2.png
...
Attention_Layer12_Head12.png
```

Each file shows a heatmap where:
- **Rows**: Source tokens (the token doing the "attending")
- **Columns**: Target tokens (the tokens being attended to)
- **Cell brightness**: Attention weight (lighter = higher attention)

## Project Structure

```
attention/
├── mask.py                    # Main script for prediction and visualization
├── requirements.txt           # Python dependencies
├── analysis.md               # Linguistic analysis of attention patterns
├── analyze_attention.py      # Script for programmatic attention analysis
├── analyze_specific_heads.py # Detailed analysis of specific attention heads
├── assets/
│   └── fonts/
│       └── OpenSans-Regular.ttf  # Font for diagram labels
├── analysis_diagrams/        # Generated diagrams from analysis
└── README.md                 # This file
```

### File Descriptions

| File | Description |
|------|-------------|
| `mask.py` | Main entry point. Tokenizes input, runs BERT inference, prints predictions, and generates 144 attention diagrams |
| `analysis.md` | Detailed linguistic analysis identifying which attention heads capture specific language patterns |
| `analyze_attention.py` | Utility script to programmatically analyze attention patterns between specific tokens |
| `analyze_specific_heads.py` | Script for in-depth analysis of individual attention heads across multiple sentences |

## Analysis Results

Through systematic analysis of attention patterns, we identified several attention heads with interpretable linguistic functions:

| Layer | Head | Linguistic Function | Description |
|-------|------|---------------------|-------------|
| 7 | 12 | **Subject-Verb** | Verbs strongly attend to their subjects (weights 0.65-0.91) |
| 4 | 6 | **Modifier Chains** | Tokens attend to immediately preceding modifiers (noun→adj→det) |
| 8 | 11 | **Noun Phrase Heads** | Determiners/adjectives attend directly to head nouns, skipping modifiers |
| 9 | 11 | **Long-Distance Dependencies** | Main verbs attend to subjects across relative clauses |

### Key Findings

1. **Layer Depth Correlates with Abstraction**:
   - Early layers (1-4): Local, surface-level patterns
   - Middle layers (5-8): Phrase-level structure
   - Later layers (9-12): Long-distance dependencies

2. **Complementary Representations**: Different heads encode the same structure differently (linear chains vs. hierarchical jumps)

3. **Special Token Attention**: `[SEP]` often serves as a "null" attention target when no specific relationship applies

For complete analysis with evidence tables, see [`analysis.md`](analysis.md).

## Implementation Details

### Model

- **Model**: `bert-base-uncased` from Hugging Face
- **Architecture**: 12 layers, 12 attention heads per layer, 768 hidden dimensions
- **Vocabulary**: ~30,000 WordPiece tokens

### Visualization Parameters

```python
GRID_SIZE = 40        # Pixels per cell in the attention grid
PIXELS_PER_WORD = 200 # Space reserved for token labels
K = 3                 # Number of top predictions to display
```

### Attention Score to Color Mapping

Attention scores (0.0 to 1.0) are mapped to grayscale values (0 to 255):
- `0.0` → Black (0, 0, 0)
- `0.5` → Gray (127, 127, 127)  
- `1.0` → White (255, 255, 255)

## Example Output

### Predictions
For input `"The chef [MASK] the delicious meal."`:
```
The chef served the delicious meal.
The chef prepared the delicious meal.
The chef enjoyed the delicious meal.
```

### Attention Visualization

Each generated diagram shows:
- Token labels on rows (source) and columns (target)
- Grayscale cells indicating attention weights
- Filename indicates layer and head number

Example: `Attention_Layer7_Head12.png` shows the attention pattern for Layer 7, Head 12 (the subject-verb head).

## Troubleshooting

### "No module named 'tf_keras'"
Install the compatibility package:
```bash
pip install tf-keras
```

### TensorFlow not found for Python 3.14+
Use Python 3.11 instead:
```bash
python3.11 -m venv venv
```

### Model download issues
The first run downloads the BERT model (~440MB). Ensure you have internet connectivity and sufficient disk space.

## References

- [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [What Does BERT Look At? An Analysis of BERT's Attention](https://arxiv.org/abs/1906.04341)

