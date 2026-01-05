"""Script to analyze attention patterns across different sentences."""
import torch
from transformers import AutoTokenizer, BertForMaskedLM
import numpy as np

MODEL = "bert-base-uncased"

def analyze_sentence(text, tokenizer, model):
    """Analyze attention patterns for a given sentence."""
    inputs = tokenizer(text, return_tensors="pt")
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    
    with torch.no_grad():
        result = model(**inputs, output_attentions=True)
    
    # result.attentions is a tuple of 12 layers, each with shape (batch, heads, seq, seq)
    attentions = result.attentions
    
    return tokens, attentions

def find_attention_patterns(tokens, attentions, source_token, target_token):
    """Find which heads attend strongly from source to target token."""
    try:
        source_idx = tokens.index(source_token)
        target_idx = tokens.index(target_token)
    except ValueError:
        return []
    
    results = []
    for layer_idx, layer_attn in enumerate(attentions):
        for head_idx in range(layer_attn.shape[1]):
            attn_weight = layer_attn[0, head_idx, source_idx, target_idx].item()
            if attn_weight > 0.1:  # Threshold for "strong" attention
                results.append((layer_idx + 1, head_idx + 1, attn_weight))
    
    return sorted(results, key=lambda x: -x[2])

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = BertForMaskedLM.from_pretrained(MODEL, attn_implementation="eager")
    model.eval()
    
    test_cases = [
        # (sentence, description, source_token, target_token)
        ("The dog chased the ball.", "Subject-Verb", "chased", "dog"),
        ("The dogs chase the ball.", "Subject-Verb (plural)", "chase", "dogs"),
        ("The big red box sat on the table.", "Adjective-Noun", "box", "red"),
        ("The big red box sat on the table.", "Adjective-Noun", "box", "big"),
        ("The chef prepared the delicious meal.", "Subject-Verb", "prepared", "chef"),
        ("She gave him the book yesterday.", "Verb-Object", "gave", "book"),
        ("The cat that the dog chased ran away.", "Relative clause", "ran", "cat"),
        ("I saw a bird in the garden.", "Determiner-Noun", "bird", "a"),
    ]
    
    print("=" * 80)
    print("ATTENTION PATTERN ANALYSIS")
    print("=" * 80)
    
    for sentence, desc, source, target in test_cases:
        print(f"\n{desc}: '{sentence}'")
        print(f"  Looking for attention from '{source}' to '{target}':")
        
        tokens, attentions = analyze_sentence(sentence, tokenizer, model)
        print(f"  Tokens: {tokens}")
        
        patterns = find_attention_patterns(tokens, attentions, source, target)
        if patterns:
            for layer, head, weight in patterns[:5]:
                print(f"    Layer {layer}, Head {head}: {weight:.3f}")
        else:
            print("    No strong attention found")
    
    # Analyze specific heads across multiple sentences
    print("\n" + "=" * 80)
    print("DETAILED HEAD ANALYSIS")
    print("=" * 80)
    
    # Analyze Layer 8, Head 11 (often captures subject-verb)
    # Analyze Layer 2, Head 1 (often captures adjacent tokens)
    heads_to_analyze = [(8, 11), (2, 1), (6, 1), (9, 6), (11, 2)]
    
    sentences = [
        "The dog chased the ball.",
        "The dogs chase the ball.",
        "The chef prepared the meal.",
        "The big red box sat on the table.",
    ]
    
    for layer, head in heads_to_analyze:
        print(f"\n--- Layer {layer}, Head {head} ---")
        for sentence in sentences:
            tokens, attentions = analyze_sentence(sentence, tokenizer, model)
            attn_matrix = attentions[layer-1][0, head-1].numpy()
            
            print(f"\n  '{sentence}'")
            print(f"  Tokens: {tokens}")
            
            # Show top attention patterns for each token
            for i, token in enumerate(tokens):
                if token in ['[CLS]', '[SEP]', '[PAD]']:
                    continue
                top_attns = np.argsort(attn_matrix[i])[-3:][::-1]
                attn_str = ", ".join([f"{tokens[j]}({attn_matrix[i,j]:.2f})" for j in top_attns])
                print(f"    {token} attends to: {attn_str}")

if __name__ == "__main__":
    main()

