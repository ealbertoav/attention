"""Analyze specific attention heads in detail."""
import torch
from transformers import AutoTokenizer, BertForMaskedLM
import numpy as np

MODEL = "bert-base-uncased"

def analyze_head(tokenizer, model, sentences, layer, head, description):
    """Analyze a specific head across multiple sentences."""
    print(f"\n{'='*80}")
    print(f"LAYER {layer}, HEAD {head}: {description}")
    print(f"{'='*80}")
    
    for sentence in sentences:
        inputs = tokenizer(sentence, return_tensors="pt")
        tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        
        with torch.no_grad():
            result = model(**inputs, output_attentions=True)
        
        attn_matrix = result.attentions[layer-1][0, head-1].numpy()
        
        print(f"\nSentence: '{sentence}'")
        print(f"Tokens: {tokens}")
        print("\nAttention patterns (source -> targets with weights):")
        
        for i, token in enumerate(tokens):
            if token in ['[CLS]', '[SEP]', '[PAD]']:
                continue
            # Get top 3 attention targets
            top_indices = np.argsort(attn_matrix[i])[-3:][::-1]
            attn_str = " | ".join([f"{tokens[j]}:{attn_matrix[i,j]:.2f}" for j in top_indices])
            print(f"  {token:12} -> {attn_str}")

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = BertForMaskedLM.from_pretrained(MODEL, attn_implementation="eager")
    model.eval()
    
    # Test sentences for subject-verb relationship
    subj_verb_sentences = [
        "The dog chased the cat.",
        "The dogs chase the cats.",
        "The teacher explained the lesson.",
        "The students study the material.",
        "The bird flew over the house.",
    ]
    
    # Test sentences for determiner/adjective-noun relationship
    det_noun_sentences = [
        "The big red box sat on the table.",
        "A small white cat slept on the bed.",
        "The old wooden chair broke yesterday.",
        "An angry young man shouted loudly.",
    ]
    
    # Test sentences for preposition-object relationship
    prep_sentences = [
        "The book is on the table.",
        "She walked to the store.",
        "He sat in the chair.",
        "They ran through the park.",
    ]
    
    # Analyze Layer 7, Head 12 - appears to capture subject-verb
    analyze_head(tokenizer, model, subj_verb_sentences, 7, 12, 
                 "Subject-Verb Relationship")
    
    # Analyze Layer 4, Head 6 - appears to capture the preceding token (adj-noun, det-noun)
    analyze_head(tokenizer, model, det_noun_sentences, 4, 6,
                 "Preceding Token / Modifier-Noun Relationship")
    
    # Analyze Layer 9, Head 11 - appears to capture a long-distance subject
    long_dist_sentences = [
        "The cat that the dog chased ran away.",
        "The book that I read was interesting.",
        "The man who she met was tall.",
    ]
    analyze_head(tokenizer, model, long_dist_sentences, 9, 11,
                 "Long-Distance Dependencies")
    
    # Analyze Layer 8, Head 11 - determiner to noun
    analyze_head(tokenizer, model, det_noun_sentences, 8, 11,
                 "Determiner-to-Noun Head Relationship")

    # Analyze Layer 6, Head 1 - preposition to object
    analyze_head(tokenizer, model, prep_sentences, 6, 1,
                 "Preposition-Object Relationship")

if __name__ == "__main__":
    main()

