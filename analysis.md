# Analysis

## Overview

This analysis examines the attention patterns in BERT (bert-base-uncased) to identify specific attention heads that capture distinct linguistic relationships. Through systematic testing with carefully designed sentences using `analyze_attention.py` and `analyze_specific_heads.py`, I identified five attention heads with interpretable linguistic functions.

### Test Sentences Used

**Subject-Verb Relationships:**
- "The dog chased the cat."
- "The dogs chase the cats."
- "The teacher explained the lesson."
- "The students study the material."
- "The bird flew over the house."

**Modifier-Noun Relationships:**
- "The big red box sat on the table."
- "A small white cat slept on the bed."
- "The old wooden chair broke yesterday."
- "An angry young man shouted loudly."

**Long-Distance Dependencies:**
- "The cat that the dog chased ran away."
- "The book that I read was interesting."
- "The man who she met was tall."

**Preposition-Object Relationships:**
- "The book is on the table."
- "She walked to the store."
- "He sat in the chair."
- "They ran through the park."

---

## Layer 7, Head 12: Subject-Verb Relationship

**Linguistic Function**: This attention head strongly captures the relationship between verbs and their subjects. When processing a verb, this head consistently attends back to the subject noun phrase with high attention weights.

**Evidence from Attention Patterns**:

| Sentence                            | Verb      | Subject  | Attention Weight |
|-------------------------------------|-----------|----------|------------------|
| "The dog chased the cat."           | chased    | dog      | 0.69             |
| "The dogs chase the cats."          | chase     | dogs     | 0.74             |
| "The teacher explained the lesson." | explained | teacher  | 0.65             |
| "The students study the material."  | study     | students | 0.91             |
| "The bird flew over the house."     | flew      | bird     | 0.72             |

**Quantitative Analysis** (from `analyze_attention.py`):
- "chased" → "dog": Layer 7, Head 12 scores **0.705** (highest among all heads)
- "chase" → "dogs": Layer 7, Head 12 scores **0.826** (highest among all heads)

**Observations**:
- The verb token consistently shows its highest attention weight directed at the subject noun
- This pattern holds regardless of whether the subject is singular or plural
- The attention weights are remarkably high (0.65–0.91), indicating a strong, consistent pattern
- This head appears to encode syntactic dependency information crucial for subject-verb agreement
- Interestingly, "over" also attends strongly to "flew" (0.78), showing verb-preposition relationships

Example Sentences:
- "The dog chased the cat." → "chased" attends to "dog" with weight 0.69
- "The students study the material." → "study" attends to "students" with weight 0.91

---

## Layer 4, Head 6: Preceding Token / Modifier-Noun Relationship

**Linguistic Function**: This attention head captures the relationship between tokens and their immediately preceding modifiers. It creates a linear chain linking each token to its immediate predecessor in noun phrases.

**Evidence from Attention Patterns**:

| Sentence                                | Token     | Attends To | Weight |
|-----------------------------------------|-----------|------------|--------|
| "The big red box sat on the table."     | big       | the        | 0.94   |
| "The big red box sat on the table."     | red       | big        | 0.54   |
| "The big red box sat on the table."     | box       | red        | 0.89   |
| "The big red box sat on the table."     | sat       | box        | 0.80   |
| "The big red box sat on the table."     | on        | sat        | 0.99   |
| "The big red box sat on the table."     | the       | on         | 0.97   |
| "The big red box sat on the table."     | table     | the        | 0.89   |
| "A small white cat slept on the bed."   | small     | a          | 0.80   |
| "A small white cat slept on the bed."   | white     | small      | 0.53   |
| "A small white cat slept on the bed."   | slept     | cat        | 0.69   |
| "A small white cat slept on the bed."   | on        | slept      | 0.98   |
| "The old wooden chair broke yesterday." | old       | the        | 0.89   |
| "The old wooden chair broke yesterday." | wooden    | old        | 0.74   |
| "The old wooden chair broke yesterday." | chair     | wooden     | 0.56   |
| "The old wooden chair broke yesterday." | yesterday | broke      | 0.72   |
| "An angry young man shouted loudly."    | angry     | an         | 0.91   |
| "An angry young man shouted loudly."    | young     | angry      | 0.66   |
| "An angry young man shouted loudly."    | man       | young      | 0.64   |
| "An angry young man shouted loudly."    | shouted   | man        | 0.62   |
| "An angry young man shouted loudly."    | loudly    | shouted    | 0.85   |

**Quantitative Analysis** (from `analyze_attention.py`):
- "box" → "red": Layer 4, Head 6 scores **0.892** (highest among all heads)

**Observations**:
- This head creates a consistent "chain" of attention: each token attends to its immediate predecessor
- The pattern extends beyond noun phrases to verb-adverb pairs ("loudly" → "shouted": 0.85)
- Prepositions strongly attend to preceding verbs ("on" → "sat": 0.99, "on" → "slept": 0.98)
- This effectively encodes the linear/sequential structure of sentences

Example Sentences:
- "The big red box sat on the table." → Chain: table(0.89)→the→on(0.97)→sat(0.99)→box(0.80)→red(0.89)→big(0.54)→the(0.94)
- "An angry young man shouted loudly." → "loudly" attends to "shouted" (0.85)

---

## Layer 8, Head 11: Determiner-to-Noun (Head of Noun Phrase)

**Linguistic Function**: This attention head links determiners and adjectives directly to the head noun of their noun phrase, skipping intermediate modifiers. This captures the hierarchical phrase structure.

**Evidence from Attention Patterns**:

| Sentence                                | Token     | Attends To | Weight |
|-----------------------------------------|-----------|------------|--------|
| "The big red box sat on the table."     | the       | box        | 0.85   |
| "The big red box sat on the table."     | big       | box        | 0.79   |
| "The big red box sat on the table."     | red       | box        | 0.41   |
| "The big red box sat on the table."     | on        | table      | 0.56   |
| "The big red box sat on the table."     | the (2nd) | table      | 0.57   |
| "A small white cat slept on the bed."   | a         | cat        | 0.80   |
| "A small white cat slept on the bed."   | small     | cat        | 0.73   |
| "A small white cat slept on the bed."   | white     | cat        | 0.37   |
| "A small white cat slept on the bed."   | on        | bed        | 0.65   |
| "A small white cat slept on the bed."   | the       | bed        | 0.68   |
| "The old wooden chair broke yesterday." | the       | chair      | 0.85   |
| "The old wooden chair broke yesterday." | old       | chair      | 0.84   |
| "The old wooden chair broke yesterday." | wooden    | chair      | 0.32   |
| "The old wooden chair broke yesterday." | broke     | chair      | 0.53   |
| "An angry young man shouted loudly."    | an        | man        | 0.65   |
| "An angry young man shouted loudly."    | angry     | man        | 0.35   |

**Observations**:
- Unlike Layer 4 Head 6, which chains through modifiers, this head jumps directly to the noun
- Determiners ("the," "a," "an") show very high attention to their head nouns (0.65–0.85)
- Adjectives also attend to the noun they modify, with closer adjectives having higher weights
- Prepositions attend to their object nouns ("on" → "table": 0.56, "on" → "bed": 0.65)
- This head encodes phrase structure rather than linear adjacency

Example Sentences:
- "The big red box sat on the table." → "the" attends directly to "box" (0.85), skipping "big" and "red"
- "A small white cat slept on the bed." → "a" attends directly to "cat" (0.80)

---

## Layer 9, Head 11: Long-Distance Dependencies and Relative Clauses

**Linguistic Function**: This attention head captures long-distance syntactic dependencies, particularly in sentences with relative clauses where the main verb must connect back to a distant subject.

**Evidence from Attention Patterns**:

| Sentence                                | Token       | Attends To | Weight |
|-----------------------------------------|-------------|------------|--------|
| "The cat that the dog chased ran away." | ran         | cat        | 0.52   |
| "The cat that the dog chased ran away." | away        | cat        | 0.42   |
| "The cat that the dog chased ran away." | that        | cat        | 0.17   |
| "The cat that the dog chased ran away." | chased      | dog        | 0.23   |
| "The book that I read was interesting." | was         | book       | 0.33   |
| "The book that I read was interesting." | interesting | book       | 0.21   |
| "The book that I read was interesting." | that        | book       | 0.28   |
| "The man who she met was tall."         | was         | man        | 0.69   |
| "The man who she met was tall."         | tall        | man        | 0.30   |
| "The man who she met was tall."         | who         | man        | 0.18   |

**Quantitative Analysis** (from `analyze_attention.py`):
- "ran" → "cat": Layer 9, Head 11 scores **0.515** (highest among all heads for this relationship)

**Observations**:
- In relative clause constructions, the main verb attends back to the true subject across the intervening clause
- "ran" in "The cat that the dog chased ran away" correctly attends to "cat" (0.52), not "dog"
- The relative pronoun ("that," "who") also attends to its antecedent noun
- This head helps resolve which noun is the subject of the main clause
- The pattern is consistent across different relative clause structures (that, who)

Example Sentences:
- "The cat that the dog chased ran away." → "ran" attends to "cat" (0.52), correctly identifying the subject
- "The man who she met was tall." → "was" attends to "man" (0.69)

---

## Layer 6, Head 1: Preposition-Object Relationship

**Linguistic Function**: This attention head captures relationships between prepositions and their object nouns, as well as general forward-looking dependencies within prepositional phrases.

**Evidence from Attention Patterns**:

| Sentence                     | Token     | Attends To | Weight |
|------------------------------|-----------|------------|--------|
| "The book is on the table."  | on        | table      | 0.11   |
| "The book is on the table."  | the (2nd) | table      | 0.17   |
| "She walked to the store."   | to        | store      | 0.31   |
| "She walked to the store."   | the       | store      | 0.48   |
| "He sat in the chair."       | in        | chair      | 0.33   |
| "He sat in the chair."       | the       | chair      | 0.38   |
| "They ran through the park." | through   | park       | 0.39   |
| "They ran through the park." | the       | park       | 0.43   |

**Additional Patterns Observed**:

| Sentence                      | Token     | Attends To | Weight |
|-------------------------------|-----------|------------|--------|
| "The dog chased the ball."    | the (1st) | dog        | 0.48   |
| "The dog chased the ball."    | chased    | ball       | 0.29   |
| "The dog chased the ball."    | the (2nd) | ball       | 0.44   |
| "The chef prepared the meal." | the (1st) | chef       | 0.61   |
| "The chef prepared the meal." | the (2nd) | meal       | 0.41   |

**Observations**:
- Prepositions show moderate attention to their object nouns (0.11–0.39)
- The determiner before the object noun shows stronger attention to the noun (0.17–0.48)
- This head also captures determiner-noun relationships in subject and object positions
- The pattern "through" → "park" (0.39) is the strongest preposition-object attention observed
- This head appears to encode forward-looking dependencies within phrases

Example Sentences:
- "They ran through the park." → "through" attends to "park" (0.39)
- "He sat in the chair." → "in" attends to "chair" (0.33)

---

## Summary of Identified Attention Heads

| Layer | Head | Linguistic Function            | Key Evidence                                     |
|-------|------|--------------------------------|--------------------------------------------------|
| 7     | 12   | **Subject-Verb**               | "study"→"students" (0.91), "chase"→"dogs" (0.74) |
| 4     | 6    | **Linear Modifier Chain**      | "box"→"red" (0.89), "on"→"sat" (0.99)            |
| 8     | 11   | **Noun Phrase Head**           | "the"→"box" (0.85), "a"→"cat" (0.80)             |
| 9     | 11   | **Long-Distance Dependencies** | "ran"→"cat" (0.52), "was"→"man" (0.69)           |
| 6     | 1    | **Preposition-Object**         | "through"→"park" (0.39), "in"→"chair" (0.33)     |

---

## Additional Observations

### Attention to Special Tokens
Many heads show high attention to [SEP] and [CLS] tokens. This appears to serve as a "default" or "null" attention when no specific linguistic relationship is relevant for that head at that position. For example, in Layer 6 Head 1, nouns like "book," "table," "store" often attend primarily to [SEP] (0.79–0.87).

### Layer Depth and Abstraction
- **Early layers (1–4)**: Capture local, surface-level patterns (adjacent tokens, immediate modifiers)
- **Middle layers (5-8)**: Capture phrase-level structure (noun phrases, verb phrases, preposition phrases)
- **Later layers (9–12)**: Capture longer-distance dependencies and more abstract relationships

### Complementary Heads
Layer 4 Head 6 and Layer 8 Head 11 provide complementary views of noun phrase structure:
- **Layer 4 Head 6**: Linear chain (noun → adj → adj → det) - encodes sequential order
- **Layer 8 Head 11**: Hierarchical structure (det/adj → head noun) - encodes phrase constituency

This suggests BERT encodes multiple representations of the same linguistic structure, which may help with different downstream tasks.

### Preposition-Object vs. Other Relationships
Layer 6 Head 1 shows weaker preposition-object attention (0.11–0.39) compared to the strong patterns seen in other heads. This may indicate that:
1. Preposition-object relationships are distributed across multiple heads
2. The relationship is partially captured by Layer 8 Head 11's noun phrase head pattern
3. Prepositions may rely more on positional encoding than attention for their object relationships

---

## Conclusion

BERT's attention mechanism develops specialized heads for different linguistic phenomena:

1. **Subject-verb agreement** (Layer 7, Head 12) - Verbs attend to subjects with weights 0.65-0.91
2. **Linear modifier chains** (Layer 4, Head 6) – Sequential attention with weights up to 0.99
3. **Noun phrase heads** (Layer 8, Head 11) - Determiners/adjectives attend to head nouns (0.65–0.85)
4. **Long-distance dependencies** (Layer 9, Head 11) – Main verbs attend to subjects across clauses (0.33–0.69)
5. **Preposition-object relationships** (Layer 6, Head 1) – Moderate attention to prepositional objects (0.11–0.39)

These findings align with prior research (Clark et al., 2019; Vig & Belinkov, 2019) showing that transformer attention heads can learn interpretable linguistic patterns without explicit supervision. The complementary nature of heads like Layer 4 Head 6 and Layer 8 Head 11 demonstrates that BERT encodes both linear and hierarchical representations of syntactic structure.
