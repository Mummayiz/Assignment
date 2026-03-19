# ERROR ANALYSIS REPORT

## Overview

Total failure cases analyzed: 15


## Individual Failure Case Analysis


### Case 725

**Journal Text:**  
> "not gonna lie i felt not very different. my breathing slowed for a moment."


**Ground Truth:**
- Emotional State: `neutral`
- Intensity: `4`

**Predictions:**
- Emotional State: `focused`
- Intensity: `4.0`
- Confidence: `0.251`

**Why the model failed:**
- Low reflection quality (vague) - unclear emotional expression
- Low model confidence (0.25) - ambiguous input pattern

---

### Case 678

**Journal Text:**  
> "Honestly felt good for a moment. Later it changed mind was all over the place."


**Ground Truth:**
- Emotional State: `calm`
- Intensity: `5`

**Predictions:**
- Emotional State: `neutral`
- Intensity: `4.0`
- Confidence: `0.283`

**Why the model failed:**
- Low reflection quality (vague) - unclear emotional expression
- Conflicting signals: high stress + high energy
- Conflicting label: labeled 'calm' despite high stress (possible labeling noise)
- Low model confidence (0.28) - ambiguous input pattern

---

### Case 560

**Journal Text:**  
> "by the end felt good for a moment."


**Ground Truth:**
- Emotional State: `mixed`
- Intensity: `2`

**Predictions:**
- Emotional State: `restless`
- Intensity: `3.0`
- Confidence: `0.291`

**Why the model failed:**
- Low reflection quality (vague) - unclear emotional expression
- Low model confidence (0.29) - ambiguous input pattern

---

### Case 901

**Journal Text:**  
> "hard to focus"


**Ground Truth:**
- Emotional State: `neutral`
- Intensity: `2`

**Predictions:**
- Emotional State: `calm`
- Intensity: `2.0`
- Confidence: `0.292`

**Why the model failed:**
- Very short text - insufficient information for model
- Low reflection quality (conflicted) - unclear emotional expression
- Low model confidence (0.29) - ambiguous input pattern

---

### Case 617

**Journal Text:**  
> "for some reason kinda calm now."


**Ground Truth:**
- Emotional State: `focused`
- Intensity: `2`

**Predictions:**
- Emotional State: `neutral`
- Intensity: `2.0`
- Confidence: `0.292`

**Why the model failed:**
- Ambiguous language - user expressing uncertainty
- Low reflection quality (conflicted) - unclear emotional expression
- Conflicting signals: high stress + high energy
- Low model confidence (0.29) - ambiguous input pattern

---

### Case 762

**Journal Text:**  
> "after the session i felt clear enough to plan, but my breathing slowed for a moment. ..."


**Ground Truth:**
- Emotional State: `focused`
- Intensity: `4`

**Predictions:**
- Emotional State: `focused`
- Intensity: `2.0`
- Confidence: `0.312`

**Why the model failed:**
- Low reflection quality (conflicted) - unclear emotional expression
- Low model confidence (0.31) - ambiguous input pattern

---

### Case 175

**Journal Text:**  
> "Honestly my mind felt crowded before moving on."


**Ground Truth:**
- Emotional State: `overwhelmed`
- Intensity: `1`

**Predictions:**
- Emotional State: `overwhelmed`
- Intensity: `3.0`
- Confidence: `0.432`

**Why the model failed:**
- Low reflection quality (vague) - unclear emotional expression
- Low model confidence (0.43) - ambiguous input pattern

---

### Case 297

**Journal Text:**  
> "After a few minutes things felt ordinary but it didn't last long."


**Ground Truth:**
- Emotional State: `neutral`
- Intensity: `5`

**Predictions:**
- Emotional State: `neutral`
- Intensity: `3.0`
- Confidence: `0.526`

**Why the model failed:**
- Conflicting signals: high stress + high energy

---

### Case 1012

**Journal Text:**  
> "ended up locked in for a bit. ocean audio was nice. not sure why but it shifted."


**Ground Truth:**
- Emotional State: `focused`
- Intensity: `1`

**Predictions:**
- Emotional State: `focused`
- Intensity: `3.0`
- Confidence: `0.547`

**Why the model failed:**
- Ambiguous language - user expressing uncertainty
- Low reflection quality (vague) - unclear emotional expression

---

### Case 768

**Journal Text:**  
> "not much change"


**Ground Truth:**
- Emotional State: `restless`
- Intensity: `1`

**Predictions:**
- Emotional State: `restless`
- Intensity: `3.0`
- Confidence: `0.589`

**Why the model failed:**
- Very short text - insufficient information for model
- Low reflection quality (conflicted) - unclear emotional expression

---

### Case 834

**Journal Text:**  
> "ended up pretty even, but i couldn't tell if it was helping at first."


**Ground Truth:**
- Emotional State: `neutral`
- Intensity: `5`

**Predictions:**
- Emotional State: `overwhelmed`
- Intensity: `3.0`
- Confidence: `0.263`

**Why the model failed:**
- Low reflection quality (conflicted) - unclear emotional expression
- Low model confidence (0.26) - ambiguous input pattern

---

### Case 623

**Journal Text:**  
> "During teh session could focus for a while. Later it changed still anxious a bit."


**Ground Truth:**
- Emotional State: `overwhelmed`
- Intensity: `4`

**Predictions:**
- Emotional State: `neutral`
- Intensity: `2.0`
- Confidence: `0.286`

**Why the model failed:**
- Low model confidence (0.29) - ambiguous input pattern

---

### Case 1074

**Journal Text:**  
> "a little lighter"


**Ground Truth:**
- Emotional State: `calm`
- Intensity: `5`

**Predictions:**
- Emotional State: `overwhelmed`
- Intensity: `3.0`
- Confidence: `0.321`

**Why the model failed:**
- Very short text - insufficient information for model
- Low reflection quality (vague) - unclear emotional expression
- Low model confidence (0.32) - ambiguous input pattern

---

### Case 884

**Journal Text:**  
> "tired but okay ..."


**Ground Truth:**
- Emotional State: `mixed`
- Intensity: `1`

**Predictions:**
- Emotional State: `overwhelmed`
- Intensity: `3.0`
- Confidence: `0.349`

**Why the model failed:**
- Very short text - insufficient information for model
- Low reflection quality (vague) - unclear emotional expression
- Conflicting signals: high stress + high energy
- Low model confidence (0.35) - ambiguous input pattern

---

### Case 524

**Journal Text:**  
> "felt heavy"


**Ground Truth:**
- Emotional State: `calm`
- Intensity: `5`

**Predictions:**
- Emotional State: `overwhelmed`
- Intensity: `3.0`
- Confidence: `0.482`

**Why the model failed:**
- Very short text - insufficient information for model
- Low reflection quality (vague) - unclear emotional expression
- Conflicting label: labeled 'calm' despite high stress (possible labeling noise)
- Low model confidence (0.48) - ambiguous input pattern

---


## Summary of Common Failure Patterns

### Most Common Issues:

8. Low reflection quality (vague) - unclear emotional expression
5. Very short text - insufficient information for model
5. Low reflection quality (conflicted) - unclear emotional expression
4. Low model confidence (0.29) - ambiguous input pattern
4. Conflicting signals: high stress + high energy
2. Ambiguous language - user expressing uncertainty
2. Conflicting label: labeled 'calm' despite high stress (possible labeling noise)
1. Low model confidence (0.28) - ambiguous input pattern


## Recommendations for Improvement


### Data Quality
- **Collect more detailed journal entries**: Many failures occur with very short text
- **Improve label quality**: Some cases show conflicting labels (e.g., 'calm' with stress_level=5)
- **Add more contextual features**: Previous session outcomes, recent life events
- **Request clarification prompts**: When reflection_quality is 'vague', ask follow-up questions


### Model Improvements
- **Use ensemble methods**: Combine multiple models for more robust predictions
- **Add uncertainty-aware training**: Weight samples by reflection quality
- **Use contextual embeddings**: Fine-tune a small BERT model on mental health text
- **Add temporal features**: Track mood trends over multiple sessions


### System Improvements
- **Implement active learning**: Flag uncertain cases for human review
- **Add explanation interface**: Show which text phrases influenced predictions
- **Create feedback loop**: Allow users to correct predictions to improve model
- **Add anomaly detection**: Flag unusual input patterns for manual review