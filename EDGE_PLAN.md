# Edge Deployment Plan

## Executive Summary

This document outlines the strategy for deploying the ArvyaX ML system on mobile and edge devices, where computational resources are limited and latency requirements are strict.

**Key Goals:**
- ✅ Run inference on-device (no cloud dependency)
- ✅ Keep model size under 10MB
- ✅ Achieve inference latency < 200ms
- ✅ Maintain reasonable accuracy (acceptable degradation: 5-8%)

---

## Current System Profile

### Model Characteristics

| Component | Technology | Size | Inference Time |
|-----------|-----------|------|----------------|
| State Classifier | XGBoost (200 trees) | ~15MB | ~50ms |
| Intensity Predictor | XGBoost (200 trees) | ~15MB | ~50ms |
| TF-IDF Vectorizer | Sparse matrix | ~2MB | ~10ms |
| Preprocessor | Encoders + Scaler | <1MB | ~5ms |
| **Total** | | **~33MB** | **~115ms** |

### Deployment Targets

1. **iOS/Android mobile apps**
2. **Wearables** (smartwatches with limited compute)
3. **Offline-first web apps** (service workers)

---

## Optimization Strategy

### 1. Model Compression

#### Option A: Reduce Tree Count (Recommended)
**Current:** 200 trees per model
**Optimized:** 50-75 trees per model

**Implementation:**
```python
# Lite model configuration
state_classifier_lite = XGBClassifier(
    n_estimators=50,        # Reduced from 200
    max_depth=6,            # Reduced from 8
    learning_rate=0.15,     # Increased to compensate
    subsample=0.8,
    random_state=42
)
```

**Expected Results:**
- Size: ~15MB → **~4MB** (73% reduction)
- Latency: ~50ms → **~15ms** (70% faster)
- Accuracy drop: ~2-3%

#### Option B: Knowledge Distillation
Train a smaller "student" model to mimic the larger "teacher" model.

**Implementation:**
1. Use full XGBoost as teacher
2. Generate soft predictions on unlabeled data
3. Train lightweight Random Forest (30 trees) on soft labels

**Expected Results:**
- Size: ~15MB → **~3MB** (80% reduction)
- Latency: ~50ms → **~12ms** (76% faster)
- Accuracy drop: ~4-6%

#### Option C: Model Quantization
Convert float32 weights to int8 representation.

**Tools:**
- ONNX Runtime with quantization
- TensorFlow Lite (if using neural networks)

**Expected Results:**
- Size: ~15MB → **~4MB** (4x reduction)
- Latency: ~50ms → **~20ms** (2.5x faster)
- Accuracy drop: ~1-2%

---

### 2. Feature Optimization

#### Reduce TF-IDF Features
**Current:** 200 TF-IDF features
**Optimized:** 50-100 features

**Approach:**
- Use feature importance analysis
- Keep only top-K most discriminative features
- Retrain model on reduced feature set

**Expected Results:**
- Size: ~2MB → **~0.5MB** (75% reduction)
- Latency: ~10ms → **~5ms** (50% faster)
- Accuracy drop: ~1-2%

#### Simplified Text Processing
**Current:** Full TF-IDF with stopword removal
**Optimized:** Count-based features + keyword matching

**Implementation:**
```python
# Lightweight feature extraction
key_positive_words = ['calm', 'peaceful', 'clear', 'focused', 'grounded']
key_negative_words = ['overwhelmed', 'racing', 'flooded', 'exhausted', 'restless']

features = {
    'positive_count': count_words(text, key_positive_words),
    'negative_count': count_words(text, key_negative_words),
    'text_length': len(text),
    # ... + metadata features
}
```

**Expected Results:**
- Size: ~2MB → **~0.1MB** (95% reduction)
- Latency: ~10ms → **~2ms** (80% faster)
- Accuracy drop: ~8-12%

---

### 3. Platform-Specific Deployment

#### iOS Deployment

**Technology:** Core ML

**Steps:**
1. Export XGBoost to ONNX format
2. Convert ONNX to Core ML using `coremltools`
3. Bundle model with iOS app

**Code Example:**
```python
import coremltools as ct
from coremltools.converters import onnx as onnx_converter

# Convert XGBoost → ONNX → CoreML
onnx_model = convert_xgboost_to_onnx(xgb_model)
coreml_model = onnx_converter.convert(onnx_model)
coreml_model.save('EmotionalStateModel.mlmodel')
```

**Model Size:** ~5-8MB (with optimization)
**Latency:** ~20-30ms on iPhone 12+

---

#### Android Deployment

**Technology:** TensorFlow Lite

**Steps:**
1. Convert XGBoost to ONNX
2. Convert ONNX to TensorFlow
3. Convert TensorFlow to TFLite with quantization

**Code Example:**
```python
import tf2onnx
import tensorflow as tf

# XGBoost → ONNX → TensorFlow → TFLite
onnx_model = convert_xgboost_to_onnx(xgb_model)
tf_model = convert_onnx_to_tf(onnx_model)

converter = tf.lite.TFLiteConverter.from_keras_model(tf_model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()
```

**Model Size:** ~4-6MB (quantized)
**Latency:** ~25-40ms on mid-range Android devices

---

#### Web/PWA Deployment

**Technology:** ONNX Runtime for Web

**Steps:**
1. Export models to ONNX
2. Load in browser using onnxruntime-web
3. Run inference in Web Worker (non-blocking)

**Code Example:**
```javascript
import * as ort from 'onnxruntime-web';

// Load model
const session = await ort.InferenceSession.create('state_model.onnx');

// Run inference
const input = new ort.Tensor('float32', features, [1, 217]);
const results = await session.run({ input: input });
```

**Model Size:** ~5-8MB (ONNX format)
**Latency:** ~30-50ms in modern browsers

---

### 4. Recommended Deployment Configuration

#### **Tier 1: High-End Devices** (iPhone 13+, Pixel 6+, Modern Laptops)
- **Model:** Full XGBoost (200 trees)
- **Features:** 200 TF-IDF + all metadata
- **Size:** ~33MB
- **Latency:** ~100ms
- **Accuracy:** Best (baseline)

#### **Tier 2: Mid-Range Devices** (Recommended for most users)
- **Model:** Compressed XGBoost (75 trees)
- **Features:** 100 TF-IDF + all metadata
- **Size:** ~8MB
- **Latency:** ~40ms
- **Accuracy:** -2-3% from baseline

#### **Tier 3: Low-End Devices / Wearables**
- **Model:** Distilled Random Forest (30 trees)
- **Features:** 50 TF-IDF + core metadata (10 features)
- **Size:** ~2MB
- **Latency:** ~20ms
- **Accuracy:** -5-8% from baseline

---

## Implementation Roadmap

### Phase 1: Model Optimization (Week 1-2)
- [ ] Implement tree pruning (50-75 trees)
- [ ] Reduce TF-IDF features to 100
- [ ] Benchmark accuracy vs latency tradeoffs
- [ ] Export to ONNX format

### Phase 2: Mobile Integration (Week 3-4)
- [ ] Convert to Core ML (iOS)
- [ ] Convert to TFLite (Android)
- [ ] Build preprocessing pipeline in Swift/Kotlin
- [ ] Test on real devices (iPhone, Pixel)

### Phase 3: Edge Optimization (Week 5-6)
- [ ] Implement quantization (int8)
- [ ] Test on low-end devices
- [ ] A/B test accuracy degradation
- [ ] Optimize battery usage

### Phase 4: Production Deployment (Week 7-8)
- [ ] Implement model versioning
- [ ] Build device capability detection
- [ ] Create fallback strategies
- [ ] Monitor on-device performance

---

## Technical Considerations

### Memory Usage
- **Model loading:** ~35MB peak memory (current)
- **Inference:** ~10MB working memory
- **Optimization target:** <20MB peak memory

**Techniques:**
- Lazy loading (load models only when needed)
- Model caching (keep in memory between sessions)
- Memory-mapped files for large models

### Battery Impact
- **Current estimate:** ~0.1% battery per inference
- **Optimization target:** <0.05% per inference

**Techniques:**
- Batch predictions when possible
- Run inference on demand, not continuously
- Use device GPU if available (Core ML/TFLite delegates)

### Offline Capability
- **All models run locally** (no API calls)
- **Preprocessing is deterministic** (no external lookups)
- **Decision engine is rule-based** (instant execution)

✅ System is fully offline-capable

---

## Accuracy vs Speed Tradeoffs

| Configuration | Size | Latency | Accuracy | Use Case |
|--------------|------|---------|----------|----------|
| Full Model | 33MB | ~115ms | 100% | Development/Testing |
| Optimized | 8MB | ~40ms | ~97% | **Production (Recommended)** |
| Lite | 2MB | ~20ms | ~93% | Low-end devices |
| Ultra-Lite | 1MB | ~10ms | ~88% | Wearables |

**Recommendation:** Deploy **Optimized** configuration for production.
- Balances accuracy and performance
- Works on most modern devices
- Acceptable latency for user experience

---

## Testing Strategy

### Performance Benchmarks
1. **Latency test:** Measure end-to-end inference time on target devices
2. **Memory test:** Profile peak memory usage during inference
3. **Accuracy test:** Validate predictions on hold-out set
4. **Battery test:** Measure power consumption over 100 inferences

### Device Testing Matrix

| Device | OS | Model Config | Expected Latency |
|--------|-----|--------------|------------------|
| iPhone 14 | iOS 17 | Optimized | ~25ms |
| iPhone 11 | iOS 16 | Optimized | ~40ms |
| Pixel 8 | Android 14 | Optimized | ~30ms |
| Samsung A52 | Android 13 | Lite | ~50ms |
| Apple Watch | watchOS | Ultra-Lite | ~80ms |

---

## Alternative: Hybrid Cloud-Edge Approach

If strict edge constraints cannot be met:

### Hybrid Strategy
- **On-device:** Fast, lightweight model for initial predictions
- **Cloud fallback:** More accurate model for uncertain cases

**Benefits:**
- Best user experience (instant feedback)
- Improved accuracy (cloud model for hard cases)
- Privacy-preserving (most predictions stay on-device)

**When to use cloud:**
- `uncertain_flag == 1` (low confidence)
- Text length > 500 chars (rare, complex entries)
- User requests explanation

---

## Privacy & Security

### Data Privacy
- ✅ All data stays on device
- ✅ No journal text sent to servers
- ✅ Models trained on aggregated, anonymized data

### Model Security
- Encrypt model files at rest
- Use code signing for model updates
- Implement model versioning for rollback

---

## Deployment Checklist

- [ ] Convert models to target format (Core ML, TFLite, ONNX)
- [ ] Optimize model size (quantization, pruning)
- [ ] Test on representative devices
- [ ] Measure latency and battery impact
- [ ] Implement error handling and fallbacks
- [ ] Add model versioning
- [ ] Create monitoring and analytics
- [ ] Document inference API
- [ ] Write integration tests
- [ ] Prepare rollout plan

---

## Conclusion

The ArvyaX ML system can be successfully deployed to edge devices with:
- **Optimized XGBoost models** (75 trees, 100 TF-IDF features)
- **Size:** ~8MB
- **Latency:** ~40ms
- **Accuracy:** ~97% of full model

This configuration provides an excellent balance of performance, accuracy, and user experience.

**Next Steps:**
1. Implement model compression pipeline
2. Benchmark on target devices
3. Build platform-specific inference wrappers
4. Deploy and monitor in production

---

**Prepared by:** ArvyaX ML Team
**Date:** 2026-03-19
**Version:** 1.0
