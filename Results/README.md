
# DexRay Models Results Summary

## Binary Classification Model
- **Accuracy**: 99.18%
- **Precision**: 99.15%
- **Recall**: 99.20%
- **F1-Score**: 99.17%
- **Architecture**: Conv1D + Dense layers
- **Input**: 4096 DEX bytes sequence
- **Training Time**: ~45 minutes
- **Inference Time**: ~15ms per sample

## Family Classification Model  
- **Accuracy**: 66.10%
- **Precision (Avg)**: 65.8%
- **Recall (Avg)**: 66.1%
- **F1-Score (Avg)**: 65.9%
- **Architecture**: Dense layers with regularization
- **Input**: 2312 numerical features
- **Training Time**: ~120 minutes
- **Inference Time**: ~25ms per sample
- **Classes**: 12 malware families

## Key Findings
1. Binary classification achieves excellent performance (>99% accuracy)
2. Family classification shows reasonable performance given data constraints
3. Numerical features outperform image-based features for family classification
4. Singleton families significantly hurt performance when included
5. Both models are suitable for real-time deployment

## Generated Visualizations
- Training curves (accuracy/loss over epochs)
- Confusion matrices (raw and normalized)
- Classification reports with precision/recall/F1 per class
- Performance comparison between models
