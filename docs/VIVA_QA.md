# CivicLens Viva Preparation Q&A

1. **Why did you use `GroupShuffleSplit` instead of random splitting?**
   - Our EDA revealed **18,112 exact duplicate complaint texts** out of 40,000 records. Random splitting would leak identical texts between training and test sets, artificially inflating accuracy. Grouping by normalized text ensures zero text leakage.
2. **Why is `LinearSVC (Word+Char TF-IDF)` stronger than `TextCNN` and `BiLSTM` on this dataset?**
   - Municipal descriptors are short (avg 7.65 words) with high lexical signal and morphological/typo variations. Word+Character n-gram TF-IDF directly captures both exact keywords and subword stems, whereas from-scratch neural embeddings have limited domain tokens.
3. **Why not use attention weights alone as explanations?**
   - As established in XAI literature, attention weights reflect intermediate routing rather than causal feature importance. CivicLens uses exact linear feature contributions ($w_k x_k$), LIME, Integrated Gradients, and leave-one-out counterfactuals.
4. **How do you prevent false-positive duplicates for identical complaints in different wards?**
   - Module C explicitly computes location compatibility and applies a mismatch penalty when two distinct locations are detected, while treating missing locations as neutral ($0.5$) rather than a match.
5. **How does Temperature Scaling improve decision support?**
   - It calibrates predicted probabilities on validation logits without changing top-1 accuracy, lowering ECE from **0.0823** to **0.0113**, making confidence thresholds and selective human review reliable.
