# LLM Output Verification on Legal Texts

A comprehensive Python project for verifying and evaluating Large Language Model (LLM) outputs on legal document field extraction tasks.

## Overview

This project provides a robust framework for comparing LLM-generated extracted fields from court judgments with ground truth data, calculating accuracy metrics, and implementing rule-based corrections for common text normalization issues in legal documents.

## Features

- **Field-wise Accuracy Evaluation**: Compare LLM outputs with ground truth for Case Title, Date, Parties, and Sections Cited
- **Advanced Text Normalization**: Rule-based corrections for dates, legal abbreviations, and party names
- **Comprehensive Metrics**: Calculate Precision, Recall, F1-score, and Accuracy for each field
- **Error Analysis**: Detailed error counting and categorization
- **Interactive Jupyter Notebook**: Easy-to-use demonstration interface
- **Automated Reporting**: Generate verification reports and summary tables

## Project Structure

```
llm_legal_verification/
├── README.md                          # This file
├── ground_truth.csv                   # Sample ground truth data
├── llm_output.csv                     # Sample LLM output data
├── verification_report.csv            # Generated verification results
├── summary_metrics.csv                # Generated accuracy metrics summary
├── legal_text_verification_demo.ipynb # Jupyter notebook demo
└── src/
    └── llm_verifier.py                # Main verification system
```

## Installation

1. Clone or download the project files
2. Install required dependencies:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

3. Run the Jupyter notebook:

```bash
jupyter notebook legal_text_verification_demo.ipynb
```

## Input Data Format

### Ground Truth CSV
Required columns:
- `Case_ID`: Unique identifier for each case
- `Case_Title`: Full case title (e.g., "Raja Ram vs State of Maharashtra")
- `Date`: Date in DD/MM/YYYY format
- `Parties`: Comma-separated parties with roles (e.g., "Raja Ram (Petitioner), State (Respondent)")
- `Sections_Cited`: Legal sections and articles cited

### LLM Output CSV
Same structure as ground truth, containing LLM-generated extractions (potentially with errors)

## Methodology

### 1. Text Normalization Pipeline

#### Date Normalization
- Converts various date formats (DD-MM-YYYY, DD.MM.YYYY, DD/MM/YY) to standard DD/MM/YYYY
- Handles two-digit years by assuming 20XX century
- Zero-pads single-digit days and months

#### Legal Text Normalization
- Expands common legal abbreviations:
  - `Sec` → `Section`
  - `Art` → `Article`
  - `RTI Act` → `Right to Information Act`
  - `Pet.` → `Petitioner`
  - `Resp.` → `Respondent`
  - And many more...

#### Party Name Normalization
- Removes redundant "vs" occurrences
- Standardizes comma placement
- Case-insensitive matching
- Expands abbreviations (Corp → Corporation, Ltd → Limited)

### 2. Similarity Calculation

Uses Python's `difflib.SequenceMatcher` to calculate similarity ratios between normalized ground truth and LLM outputs:
- **Similarity Score**: 0.0 (no match) to 1.0 (perfect match)
- **Threshold**: 0.8 (configurable) for binary classification

### 3. Metrics Calculation

For each field, calculates:
- **Precision**: True Positives / (True Positives + False Positives)
- **Recall**: True Positives / (True Positives + False Negatives)  
- **F1-Score**: 2 × (Precision × Recall) / (Precision + Recall)
- **Accuracy**: (True Positives + True Negatives) / Total Cases

## Usage Examples

### Basic Usage

```python
from llm_verifier import LLMOutputVerifier
import pandas as pd

# Initialize verifier
verifier = LLMOutputVerifier()

# Load data
ground_truth = pd.read_csv('ground_truth.csv')
llm_output = pd.read_csv('llm_output.csv')

# Generate verification report
verification_df, metrics = verifier.generate_verification_report(
    ground_truth, llm_output, threshold=0.8
)

# Display results
print("Verification Report:")
print(verification_df)
print("\\nField Metrics:")
for field, metric in metrics.items():
    print(f"{field}: F1={metric['f1_score']:.3f}")
```

### Custom Normalization

```python
# Test normalization functions
verifier = LLMOutputVerifier()

# Date normalization
print(verifier.normalize_date("15-03-2023"))  # Output: 15/03/2023
print(verifier.normalize_date("22/07/23"))    # Output: 22/07/2023

# Text normalization  
print(verifier.normalize_text("Sec 302 IPC")) # Output: Section 302 IPC
print(verifier.normalize_text("Art 21"))       # Output: Article 21
```

## Results and Performance

Based on the sample dataset evaluation:

### Field-wise Performance Metrics

| Field | Precision | Recall | F1-Score | Accuracy |
|-------|-----------|--------|----------|----------|
| Case_Title | 1.000 | 0.800 | 0.889 | 0.800 |
| Date | 1.000 | 1.000 | 1.000 | 1.000 |
| Parties | 1.000 | 1.000 | 1.000 | 1.000 |
| Sections_Cited | 1.000 | 0.800 | 0.889 | 0.800 |

### Error Analysis

- **Missing Sections**: 1 case
- **Wrong Parties**: 0 cases  
- **Date Mismatch**: 0 cases
- **Title Mismatch**: 1 case

### Key Findings

1. **Date Extraction**: Perfect performance after normalization (F1=1.000)
2. **Party Extraction**: Excellent performance with normalization handling abbreviations
3. **Section Citations**: Good performance (F1=0.889) with room for improvement in abbreviation handling
4. **Case Titles**: Good performance (F1=0.889) affected by minor formatting differences

## Normalization Impact

The rule-based normalization significantly improves matching accuracy:

**Without Normalization** (example):
- Ground Truth: "Section 302 IPC, Article 21 Constitution"
- LLM Output: "Sec 302 IPC, Art 21 Constitution"  
- Similarity: 0.779

**With Normalization**:
- Ground Truth: "Section 302 IPC, Article 21 Constitution"
- LLM Output: "Section 302 IPC, Article 21 Constitution"
- Similarity: 1.000

## Customization

### Adding New Normalization Rules

```python
# Extend abbreviation dictionary
verifier.normalization_rules['legal_abbrev']['CJI'] = 'Chief Justice of India'
verifier.normalization_rules['legal_abbrev']['PIL'] = 'Public Interest Litigation'

# Add new date pattern
verifier.normalization_rules['date_patterns'].append(
    (r'(\d{4})-(\d{2})-(\d{2})', r'\3/\2/\1')  # YYYY-MM-DD to DD/MM/YYYY
)
```

### Adjusting Similarity Threshold

```python
# More strict matching
strict_report, strict_metrics = verifier.generate_verification_report(
    ground_truth, llm_output, threshold=0.9
)

# More lenient matching  
lenient_report, lenient_metrics = verifier.generate_verification_report(
    ground_truth, llm_output, threshold=0.7
)
```

## Applications

This verification system can be applied to:

1. **LLM Evaluation**: Assess performance of different language models on legal text extraction
2. **Quality Assurance**: Automated checking of legal document processing pipelines
3. **Training Data Validation**: Verify quality of labeled datasets for legal NLP
4. **Compliance Monitoring**: Ensure accuracy standards in legal tech applications
5. **Research**: Comparative analysis of legal information extraction methods

## Limitations and Future Work

### Current Limitations

1. **Context Sensitivity**: Simple string matching may miss semantic equivalences
2. **Legal Complexity**: Complex legal relationships not fully captured
3. **Language Variants**: Currently optimized for English legal texts
4. **Abbreviation Coverage**: May not cover all domain-specific abbreviations

### Future Enhancements

1. **Semantic Similarity**: Integration with BERT-based legal embeddings
2. **Entity Recognition**: Advanced NER for legal entities and concepts  
3. **Multi-language Support**: Expansion to other legal systems and languages
4. **Machine Learning**: Adaptive threshold learning based on legal document types
5. **Visualization Dashboard**: Interactive web interface for result exploration

## Contributing

To contribute to this project:

1. Fork the repository
2. Create a feature branch
3. Add new normalization rules or metrics
4. Test with diverse legal documents
5. Submit a pull request with detailed documentation

## License

This project is released under the MIT License. Feel free to use, modify, and distribute for both commercial and non-commercial purposes.

## Citation

If you use this verification system in your research, please cite:

```
LLM Output Verification on Legal Texts (2024)
A comprehensive framework for evaluating language model performance 
on legal document field extraction tasks
```

## Contact

For questions, suggestions, or collaboration opportunities, please open an issue in the project repository.