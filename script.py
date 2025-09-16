import pandas as pd
import numpy as np
import re
import os
from datetime import datetime
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from difflib import SequenceMatcher
import warnings
warnings.filterwarnings('ignore')

# Create project directory structure
project_structure = {
    'project_root': 'llm_legal_verification',
    'subdirs': ['data', 'src', 'outputs', 'notebooks'],
    'files': []
}

# Let's first create sample data to demonstrate the project
print("Creating sample data for demonstration...")

# Sample ground truth data
ground_truth_data = {
    'Case_ID': ['CASE_001', 'CASE_002', 'CASE_003', 'CASE_004', 'CASE_005'],
    'Case_Title': [
        'Raja Ram vs State of Maharashtra',
        'Petitioner X vs Union of India', 
        'ABC Corporation vs DEF Limited',
        'John Doe vs State Government',
        'Smith and Associates vs Regional Authority'
    ],
    'Date': ['15/03/2023', '22/07/2023', '08/11/2023', '30/01/2024', '12/05/2024'],
    'Parties': [
        'Raja Ram (Petitioner), State of Maharashtra (Respondent)',
        'Petitioner X (Appellant), Union of India (Respondent)',
        'ABC Corporation (Plaintiff), DEF Limited (Defendant)', 
        'John Doe (Petitioner), State Government (Respondent)',
        'Smith and Associates (Appellant), Regional Authority (Respondent)'
    ],
    'Sections_Cited': [
        'Section 302 IPC, Article 21 Constitution',
        'Article 14, Article 19(1)(a) Constitution',
        'Section 138 NI Act, Section 420 IPC',
        'Section 498A IPC, Protection of Women from DV Act 2005',
        'Right to Information Act 2005, Article 19(1)(a)'
    ]
}

# Sample LLM output with intentional errors
llm_output_data = {
    'Case_ID': ['CASE_001', 'CASE_002', 'CASE_003', 'CASE_004', 'CASE_005'],
    'Case_Title': [
        'Raja Ram v. State of Maharashtra',  # Minor format difference
        'X vs Union of India',  # Missing "Petitioner"
        'ABC Corp vs DEF Ltd',  # Abbreviated
        'John Doe v State Govt',  # Abbreviated
        'Smith & Associates vs Regional Authority'  # & instead of "and"
    ],
    'Date': ['15-03-2023', '22/07/23', '8/11/2023', '30/1/2024', '12-05-24'],  # Various formats
    'Parties': [
        'Raja Ram (Petitioner) vs State of Maharashtra (Respondent)',  # Extra "vs"
        'X (Appellant), Union of India (Respondent)',  # Missing "Petitioner"
        'ABC Corporation (Plaintiff) DEF Limited (Defendant)',  # Missing comma
        'John Doe (Pet.), State Government (Resp.)',  # Abbreviated
        'Smith and Associates (Appellant) Regional Authority (Respondent)'  # Missing comma
    ],
    'Sections_Cited': [
        'Sec 302 IPC, Art 21 Constitution',  # Abbreviated
        'Article 14, Art 19(1)(a)',  # Missing "Constitution", abbreviated
        'Sec 138 Negotiable Instruments Act, Sec 420 IPC',  # Full form mixed with abbreviated
        'Section 498A IPC, DV Act 2005',  # Abbreviated act name
        'RTI Act 2005, Article 19(1)(a) Constitution'  # Abbreviated RTI
    ]
}

# Create DataFrames
ground_truth_df = pd.DataFrame(ground_truth_data)
llm_output_df = pd.DataFrame(llm_output_data)

# Save to CSV files
ground_truth_df.to_csv('ground_truth.csv', index=False)
llm_output_df.to_csv('llm_output.csv', index=False)

print("Sample data created:")
print("\nGround Truth Data:")
print(ground_truth_df.head())
print("\nLLM Output Data:")
print(llm_output_df.head())