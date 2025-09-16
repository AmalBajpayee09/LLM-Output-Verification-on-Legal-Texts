# Create the main LLM verification system
class LLMOutputVerifier:
    def __init__(self):
        self.normalization_rules = {
            # Date format normalization patterns
            'date_patterns': [
                (r'(\d{1,2})-(\d{1,2})-(\d{2,4})', r'\1/\2/\3'),  # DD-MM-YYYY to DD/MM/YYYY
                (r'(\d{1,2})\.(\d{1,2})\.(\d{2,4})', r'\1/\2/\3'),  # DD.MM.YYYY to DD/MM/YYYY
                (r'(\d{1,2})/(\d{1,2})/(\d{2})$', r'\1/\2/20\3'),  # DD/MM/YY to DD/MM/20YY
            ],
            
            # Legal abbreviation expansions
            'legal_abbrev': {
                'Sec': 'Section', 'sec': 'Section', 'SEC': 'Section',
                'Art': 'Article', 'art': 'Article', 'ART': 'Article',
                'IPC': 'IPC', 'CPC': 'CPC', 'CrPC': 'CrPC',
                'NI Act': 'Negotiable Instruments Act',
                'DV Act': 'Domestic Violence Act',
                'RTI Act': 'Right to Information Act',
                'RTI': 'Right to Information Act',
                'Pet.': 'Petitioner', 'Resp.': 'Respondent',
                'Corp': 'Corporation', 'Ltd': 'Limited', 'Pvt': 'Private',
                'Govt': 'Government', 'Assoc': 'Associates',
                'v.': 'vs', 'v': 'vs', '&': 'and'
            }
        }
    
    def normalize_date(self, date_str):
        """Normalize date to DD/MM/YYYY format"""
        if pd.isna(date_str) or not date_str:
            return date_str
            
        date_str = str(date_str).strip()
        
        # Apply date normalization patterns
        for pattern, replacement in self.normalization_rules['date_patterns']:
            date_str = re.sub(pattern, replacement, date_str)
        
        # Ensure two-digit day/month format
        try:
            parts = date_str.split('/')
            if len(parts) == 3:
                day, month, year = parts[0], parts[1], parts[2]
                # Pad day and month with zeros if needed
                day = day.zfill(2)
                month = month.zfill(2)
                # Ensure 4-digit year
                if len(year) == 2:
                    year = '20' + year
                return f"{day}/{month}/{year}"
        except:
            pass
            
        return date_str
    
    def normalize_text(self, text):
        """Apply general text normalization"""
        if pd.isna(text) or not text:
            return text
            
        text = str(text)
        
        # Strip extra spaces
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Apply legal abbreviation expansions
        for abbrev, expansion in self.normalization_rules['legal_abbrev'].items():
            text = re.sub(r'\b' + re.escape(abbrev) + r'\b', expansion, text, flags=re.IGNORECASE)
        
        return text
    
    def normalize_parties(self, parties_str):
        """Normalize party names by case-insensitive matching and punctuation handling"""
        if pd.isna(parties_str) or not parties_str:
            return parties_str
            
        parties_str = str(parties_str)
        # Remove extra "vs" that might appear
        parties_str = re.sub(r'\s+vs\s+', ', ', parties_str, flags=re.IGNORECASE)
        # Normalize spacing around commas
        parties_str = re.sub(r'\s*,\s*', ', ', parties_str)
        # Apply general text normalization
        parties_str = self.normalize_text(parties_str)
        
        return parties_str
    
    def calculate_field_similarity(self, ground_truth, llm_output, field_name):
        """Calculate similarity between ground truth and LLM output for a specific field"""
        similarities = []
        
        for idx in range(len(ground_truth)):
            gt_value = str(ground_truth.iloc[idx][field_name]) if not pd.isna(ground_truth.iloc[idx][field_name]) else ""
            llm_value = str(llm_output.iloc[idx][field_name]) if not pd.isna(llm_output.iloc[idx][field_name]) else ""
            
            # Apply normalization based on field type
            if field_name == 'Date':
                gt_value = self.normalize_date(gt_value)
                llm_value = self.normalize_date(llm_value)
            elif field_name == 'Parties':
                gt_value = self.normalize_parties(gt_value)
                llm_value = self.normalize_parties(llm_value)
            else:
                gt_value = self.normalize_text(gt_value)
                llm_value = self.normalize_text(llm_value)
            
            # Calculate similarity using sequence matcher
            similarity = SequenceMatcher(None, gt_value.lower(), llm_value.lower()).ratio()
            similarities.append(similarity)
        
        return similarities
    
    def calculate_metrics(self, similarities, threshold=0.8):
        """Calculate precision, recall, and F1 score based on similarities"""
        # Convert similarities to binary predictions
        predictions = [1 if sim >= threshold else 0 for sim in similarities]
        ground_truth_binary = [1] * len(similarities)  # All ground truth are correct
        
        # Calculate metrics
        precision, recall, f1, _ = precision_recall_fscore_support(
            ground_truth_binary, predictions, average='binary', zero_division=0
        )
        accuracy = accuracy_score(ground_truth_binary, predictions)
        
        return {
            'precision': precision,
            'recall': recall, 
            'f1_score': f1,
            'accuracy': accuracy
        }
    
    def generate_verification_report(self, ground_truth_df, llm_output_df, threshold=0.8):
        """Generate comprehensive verification report"""
        fields = ['Case_Title', 'Date', 'Parties', 'Sections_Cited']
        verification_results = []
        field_metrics = {}
        
        # Calculate similarities for each field
        all_similarities = {}
        for field in fields:
            similarities = self.calculate_field_similarity(ground_truth_df, llm_output_df, field)
            all_similarities[field] = similarities
            field_metrics[field] = self.calculate_metrics(similarities, threshold)
        
        # Create verification report
        for idx in range(len(ground_truth_df)):
            case_result = {
                'Case_ID': ground_truth_df.iloc[idx]['Case_ID'],
                'Case_Title_Correct': 'Correct' if all_similarities['Case_Title'][idx] >= threshold else 'Incorrect',
                'Case_Title_Similarity': round(all_similarities['Case_Title'][idx], 3),
                'Date_Correct': 'Correct' if all_similarities['Date'][idx] >= threshold else 'Incorrect', 
                'Date_Similarity': round(all_similarities['Date'][idx], 3),
                'Parties_Correct': 'Correct' if all_similarities['Parties'][idx] >= threshold else 'Incorrect',
                'Parties_Similarity': round(all_similarities['Parties'][idx], 3),
                'Sections_Correct': 'Correct' if all_similarities['Sections_Cited'][idx] >= threshold else 'Incorrect',
                'Sections_Similarity': round(all_similarities['Sections_Cited'][idx], 3)
            }
            verification_results.append(case_result)
        
        return pd.DataFrame(verification_results), field_metrics
    
    def count_errors(self, verification_df):
        """Count specific types of errors"""
        error_counts = {
            'missing_sections': len(verification_df[verification_df['Sections_Correct'] == 'Incorrect']),
            'wrong_parties': len(verification_df[verification_df['Parties_Correct'] == 'Incorrect']),
            'date_mismatch': len(verification_df[verification_df['Date_Correct'] == 'Incorrect']),
            'title_mismatch': len(verification_df[verification_df['Case_Title_Correct'] == 'Incorrect'])
        }
        return error_counts

# Initialize the verifier
verifier = LLMOutputVerifier()

# Load the data
ground_truth_df = pd.read_csv('ground_truth.csv')
llm_output_df = pd.read_csv('llm_output.csv')

print("Original Data Sample:")
print("Ground Truth:")
print(ground_truth_df.iloc[0])
print("\nLLM Output:")  
print(llm_output_df.iloc[0])
print("\n" + "="*60)

# Test normalization functions
print("Testing Normalization Functions:")
print("\nDate Normalization:")
test_dates = ['15-03-2023', '22/07/23', '8/11/2023', '30.01.2024']
for date in test_dates:
    normalized = verifier.normalize_date(date)
    print(f"  {date} -> {normalized}")

print("\nText Normalization:")
test_texts = ['Sec 302 IPC', 'Art 21 Constitution', 'RTI Act 2005']
for text in test_texts:
    normalized = verifier.normalize_text(text)
    print(f"  {text} -> {normalized}")

print("\nParty Normalization:")
test_parties = ['Raja Ram (Pet.) vs State (Resp.)', 'ABC Corp vs DEF Ltd']
for party in test_parties:
    normalized = verifier.normalize_parties(party)
    print(f"  {party} -> {normalized}")