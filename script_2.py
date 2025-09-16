# Generate the full verification report
verification_df, field_metrics = verifier.generate_verification_report(ground_truth_df, llm_output_df, threshold=0.8)

print("Verification Report:")
print(verification_df)

print("\n" + "="*60)
print("Field-wise Metrics:")
for field, metrics in field_metrics.items():
    print(f"\n{field}:")
    print(f"  Precision: {metrics['precision']:.3f}")
    print(f"  Recall: {metrics['recall']:.3f}")
    print(f"  F1-Score: {metrics['f1_score']:.3f}")
    print(f"  Accuracy: {metrics['accuracy']:.3f}")

# Count errors
error_counts = verifier.count_errors(verification_df)
print("\n" + "="*60)
print("Error Counts:")
for error_type, count in error_counts.items():
    print(f"  {error_type.replace('_', ' ').title()}: {count}")

# Create summary metrics table
summary_data = []
for field, metrics in field_metrics.items():
    summary_data.append({
        'Field': field,
        'Precision': round(metrics['precision'], 3),
        'Recall': round(metrics['recall'], 3),
        'F1_Score': round(metrics['f1_score'], 3),
        'Accuracy': round(metrics['accuracy'], 3)
    })

summary_df = pd.DataFrame(summary_data)
print("\nSummary Metrics Table:")
print(summary_df)

# Save results
verification_df.to_csv('verification_report.csv', index=False)
summary_df.to_csv('summary_metrics.csv', index=False)

print(f"\nFiles saved:")
print("- verification_report.csv")
print("- summary_metrics.csv")