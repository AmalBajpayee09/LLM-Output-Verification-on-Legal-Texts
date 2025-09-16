import plotly.graph_objects as go
import pandas as pd

# Create the data
data = [
    {"Field": "Case_Title", "Precision": 1.000, "Recall": 0.800, "F1_Score": 0.889, "Accuracy": 0.800},
    {"Field": "Date", "Precision": 1.000, "Recall": 1.000, "F1_Score": 1.000, "Accuracy": 1.000},
    {"Field": "Parties", "Precision": 1.000, "Recall": 1.000, "F1_Score": 1.000, "Accuracy": 1.000},
    {"Field": "Sections_Cited", "Precision": 1.000, "Recall": 0.800, "F1_Score": 0.889, "Accuracy": 0.800}
]

df = pd.DataFrame(data)

# Define colors using the specified brand colors
colors = ['#1FB8CD', '#DB4545', '#2E8B57', '#5D878F']

# Create the figure
fig = go.Figure()

# Add bars for each metric
fig.add_trace(go.Bar(
    name='Precision',
    x=df['Field'],
    y=df['Precision'],
    marker_color=colors[0],
    text=[f'{val:.3f}' for val in df['Precision']],
    textposition='outside'
))

fig.add_trace(go.Bar(
    name='Recall',
    x=df['Field'],
    y=df['Recall'],
    marker_color=colors[1],
    text=[f'{val:.3f}' for val in df['Recall']],
    textposition='outside'
))

fig.add_trace(go.Bar(
    name='F1-Score',
    x=df['Field'],
    y=df['F1_Score'],
    marker_color=colors[2],
    text=[f'{val:.3f}' for val in df['F1_Score']],
    textposition='outside'
))

fig.add_trace(go.Bar(
    name='Accuracy',
    x=df['Field'],
    y=df['Accuracy'],
    marker_color=colors[3],
    text=[f'{val:.3f}' for val in df['Accuracy']],
    textposition='outside'
))

# Update layout
fig.update_layout(
    title='LLM Legal Text Verification - Performance Metrics',
    xaxis_title='Field',
    yaxis_title='Score',
    barmode='group',
    legend=dict(orientation='h', yanchor='bottom', y=1.05, xanchor='center', x=0.5)
)

# Update y-axis to show values with 3 decimal places
fig.update_yaxes(tickformat='.3f', range=[0, 1.1])

# Update traces to not clip on axis
fig.update_traces(cliponaxis=False)

# Save the chart as both PNG and SVG
fig.write_image("chart.png")
fig.write_image("chart.svg", format="svg")

fig.show()