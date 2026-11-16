import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Need to add streamlit and plotly to requirements.txt for deployment
# To launch, run: streamlit run web_interface.py

st.set_page_config(page_title="Model Performance Comparison", layout="wide")
st.title("Model Performance Comparison")
st.caption("Interactive comparison of Logistic Regression, Random Forest, XGBoost, and MLP across with and without uninformative features and random rotations.")

data = {
    'Model': ['Logistic Regression', 'Random Forest', 'XGBoost', 'MLP', 'Logistic Regression', 'Random Forest', 'XGBoost' , 'MLP', 'Logistic Regression', 'Random Forest', 'XGBoost', 'MLP'],
    'Experiment': ['RQ1 (Base)', 'RQ1 (Base)', 'RQ1 (Base)', 'RQ1 (Base)', 'RQ2 (Uninformative Features)', 'RQ2 (Uninformative Features)', 'RQ2 (Uninformative Features)', 'RQ2 (Uninformative Features)', 'RQ3 (Random Rotations)', 'RQ3 (Random Rotations)', 'RQ3 (Random Rotations)', 'RQ3 (Random Rotations)'],
    'ROC-AUC': [0.75, 0.88, 0.90, 0.82, 0.65, 0.68, 0.81, 0.85, 0.70, 0.80, 0.88, 0.75], #Temp values
    'PR-AUC': [0.40, 0.58, 0.62, 0.50, 0.30, 0.35, 0.48, 0.52, 0.35, 0.42, 0.48, 0.40], #Temp values
    'F1': [0.45, 0.60, 0.63, 0.52, 0.35, 0.38, 0.49, 0.55, 0.40, 0.47, 0.51, 0.45] #Temp values
}
df = pd.DataFrame(data)
metrics = ['ROC-AUC', 'PR-AUC', 'F1']
models = df['Model'].unique().tolist()
experiments = df['Experiment'].unique().tolist()

# Color mapping
model_colors = {'Logistic Regression': '#00B3DC', 'Random Forest': '#C48CFF', 'XGBoost': '#F16D4D','MLP': '#93BC2D',}

# Sidebar controls
st.sidebar.header("Controls")
exp_choice = st.sidebar.selectbox("Experiment", experiments, index=0)
view_mode = st.sidebar.radio("View", ["Grouped comparison", "Metric focus", "Heatmap", "Delta vs. baseline", "Best model per metric"],)

def style(fig, title=None):
    fig.update_layout(template="plotly_white", title=title, font=dict(size=14), margin=dict(l=20, r=20, t=60, b=20), legend_title_text="Model",)
    return fig

if view_mode == "Grouped comparison":
    st.subheader(f"All metrics -- {exp_choice}")
    sub = df[df['Experiment'] == exp_choice]
    long = sub.melt(id_vars=['Model', 'Experiment'], value_vars=metrics, var_name='Metric', value_name='Score')
    fig = px.bar(long, x='Metric', y='Score', color='Model', barmode='group', text_auto='.3f', color_discrete_map=model_colors,)
    fig.update_traces(textposition='outside')
    fig.update_yaxes(range=[0, 1.05], title="Score")
    st.plotly_chart(style(fig), use_container_width=True)

elif view_mode == "Metric focus":
    metric = st.sidebar.selectbox("Metric", metrics, index=0)
    st.subheader(f"{metric} -- {exp_choice} (ranked)")
    sub = df[df['Experiment'] == exp_choice].sort_values(metric, ascending=True)
    fig = px.bar(sub, x=metric, y='Model', orientation='h', text=sub[metric].round(3), color='Model', color_discrete_map=model_colors,)
    fig.update_traces(textposition='outside', showlegend=False)
    fig.update_xaxes(range=[0, 1.05])
    fig.update_layout(showlegend=False)
    st.plotly_chart(style(fig), use_container_width=True)
    best = sub.iloc[-1]
    st.caption(f"Best on {metric} for {exp_choice}: {best['Model']} ({best[metric]:.3f})")

elif view_mode == "Heatmap":
    st.subheader(f"Score heatmap -- {exp_choice}")
    sub = df[df['Experiment'] == exp_choice].set_index('Model')[metrics]
    fig = go.Figure(data=go.Heatmap(z=sub.values, x=metrics, y=sub.index, colorscale='Purples', zmin=0, zmax=1, text=sub.round(3).values,
        texttemplate="%{text}", textfont={"size": 16}, colorbar=dict(title="Score"),))
    fig.update_layout(template="plotly_white", height=400, font=dict(size=14), margin=dict(l=20, r=20, t=60, b=20))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Darkest cell in each column is best model for that metric.")

elif view_mode == "Delta vs. baseline":
    baseline = st.sidebar.selectbox("Baseline model", models, index=0)
    st.subheader(f"Improvement vs. {baseline} -- {exp_choice}")
    sub = df[df['Experiment'] == exp_choice].set_index('Model')[metrics]
    delta = (sub - sub.loc[baseline]).drop(index=baseline).reset_index()
    long = delta.melt(id_vars='Model', var_name='Metric', value_name='Delta')
    fig = px.bar(long, x='Metric', y='Delta', color='Model', barmode='group', text_auto='+.3f', color_discrete_map=model_colors,)
    fig.update_traces(textposition='outside')
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.update_yaxes(title=f"Δ vs. {baseline}")
    st.plotly_chart(style(fig), use_container_width=True)

# Overall best model per metric
if view_mode == "Best model per metric":
    st.subheader("Best model per metric across experiments")
    rows = []
    for metric in metrics:
        for exp in experiments:
            sub = df[df['Experiment'] == exp]
            best = sub.loc[sub[metric].idxmax()]
            rows.append({"Experiment": exp, "Metric": metric, "Best Model": best['Model'], "Score": round(best[metric], 3)})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)