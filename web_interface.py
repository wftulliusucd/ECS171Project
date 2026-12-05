import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Need to add streamlit and plotly to requirements.txt for deployment
# To launch, run: streamlit run web_interface.py

st.set_page_config(page_title="Model Performance Comparison", layout="wide")
st.title("Model Performance Comparison")
st.caption("Interactive comparison of Logistic Regression, Random Forest, XGBoost, and MLP across with and without uninformative features and random rotations.")

# Each row is one (Model, Variant) configuration
# Variant encodes RQ and transformation
# PageValues is a separate filter dimension
data = {
    'Model': ['Logistic Regression', 'Random Forest', 'XGBoost', 'MLP'] * 6,
    'Variant': (
        ['RQ1 — Baseline'] * 4 +
        ['RQ1 — Baseline'] * 4 +
        ['RQ2 — Add 10 Noise Features'] * 4 +
        ['RQ2 — Add 10 Noise Features'] * 4 +
        ['RQ2 — Remove 5 Features'] * 4 +
        ['RQ2 — Remove 10 Features'] * 4
    ),
    'PageValues': (
        ['With'] * 4 + ['Without'] * 4 +
        ['With'] * 4 + ['Without'] * 4 +
        ['With'] * 4 + ['With'] * 4
    ),
    'ROC-AUC': [
        # RQ1 With PageValues
        0.913826, 0.934470, 0.942117, 0.937154,
        # RQ1 Without PageValues
        0.758904, 0.793031, 0.794191, 0.763925,
        # RQ2 Add Noise 10, With PageValues
        0.914323, 0.935136, 0.941675, 0.930092,
        # RQ2 Add Noise 10, W/o PageValues
        0.758841, 0.786586, 0.783499, 0.742595,
        # RQ2 Remove 5 Features
        0.913409, 0.936665, 0.942944, 0.926202,
        # RQ2 Remove 10 Features
        0.909966, 0.940836, 0.940757, 0.937950,
    ],
    'PR-AUC': [
        # RQ1 With PageValues
        0.728651, 0.772610, 0.786747, 0.768859,
        # RQ1 Without PageValues
        0.353838, 0.388494, 0.388026, 0.358013,
        # RQ2 Add Noise 10, With PageValues
        0.726793, 0.759359, 0.781742, 0.755315,
        # RQ2 Add Noise 10, W/o PageValues
        0.357117, 0.363056, 0.378244, 0.353537,
        # RQ2 Remove 5 Features
        0.732566, 0.781469, 0.783335, 0.754556,
        # RQ2 Remove 10 Features
        0.732855, 0.783175, 0.776526, 0.762989,
    ],
    'F1': [
        # RQ1 With PageValues
        0.674863, 0.683212, 0.707865, 0.688742,
        # RQ1 Without PageValues
        0.112941, 0.434638, 0.035354, 0.151448,
        # RQ2 Add Noise 10, With PageValues
        0.676712, 0.712264, 0.703390, 0.673884,
        # RQ2 Add Noise 10, W/o PageValues
        0.117096, 0.417532, 0.063260, 0.005222,
        # RQ2 Remove 5 Features
        0.690314, 0.708571, 0.701262, 0.664688,
        # RQ2 Remove 10 Features
        0.691057, 0.694915, 0.696756, 0.702270,
    ],
}
df = pd.DataFrame(data)

metrics = ['ROC-AUC', 'PR-AUC', 'F1']
models = df['Model'].unique().tolist()

# Color choices
model_colors = {'Logistic Regression': '#00B3DC', 'Random Forest': '#C48CFF', 'XGBoost': '#F16D4D','MLP': '#93BC2D',}

# Sidebar controls
st.sidebar.header("Controls")

pagevalues_toggle = st.sidebar.radio("PageValues", ["With", "Without"], index=0, horizontal=True,)

# Variants available given PageValues setting
available_variants = (df[df['PageValues'] == pagevalues_toggle]['Variant'].drop_duplicates().tolist())

WIDGET_KEY = "variant_selectbox"

if (WIDGET_KEY not in st.session_state or st.session_state[WIDGET_KEY] not in available_variants):
    st.session_state[WIDGET_KEY] = available_variants[0]

exp_choice = st.sidebar.selectbox("Variant", available_variants, key=WIDGET_KEY,)
st.session_state.selected_variant = exp_choice

view_mode = st.sidebar.radio("View", ["Grouped comparison", "Metric focus", "Heatmap", "Delta vs. baseline", "Best model per metric", "Compare variants"],)

def style(fig, title=None):
    fig.update_layout(template="plotly_white", title=title, font=dict(size=14), margin=dict(l=20, r=20, t=60, b=20), legend_title_text="Model",)
    return fig

# Rows for the selected model variant
sub_single = df[(df['Variant'] == exp_choice) & (df['PageValues'] == pagevalues_toggle)]

if view_mode == "Grouped comparison":
    st.subheader(f"All metrics -- {exp_choice} ({pagevalues_toggle} PageValues)")
    long = sub_single.melt(id_vars=['Model', 'Variant'], value_vars=metrics, var_name='Metric', value_name='Score')
    fig = px.bar(long, x='Metric', y='Score', color='Model', barmode='group', text_auto='.3f', color_discrete_map=model_colors,)
    fig.update_traces(textposition='outside')
    fig.update_yaxes(range=[0, 1.05], title="Score")
    st.plotly_chart(style(fig), use_container_width=True)

elif view_mode == "Metric focus":
    metric = st.sidebar.selectbox("Metric", metrics, index=0)
    st.subheader(f"{metric} -- {exp_choice} ({pagevalues_toggle} PageValues) (ranked)")
    sub = sub_single.sort_values(metric, ascending=True)
    fig = px.bar(sub, x=metric, y='Model', orientation='h', text=sub[metric].round(3), color='Model', color_discrete_map=model_colors,)
    fig.update_traces(textposition='outside', showlegend=False)
    fig.update_xaxes(range=[0, 1.05])
    fig.update_layout(showlegend=False)
    st.plotly_chart(style(fig), use_container_width=True)
    best = sub.iloc[-1]
    st.caption(f"Best on {metric} for {exp_choice} ({pagevalues_toggle} PageValues): {best['Model']} ({best[metric]:.3f})")

elif view_mode == "Heatmap":
    st.subheader(f"Score heatmap -- {exp_choice} ({pagevalues_toggle} PageValues)")
    sub = sub_single.set_index('Model')[metrics]
    fig = go.Figure(data=go.Heatmap(z=sub.values, x=metrics, y=sub.index, colorscale='Purples', zmin=0, zmax=1, text=sub.round(3).values,
        texttemplate="%{text}", textfont={"size": 16}, colorbar=dict(title="Score"),))
    fig.update_layout(template="plotly_white", height=400, font=dict(size=14), margin=dict(l=20, r=20, t=60, b=20))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Darkest cell in each column is best model for that metric.")

elif view_mode == "Delta vs. baseline":
    baseline = st.sidebar.selectbox("Baseline model", models, index=0)
    st.subheader(f"Improvement vs. {baseline} -- {exp_choice} ({pagevalues_toggle} PageValues)")
    sub = sub_single.set_index('Model')[metrics]
    delta = (sub - sub.loc[baseline]).drop(index=baseline).reset_index()
    long = delta.melt(id_vars='Model', var_name='Metric', value_name='Delta')
    fig = px.bar(long, x='Metric', y='Delta', color='Model', barmode='group', text_auto='+.3f', color_discrete_map=model_colors,)
    fig.update_traces(textposition='outside')
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.update_yaxes(title=f"Δ vs. {baseline}")
    st.plotly_chart(style(fig), use_container_width=True)

# Overall best model per metric
if view_mode == "Best model per metric":
    st.subheader(f"Best model per metric -- {pagevalues_toggle} PageValues")
    rows = []
    for metric in metrics:
        for variant in available_variants:
            sub = df[(df['Variant'] == variant) & (df['PageValues'] == pagevalues_toggle)]
            best = sub.loc[sub[metric].idxmax()]
            rows.append({"Variant": variant, "Metric": metric, "Best Model": best['Model'], "Score": round(best[metric], 3)})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# Cross-variant comparison
if view_mode == "Compare variants":
    st.subheader(f"Compare variants -- {pagevalues_toggle} PageValues")
    metric = st.sidebar.selectbox("Metric", metrics, index=0)

    compare_df = df[df['PageValues'] == pagevalues_toggle]

    fig = px.bar(
        compare_df,
        x='Variant',
        y=metric,
        color='Model',
        barmode='group',
        text_auto='.3f',
        color_discrete_map=model_colors,
    )
    fig.update_traces(textposition='outside')
    fig.update_yaxes(range=[0, 1.05], title=metric)
    fig.update_xaxes(title="Variant", tickangle=-15)
    st.plotly_chart(style(fig), use_container_width=True)

    st.caption(
        f"Showing only variants with PageValues = {pagevalues_toggle}. "
        "Toggle PageValues in the sidebar to see the other setting."
    )

    pivot = compare_df.pivot_table(
        index='Variant',
        columns='Model',
        values=metric,
    ).round(3)
    st.dataframe(pivot, use_container_width=True)
