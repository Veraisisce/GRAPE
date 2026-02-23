import matplotlib.pyplot as plt
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd

def plot_curve(data, plot_file, keys=None, 
                clip=True, label_min=True, label_end=True):
    if not keys:
        keys = data.keys()
    plt.figure()
    for i,key in enumerate(keys):
        plt.subplot(len(keys),1,i+1)
        if clip:
            limit = 2*np.mean(np.abs(data[key]))
            y = np.clip(data[key],-limit,limit)
        else:
            y = data[key]
        plt.plot(y, linewidth=1.,label=key)
        if label_min:
            plt.plot(np.argmin(data[key]),np.min(data[key]),'o',
                    label="min: {:.3g}".format(np.min(data[key])))
        if label_end:
            plt.plot(len(data[key])-1,data[key][-1],'o',
                    label="end: {:.3g}".format(data[key][-1]))
        plt.legend()
    plt.savefig(plot_file)
    plt.close()

def plot_sample(data, plot_file, groups, num_points=20):
    plt.figure()
    for i,keys in enumerate(groups):
        plt.subplot(len(groups),1,i+1)
        for key in keys:
            arr = data[key]
            # Convert to numpy array if needed
            if not isinstance(arr, np.ndarray):
                arr = np.array(arr)
            if len(arr) == 0:
                continue
            interval = max(1, int(len(arr) / num_points))
            y = arr[::interval]
            plt.plot(y, linewidth=1., label=key)
        plt.legend()
    plt.savefig(plot_file)
    plt.close()


def plot_scatter_px(pred, label, plot_file, title="Predictions vs True Values",
                    color_by_column=None):
    """
    Create scatter plots comparing predictions vs true values using Plotly.
    If color_by_column is provided, creates separate subplots for each column.

    Args:
        pred: numpy array of predictions
        label: numpy array of true values
        plot_file: path to save the plot (html file)
        title: plot title
        color_by_column: optional array indicating which column each point belongs to
    """
    from sklearn.metrics import r2_score

    pred = pred.flatten()
    label = label.flatten()

    if color_by_column is not None:
        color_by_column = color_by_column.flatten()
        unique_cols = np.unique(color_by_column)
        n_cols = len(unique_cols)

        # Create subplots - one per column
        n_rows = int(np.ceil(n_cols / 3))  # 3 columns per row
        n_subplot_cols = min(n_cols, 3)

        fig = make_subplots(rows=n_rows, cols=n_subplot_cols,
                           subplot_titles=[f'Column {col}' for col in unique_cols])

        for i, col in enumerate(unique_cols):
            row = i // 3 + 1
            subplot_col = i % 3 + 1

            mask = color_by_column == col
            col_pred = pred[mask]
            col_label = label[mask]

            # Calculate R² for this column
            if len(col_pred) > 1:
                r2 = r2_score(col_label, col_pred)
            else:
                r2 = 0.0

            # Add scatter points
            fig.add_trace(
                go.Scatter(x=col_label, y=col_pred, mode='markers',
                          name=f'Col {col} (R²={r2:.3f})',
                          marker=dict(opacity=0.5),
                          showlegend=True),
                row=row, col=subplot_col
            )

            # Add diagonal line
            if len(col_label) > 0 and len(col_pred) > 0:
                min_val = min(col_label.min(), col_pred.min())
                max_val = max(col_label.max(), col_pred.max())
                fig.add_trace(
                    go.Scatter(x=[min_val, max_val], y=[min_val, max_val],
                              mode='lines', line=dict(color='red', dash='dash'),
                              name='Perfect', showlegend=False),
                    row=row, col=subplot_col
                )

            fig.update_xaxes(title_text='True', row=row, col=subplot_col)
            fig.update_yaxes(title_text='Predicted', row=row, col=subplot_col)

        fig.update_layout(
            title=title,
            height=300 * n_rows,
            width=400 * n_subplot_cols,
        )
    else:
        # Single plot for all data
        df = pd.DataFrame({
            'Predicted': pred,
            'True': label,
        })

        fig = px.scatter(df, x='True', y='Predicted',
                        title=title,
                        labels={'True': 'True Values', 'Predicted': 'Predicted Values'},
                        opacity=0.6)

        fig.update_layout(width=800, height=600)

    # Save as HTML
    fig.write_html(plot_file)
    print(f"Scatter plot saved to: {plot_file}")

    return fig
