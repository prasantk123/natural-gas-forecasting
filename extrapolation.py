import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# Set professional styling
sns.set_style("whitegrid")
sns.set_palette("husl")

# Load and prepare data
df = pd.read_csv('data/Nat_Gas.csv')
df['Dates'] = pd.to_datetime(df['Dates'], format='%m/%d/%y')
prices = df['Prices'].values
dates = df['Dates'].values

# Interactive plot of original prices
fig = go.Figure()
fig.add_trace(go.Scatter(x=dates, y=prices, mode='lines+markers', name='Natural Gas Prices',
                        line=dict(width=3), marker=dict(size=6)))
fig.update_layout(title='Natural Gas Prices Over Time', xaxis_title='Date', yaxis_title='Price ($)',
                 template='plotly_white', height=500)
fig.show()

# Convert dates to days from start
start_date = df['Dates'].min()
end_date = df['Dates'].max()
days_from_start = (df['Dates'] - start_date).dt.days.values

# Linear trend using sklearn
linear_model = LinearRegression()
linear_model.fit(days_from_start.reshape(-1, 1), prices)
linear_trend = linear_model.predict(days_from_start.reshape(-1, 1))

# Professional trend analysis
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# Trend plot
sns.scatterplot(x=days_from_start, y=prices, ax=ax1, s=60, alpha=0.7)
sns.lineplot(x=days_from_start, y=linear_trend, ax=ax1, color='red', linewidth=3)
ax1.set_title('Linear Trend Analysis', fontsize=14, fontweight='bold')
ax1.set_xlabel('Days from Start')
ax1.set_ylabel('Price ($)')

# Residuals plot
sns.scatterplot(x=linear_trend, y=prices-linear_trend, ax=ax2, s=60, alpha=0.7)
ax2.axhline(y=0, color='red', linestyle='--')
ax2.set_title('Residuals vs Fitted', fontsize=14, fontweight='bold')
ax2.set_xlabel('Fitted Values')
ax2.set_ylabel('Residuals')

plt.tight_layout()
plt.show()

# Seasonal component using sklearn
residuals = prices - linear_trend
sin_features = np.sin(days_from_start * 2 * np.pi / 365).reshape(-1, 1)
cos_features = np.cos(days_from_start * 2 * np.pi / 365).reshape(-1, 1)
seasonal_X = np.column_stack([sin_features, cos_features])

seasonal_model = LinearRegression(fit_intercept=False)
seasonal_model.fit(seasonal_X, residuals)
seasonal_fit = seasonal_model.predict(seasonal_X)

# Interactive seasonal decomposition
fig = make_subplots(rows=2, cols=1, subplot_titles=('Detrended Prices', 'Seasonal Pattern'),
                   vertical_spacing=0.1)

fig.add_trace(go.Scatter(x=dates, y=residuals, mode='lines', name='Detrended Prices',
                        line=dict(color='blue', width=2)), row=1, col=1)
fig.add_trace(go.Scatter(x=dates, y=seasonal_fit, mode='lines', name='Seasonal Fit',
                        line=dict(color='red', width=3)), row=2, col=1)

fig.update_layout(height=600, title_text='Seasonal Decomposition Analysis', template='plotly_white')
fig.show()

# Combined model prediction function
def predict_gas_price(input_date):
    input_date = pd.to_datetime(input_date)
    days = (input_date - start_date).days
    
    # Linear trend
    trend = linear_model.predict([[days]])[0]
    
    # Seasonal component
    sin_val = np.sin(days * 2 * np.pi / 365)
    cos_val = np.cos(days * 2 * np.pi / 365)
    seasonal = seasonal_model.predict([[sin_val, cos_val]])[0]
    
    return max(trend + seasonal, 0)

# Create continuous prediction range
continuous_dates = pd.date_range(start=start_date, end=end_date + pd.DateOffset(days=365), freq='D')
continuous_predictions = [predict_gas_price(date) for date in continuous_dates]

# Professional dashboard-style final visualization
fig = make_subplots(rows=2, cols=2, 
                   subplot_titles=('Price Prediction Model', 'Model Performance', 'Price Distribution', 'Forecast Confidence'),
                   specs=[[{"colspan": 2}, None], [{}, {}]])

# Main prediction plot
fig.add_trace(go.Scatter(x=dates, y=prices, mode='markers', name='Historical Prices',
                        marker=dict(size=8, color='blue')), row=1, col=1)
fig.add_trace(go.Scatter(x=continuous_dates, y=continuous_predictions, mode='lines', 
                        name='Model Prediction', line=dict(width=3, color='red')), row=1, col=1)
fig.add_shape(type="line", x0=end_date, x1=end_date, y0=0, y1=1, yref="paper",
              line=dict(color="green", dash="dash"), row=1, col=1)
fig.add_annotation(x=end_date, y=max(prices), text="End of Data", 
                  showarrow=True, arrowcolor="green", row=1, col=1)

# Model performance metrics
r2 = r2_score(prices, linear_trend + seasonal_fit)
mae = mean_absolute_error(prices, linear_trend + seasonal_fit)
performance_text = f"R² Score: {r2:.3f}<br>MAE: ${mae:.2f}"
fig.add_annotation(text=performance_text, x=0.25, y=0.3, xref="paper", yref="paper",
                  showarrow=False, font=dict(size=14), bgcolor="lightblue")

# Price distribution
fig.add_trace(go.Histogram(x=prices, nbinsx=15, name='Price Distribution',
                          marker_color='lightblue'), row=2, col=1)

# Future predictions sample
future_dates = pd.date_range(start=end_date, periods=12, freq='M')
future_prices = [predict_gas_price(date) for date in future_dates]
fig.add_trace(go.Scatter(x=future_dates, y=future_prices, mode='lines+markers',
                        name='12-Month Forecast', line=dict(width=3, color='orange')), row=2, col=2)

fig.update_layout(height=800, title_text='Natural Gas Price Analysis Dashboard', 
                 template='plotly_white', showlegend=True)
fig.show()

# Summary statistics table
stats_df = pd.DataFrame({
    'Metric': ['Mean Price', 'Std Dev', 'Min Price', 'Max Price', 'R² Score', 'MAE'],
    'Value': [f'${np.mean(prices):.2f}', f'${np.std(prices):.2f}', f'${np.min(prices):.2f}', 
              f'${np.max(prices):.2f}', f'{r2:.3f}', f'${mae:.2f}']
})
print("\n=== MODEL PERFORMANCE SUMMARY ===")
print(stats_df.to_string(index=False))

# Example usage with enhanced output
if __name__ == "__main__":
    print("\n=== PRICE PREDICTIONS ===")
    test_dates = ['2023-06-15', '2024-12-31', '2025-06-30', '2025-12-31']
    
    for date in test_dates:
        price = predict_gas_price(date)
        print(f"Predicted price for {date}: ${price:.2f}")
    
    print(f"\nModel trained on {len(prices)} data points from {pd.to_datetime(dates[0]).strftime('%Y-%m-%d')} to {pd.to_datetime(dates[-1]).strftime('%Y-%m-%d')}")
    print(f"Forecast extends to: {continuous_dates[-1].strftime('%Y-%m-%d')}")