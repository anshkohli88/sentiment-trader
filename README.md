# AI Stock Sentiment Trader 📈🤖

A Python tool that uses **Financial Natural Language Processing (FinBERT)** to analyze stock market news and predict "Market Mood."

## How It Works
1.  **Fetches Headlines:** Grabs the latest news for a specific stock (e.g., TSLA) using `yfinance`.
2.  **AI Analysis:** Passes each headline through a pre-trained **Hugging Face Transformer** model (`ProsusAI/finbert`). This model is specifically trained on financial texts to detect positive/negative sentiment better than generic models.
3.  **Visualizes:** Plots the average daily sentiment score (-1 to +1) to show if news is Bullish 🚀 or Bearish 🐻.

## Installation

1.  **Clone the Repo:**
    ```bash
    git clone https://github.com/YourUsername/sentiment-trader.git
    cd sentiment-trader
    ```

2.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    *(Note: The first run will download the ~400MB AI model automatically).*

3.  **Run the Script:**
    ```bash
    python sentiment_trader.py
    ```

## Example Output

```text
--- AI Stock Sentiment Trader (TSLA) ---
Fetching news for TSLA...
Loading AI model: ProsusAI/finbert...
Analyzing 5 headlines...
  [POSITIVE] Tesla delivers record 1.8M vehicles in 2023... (0.92)
  [NEGATIVE] Cybertruck production delays frustrate investors... (-0.76)

Overall Sentiment for TSLA: 0.08
⚖️ MARKET MOOD: NEUTRAL
```

## Why This Matters (Mechatronics/AI Context)
While this is software-focused, it demonstrates:
-   **Data Acquisition:** Real-time API integration.
-   **Applied AI:** Implementing state-of-the-art NLP models (Transformers) for practical tasks.
-   **Decision Support:** Converting unstructured data (text) into structured signals (sentiment score) for automated decision-making.

## Future Improvements
-   [ ] Compare sentiment with stock price movements (Correlation Analysis).
-   [ ] Scrape Twitter/X for "Social Sentiment."
-   [ ] Build a web dashboard using Streamlit.
