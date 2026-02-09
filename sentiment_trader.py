import yfinance as yf
from transformers import pipeline
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# --- Configuration ---
STOCK_TICKER = "TSLA"  # Try AAPL, MSFT, GOOG, NVDA
NEWS_DAYS_BACK = 7     # Look at last week's news
SENTIMENT_MODEL = "ProsusAI/finbert" # Specialized financial sentiment model

def fetch_stock_news(ticker):
    """Fetches recent news headlines for a stock using yfinance."""
    print(f"Fetching news for {ticker}...")
    stock = yf.Ticker(ticker)
    news = stock.news
    
    headlines = []
    for article in news:
        # yfinance news format varies; try to extract title and time
        title = article.get('title')
        published = article.get('providerPublishTime')
        
        if title and published:
            dt = datetime.fromtimestamp(published)
            # Filter for recent news only
            if dt > datetime.now() - timedelta(days=NEWS_DAYS_BACK):
                headlines.append({'title': title, 'date': dt})
    
    return headlines

def analyze_sentiment(headlines):
    """Analyzes sentiment of headlines using a pre-trained FinBERT model."""
    print(f"Loading AI model: {SENTIMENT_MODEL}...")
    # Use CPU for compatibility; set device=0 for GPU if available
    classifier = pipeline("sentiment-analysis", model=SENTIMENT_MODEL)
    
    results = []
    print(f"Analyzing {len(headlines)} headlines...")
    
    for item in headlines:
        # Truncate text to 512 tokens max (BERT limit)
        text = item['title'][:512]
        
        try:
            prediction = classifier(text)[0]
            label = prediction['label']
            score = prediction['score']
            
            # Convert label (positive/negative/neutral) to numerical score (-1 to 1)
            if label == 'positive':
                sentiment_score = score
            elif label == 'negative':
                sentiment_score = -score
            else: # neutral
                sentiment_score = 0.0
                
            results.append({
                'date': item['date'],
                'title': item['title'],
                'sentiment': sentiment_score,
                'label': label
            })
            print(f"  [{label.upper()}] {item['title'][:50]}... ({sentiment_score:.2f})")
            
        except Exception as e:
            print(f"Error analyzing headline: {e}")
            
    return pd.DataFrame(results)

def plot_results(df, ticker):
    """Plots sentiment over time."""
    if df.empty:
        print("No data to plot.")
        return

    # Aggregate by date (mean sentiment per day)
    df['date_only'] = df['date'].dt.date
    daily_sentiment = df.groupby('date_only')['sentiment'].mean()
    
    plt.figure(figsize=(10, 6))
    daily_sentiment.plot(kind='bar', color='skyblue')
    plt.title(f"AI Sentiment Analysis: {ticker} News ({NEWS_DAYS_BACK} Days)")
    plt.ylabel("Sentiment Score (-1 Negative to +1 Positive)")
    plt.xlabel("Date")
    plt.axhline(0, color='gray', linestyle='--')
    plt.tight_layout()
    plt.show()
    print("\nPlot displayed! Close the window to exit.")

def main():
    print(f"--- AI Stock Sentiment Trader ({STOCK_TICKER}) ---")
    
    # 1. Fetch News
    headlines = fetch_stock_news(STOCK_TICKER)
    if not headlines:
        print("No recent news found. Try a different ticker or check internet connection.")
        return

    # 2. Analyze with AI
    df = analyze_sentiment(headlines)
    
    # 3. Show Stats
    if not df.empty:
        avg_sentiment = df['sentiment'].mean()
        print(f"\nOverall Sentiment for {STOCK_TICKER}: {avg_sentiment:.2f}")
        if avg_sentiment > 0.1:
            print("🚀 MARKET MOOD: BULLISH (Positive)")
        elif avg_sentiment < -0.1:
            print("🐻 MARKET MOOD: BEARISH (Negative)")
        else:
            print("⚖️ MARKET MOOD: NEUTRAL")
            
        # 4. Visualize
        plot_results(df, STOCK_TICKER)

if __name__ == "__main__":
    main()
